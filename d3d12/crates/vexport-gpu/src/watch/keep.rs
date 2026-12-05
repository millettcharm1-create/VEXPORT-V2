//! "Upload once" for GPU read-only title memory (`crate::policy::Strategy::GpuReadOnlyUploadOnce`,
//! `VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE`; off by default, not measured yet).
//!
//! GPU read-only memory is view memory, so the guards track it (`crate::watch`): a copy takes a 64 KiB block and
//! makes it read-only, the title's next write faults and opens it, the next asking tells it written, a refresh
//! copies it whole and sends it up, and the block is made read-only again. A block the title rewrites every frame
//! or every few frames goes round that cycle again and again: a fault on the title's own thread (~14 us in
//! gameplay) and a protection change (~4.7 us) each time, and while it rests open (`VEXPORT_GUARD_REST`,
//! `VEXPORT_GUARD_HOT`) a whole copy and send at each asking.
//!
//! What a PC game does with such a buffer is upload it when it changes, and only then. Here:
//!
//! - **kept** (promoted at a fault): a block wholly in GPU read-only memory that faults again within
//!   [`quiet`] frames of its last opening by a fault, and that a host copy took within as many frames (so a
//!   buffer copy reads it, not only a texture, which has no compare), is kept open: no protection, so no more
//!   faults. It is told written at every asking, as a resting block always was, so no write is missed; and a
//!   refresh takes it by comparing title memory with the copy's CPU side, putting in and sending up only the
//!   dwords that changed (`crate::shadow`'s `take_kept`, the AVX2 `word_runs_put`), not the whole block.
//! - **quiet** (demoted): a kept block in which no compare found a change for [`quiet`] frames, or met with the
//!   strategy switched off (`VEXPORT_AB`), is left to the guards again at the next asking: made read-only, as
//!   any block whose rest is over ([`super::Guards::rests`]).
//! - **all others** are guarded as before: a block written once and then left alone faults once.
//!
//! Correctness rests on what resting always rested on: a block that is not read-only is told written at every
//! asking ([`super::guard`]), and the copies take it again after the asking; the asking that makes it read-only
//! again tells it written too, so the copy taken after it holds every write from before. Other views of a kept
//! block's page are guarded as they are today: [`super::protect_alias`] leaves a resting block alone, so the view
//! that asked is not clean and is told written at every asking.
//!
//! What a kept block costs is a compare of 64 KiB at each refresh of a copy over it, in place of the whole copy
//! and send a resting block has there: 1.3 us in the caches and 2.8 to 3.2 us out of them in a synthetic run
//! (release, `shadow.rs`'s `compare_of_a_block_costs`; the whole copy 0.6 and 1.0 us, without its send), and about
//! 16 us a block in gameplay (`VEXPORT_GPU_READ_ONLY_SEND_CHANGED`'s run: 15 MB in 3.8 ms), on the refreshing
//! threads, not the title's. Where it pays: a block asked about at a few askings a frame; a block asked about at
//! dozens, written every few frames, may cost more in compares than the fault it saves (the cost line says both:
//! blocks left open while kept, faults avoided, compare time).

use super::{BLOCK, Bits};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering::Relaxed};

/// Frames without a change found before a kept block is guarded again, and within which a block that faults
/// again is kept (`VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE_QUIET`, 4 unless given, 1 to 600): about 150 ms at the
/// gameplay's 38 ms a frame, as long as the longest rest of a hot block (`VEXPORT_GUARD_HOT=100` and the 50 ms
/// within which a fault makes a block hotter).
pub(crate) fn quiet() -> u64 {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| {
        std::env::var("VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE_QUIET")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .map_or(4, |n: u64| n.clamp(1, 600))
    })
}

/// Whether the strategy is on now (asked at each asking: `VEXPORT_AB` switches it by turns).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if ON_IN_TEST.get() {
        return true;
    }
    crate::policy::on(crate::policy::Strategy::GpuReadOnlyUploadOnce)
}

/// Whether it can be on at some time in this run: what it notes ahead ([`taken`], [`faulted`]) is noted then.
fn ever() -> bool {
    #[cfg(test)]
    if ON_IN_TEST.get() {
        return true;
    }
    static EVER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EVER.get_or_init(|| crate::policy::ever_on(crate::policy::Strategy::GpuReadOnlyUploadOnce))
}

/// The frame now ([`crate::frame::current`]).
fn frame() -> u64 {
    #[cfg(test)]
    if let Some(frame) = FRAME_IN_TEST.get() {
        return frame;
    }
    crate::frame::current()
}

#[cfg(test)]
thread_local! {
    /// [`on`] for what this thread does.
    pub(crate) static ON_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`frame`] for what this thread does (`None`: the frame's).
    pub(crate) static FRAME_IN_TEST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// A frame number per block of the address space, in pieces made when first needed and never let go.
struct Stamps([AtomicPtr<StampPiece>; Stamps::PIECES]);

/// Of 4 GiB of address: the frame (its low 31 bits and one), 0 for never.
type StampPiece = [AtomicU32; Stamps::BLOCKS];

impl Stamps {
    const BLOCKS: usize = 1 << 16;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    const fn new() -> Stamps {
        Stamps([const { AtomicPtr::new(std::ptr::null_mut()) }; Stamps::PIECES])
    }

    fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    fn note(&self, block: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let Some(place) = self.0.get(block / Stamps::BLOCKS) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<StampPiece> = Box::new([const { AtomicU32::new(0) }; Stamps::BLOCKS]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[block % Stamps::BLOCKS] };
        let stamp = Stamps::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// How many frames before `now` `block` was last noted; `None`: never.
    fn ago(&self, block: usize, now: u64) -> Option<u64> {
        let place = self.0.get(block / Stamps::BLOCKS)?;
        // SAFETY: null, or a piece, which is never freed.
        let piece = unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }?;
        let stamp = piece[block % Stamps::BLOCKS].load(Relaxed);
        (stamp != 0).then(|| u64::from(Stamps::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff))
    }
}

/// The blocks kept open.
static KEPT: Bits = Bits::new();
/// How many there are.
static KEPT_N: AtomicUsize = AtomicUsize::new(0);
/// Kept blocks left open at an asking that would have made them read-only but for being kept, since their last
/// change found: the next change found is a fault that did not happen.
static SKIPPED: Bits = Bits::new();
/// When a fault last opened each block.
static OPENED: Stamps = Stamps::new();
/// When a compare last found a kept block changed (or it was kept).
static CHANGED: Stamps = Stamps::new();
/// When a host copy last took each block.
static TAKEN: Stamps = Stamps::new();

/// Whether any block is kept: one load, for the refreshes' paths.
#[inline]
pub(crate) fn any() -> bool {
    KEPT_N.load(Relaxed) != 0
}

/// Whether `block` is kept open.
#[inline]
pub(crate) fn kept(block: usize) -> bool {
    KEPT.any(block, block + 1)
}

/// Blocks kept now, for the cost line.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept_now() -> u64 {
    KEPT_N.load(Relaxed) as u64
}

/// Whether all of `block` is GPU read-only title memory (`crate::memclass`, cached per thread).
pub(super) fn read_only(block: usize) -> bool {
    let (from, to, slot) = crate::memclass::stretch_at((block * BLOCK) as u64);
    slot == crate::memclass::Class::GpuReadOnly as u8 && from <= (block * BLOCK) as u64 && to >= ((block + 1) * BLOCK) as u64
}

/// How a fault that came `before` frames after the block's last opening by one (`None`: none known) is counted
/// ([`crate::memclass::keep`]): every frame, every few, rarely, first.
pub(crate) fn fault_kind(before: Option<u64>, quiet: u64) -> usize {
    use crate::memclass::keep;
    match before {
        Some(0 | 1) => keep::FAULT_NEXT,
        Some(n) if n <= quiet => keep::FAULT_FEW,
        Some(_) => keep::FAULT_LATER,
        None => keep::FAULT_FIRST,
    }
}

/// Whether a block that faults `before` frames after its last opening and was taken by a copy `taken` frames ago
/// is kept.
pub(crate) fn promotes(before: Option<u64>, taken: Option<u64>, quiet: u64) -> bool {
    before.is_some_and(|n| n <= quiet) && taken.is_some_and(|n| n <= quiet)
}

/// Whether a kept block whose last change was found `changed` frames ago stays kept.
pub(crate) fn stays(changed: Option<u64>, quiet: u64) -> bool {
    changed.is_some_and(|n| n < quiet)
}

/// A write fault opened `block` (`super::Guards::opened`): counted by how soon it came again, and kept if it is
/// GPU read-only memory written again soon that a copy reads.
pub(super) fn faulted(block: usize) {
    let diagnostics = cfg!(feature = "diagnostics");
    if !diagnostics && !ever() {
        return;
    }
    let now = frame();
    let before = OPENED.ago(block, now);
    OPENED.note(block, now);
    if !read_only(block) {
        return;
    }
    let quiet = quiet();
    crate::memclass::keep_count(fault_kind(before, quiet), 1);
    if !on() || !promotes(before, TAKEN.ago(block, now), quiet) {
        return;
    }
    CHANGED.note(block, now);
    if KEPT.try_set(block) {
        KEPT_N.fetch_add(1, Relaxed);
        crate::memclass::keep_count(crate::memclass::keep::PROMOTED, 1);
    }
}

/// Of a kept `block` at an asking: whether it stays open (kept); if not, it is kept no more and the guards' usual
/// rule decides.
pub(super) fn still(block: usize) -> bool {
    if on() && stays(CHANGED.ago(block, frame()), quiet()) {
        return true;
    }
    demote(block);
    false
}

/// A kept block left open at an asking where the usual rule would have made it read-only.
pub(super) fn skipped(block: usize) {
    if SKIPPED.try_set(block) {
        crate::memclass::keep_count(crate::memclass::keep::REPROTECTS_AVOIDED, 1);
    }
}

/// The runtime changed what title memory shows at blocks `[first, last)`: none of them is kept any more.
pub(super) fn forget(first: usize, last: usize) {
    if !any() {
        return;
    }
    let kept: Vec<usize> = KEPT.set_in(first, last).collect();
    for block in kept {
        demote(block);
    }
}

fn demote(block: usize) {
    if KEPT.clear_was(block) {
        KEPT_N.fetch_sub(1, Relaxed);
        SKIPPED.clear(block);
        crate::memclass::keep_count(crate::memclass::keep::DEMOTED, 1);
    }
}

/// A refresh compared `bytes` of kept `block` in `ns` and sent `sent` of them (`changed`: any).
pub(crate) fn compared(block: usize, bytes: u64, sent: u64, ns: u64, changed: bool) {
    use crate::memclass::{keep, keep_count};
    keep_count(keep::BLOCKS, 1);
    keep_count(keep::COMPARED, bytes);
    keep_count(keep::COMPARE_NS, ns);
    keep_count(keep::SENT, sent);
    if changed {
        keep_count(keep::CHANGED, 1);
        CHANGED.note(block, frame());
        if SKIPPED.take(block) {
            keep_count(keep::FAULTS_AVOIDED, 1);
        }
    }
}

/// A host copy takes title memory `[from, to)` (addresses; `known`: it held it before): noted for [`faulted`].
/// With diagnostics, the GPU read-only bytes taken again of blocks some copy took earlier in the same frame are
/// counted: what resting and kept blocks cost in refreshes.
pub(crate) fn taken(from: usize, to: usize, known: bool) {
    let diagnostics = cfg!(feature = "diagnostics");
    if from >= to || (!diagnostics && !ever()) {
        return;
    }
    let now = frame();
    for block in from / BLOCK..=(to - 1) / BLOCK {
        if diagnostics && known && TAKEN.ago(block, now) == Some(0) && read_only(block) {
            let bytes = (to.min((block + 1) * BLOCK) - from.max(block * BLOCK)) as u64;
            crate::memclass::keep_count(crate::memclass::keep::RETAKEN, bytes);
        }
        TAKEN.note(block, now);
    }
}

/// A block left open at an asking for resting (as usual, or kept): counted with diagnostics, if GPU read-only.
pub(super) fn left_open(block: usize, kept: bool) {
    if cfg!(feature = "diagnostics") && read_only(block) {
        use crate::memclass::keep;
        crate::memclass::keep_count(if kept { keep::LEFT_KEPT } else { keep::LEFT_RESTING }, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::{Stamps, fault_kind, promotes, stays};
    use crate::memclass::keep;

    #[test]
    fn stamps_say_how_long_ago() {
        static S: Stamps = Stamps::new();
        let block = 0x1234_5678;
        assert_eq!(S.ago(block, 10), None);
        S.note(block, 10);
        assert_eq!(S.ago(block, 10), Some(0));
        assert_eq!(S.ago(block, 17), Some(7));
        // Past the 31 bits of a stamp.
        S.note(block, 0x7fff_fffe);
        assert_eq!(S.ago(block, 0x8000_0001), Some(3));
        assert_eq!(S.ago(block + 1, 10), None);
        // Out of the address space: nothing.
        S.note(usize::MAX, 1);
        assert_eq!(S.ago(usize::MAX, 1), None);
    }

    #[test]
    fn faults_are_told_by_how_soon_they_came_again() {
        assert_eq!(fault_kind(Some(0), 8), keep::FAULT_NEXT);
        assert_eq!(fault_kind(Some(1), 8), keep::FAULT_NEXT);
        assert_eq!(fault_kind(Some(2), 8), keep::FAULT_FEW);
        assert_eq!(fault_kind(Some(8), 8), keep::FAULT_FEW);
        assert_eq!(fault_kind(Some(9), 8), keep::FAULT_LATER);
        assert_eq!(fault_kind(None, 8), keep::FAULT_FIRST);
    }

    /// Kept: faulted again soon, and read by a copy lately. Kept no more: no change found for the quiet frames.
    #[test]
    fn kept_when_hot_and_read_by_a_copy_and_let_go_when_quiet() {
        assert!(promotes(Some(1), Some(0), 8));
        assert!(promotes(Some(8), Some(8), 8));
        assert!(!promotes(Some(9), Some(0), 8), "written rarely: guarded");
        assert!(!promotes(None, Some(0), 8), "first fault: guarded");
        assert!(!promotes(Some(1), None, 8), "no copy took it (a texture's only): guarded");
        assert!(!promotes(Some(1), Some(9), 8));
        assert!(stays(Some(0), 8));
        assert!(stays(Some(7), 8));
        assert!(!stays(Some(8), 8));
        assert!(!stays(None, 8));
    }
}
