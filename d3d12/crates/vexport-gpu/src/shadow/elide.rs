//! Copy-back elision (`VEXPORT_COPYBACK_ELIDE`): a big host copy in the card's
//! memory that only the card ever changes is not copied back into title memory.
//!
//! Every submission that declares a copy's ranges as written by shaders
//! ([`Shadow::gpu_writes`]) has them compared on the card, fetched and put
//! into title memory where they differ. For a copy whose bytes the title never
//! reads on the CPU this is all for nothing: 22-26 MB a frame, 31-38 ms on the
//! submitting thread's chain, in a static scene on the Series X profile.
//!
//! Ported from maren-halv/VIctory-DXR dd83629 (`VICTORY_GPU_ONLY_COPYBACK`:
//! `GpuOnlyTracker`, `gpu_only_note_upload`, `gpu_only_note_fetched`,
//! `note_cpu_read`, `demote_overlapping_gpu_only`, `has_overlapping_shadow`),
//! GPL-3.0, as Vexport code: the decision logic is [`Tracker`], the rest
//! hooks it to Vexport's declarations, uploads, fetches and the list steps that
//! read title memory.
//!
//! Alone this is a heuristic, not a proof. What is
//! known is what the host sees: nobody uploaded to the copy, shaders of
//! submissions that were landed wrote it for a while ([`WARMUP_FRAMES`]), no
//! other host copy of the same bytes exists, and no step of a list reads title
//! memory there. What cannot be seen is the title's own threads reading title
//! memory on the CPU (the reason the copy-back exists); a copy so read goes
//! stale from the day it is promoted. Hence the minimum size ([`min_bytes`]:
//! small read-back and query buffers are never skipped) and the sticky demotion
//! at the first sign of a reader.
//!
//! A promoted copy is [`Shadow::keep_stores`]: what shaders store there is not
//! declared, so from then on only the dwords the title changes go up, as for
//! a copy by address ([`super::by_address`]). A demoted copy is declared again
//! and compared as before. Its card-side hashes were not updated while it was
//! promoted, so the first compare of a range finds what the card wrote since
//! and lands it (the fork marks the hashes stale instead, and loses those bytes;
//! that Vexport's compare heals is read from `Host::card_before`, not measured).
//!
//! Vexport (2026-12-01): the touch probe ([`probe_tick`], `VEXPORT_COPYBACK_PROBE`, on with the elision) sees
//! what the host could not, the title's own threads touching the memory: twice a second it takes a watched copy's
//! pages out of the process's working set (`VirtualUnlock` on pages that are not locked) and asks which have come
//! back (`QueryWorkingSetEx`); a page back was touched, read or written, by something. It changes no protection and
//! moves no bytes. A copy whose pages the probe finds touched is never left out, and one left out is put back at
//! the first page that comes back. Measured with such a detector in the city (3840x1080, Series X profile): of 105
//! buffers the copy-back writes, 64 were never touched after the start, among them every one that carries the bulk
//! of it, and with the copy-back off the city held the title's 30 fps cap. Both stay off by default for now
//! (`probe_on` and `enabled` say why); `VEXPORT_COPYBACK_ELIDE=1` and `VEXPORT_COPYBACK_PROBE=1` turn them on.

use super::{Arc, CARDED, EXACT, LOOSE, Shadow, WINDOW, buffers_read};
use std::sync::atomic::{AtomicU64, Ordering};

/// The state of a copy ([`Shadow::elide`]).
pub(super) const OBSERVING: u8 = 0;
pub(super) const PROMOTED: u8 = 1;
/// Sticky.
pub(super) const DEMOTED: u8 = 2;

/// Frames from the first fetch seen to the promotion, at least.
pub(super) const WARMUP_FRAMES: u64 = 60;
/// Pieces fetched in that time, at least.
pub(super) const MIN_FETCHED_PIECES: u64 = 16;
/// Times the window starts over (an upload came in) before the copy is demoted for good.
pub(super) const MAX_RESETS: u32 = 4;

const SWITCH: &str = "VEXPORT_COPYBACK_ELIDE";

/// Whether the elision watches copies (and promotes or demotes them): the switch is on, or `VEXPORT_AB` names it.
/// Watching goes on in the phases it is off, so that a copy promoted in one phase is not skipped
/// in the next after an upload that was not seen.
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::ab::bit(SWITCH).is_some() {
            return true;
        }
        // Off unless asked for, as before: in its first run on by default (2026-12-01, the elision alone after the
        // touch probe was turned off) it left out no copy in five minutes of the world: the copy-back that run
        // landed (297 pieces, 5.1 MB of new bytes a frame) is mostly windows and copies under its 4 MB, which it does
        // not watch.
        crate::switch::on(SWITCH)
    })
}

/// Whether a promoted copy is skipped now. Off unless asked for (`VEXPORT_COPYBACK_ELIDE=1`, or `2` for copies the
/// CPU only uploads to apart from what shaders write). `VEXPORT_AB=<s>,VEXPORT_COPYBACK_ELIDE` turns it on
/// and off while the title runs.
pub(super) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick(SWITCH) {
        return on;
    }
    enabled()
}

/// `1`: a copy is promoted when nothing was uploaded to it while it was watched. `2`: also one whose
/// uploaded pieces and fetched pieces are apart (`VEXPORT_COPYBACK_ELIDE=2`).
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var(SWITCH).as_deref().map(str::trim) {
        Ok("2") => 2,
        _ => 1,
    })
}

/// The smallest copy that is watched (`VEXPORT_COPYBACK_ELIDE_MIN_MB`, 4: a small
/// buffer is the likely read back or query result).
fn min_bytes() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| std::env::var("VEXPORT_COPYBACK_ELIDE_MIN_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4) << 20)
}

/// The lowest start and the highest end of copies that are watched (`[0, 0]`: none), to let the
/// readers that are not near one pass without a lock.
static BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Promoted copies, their bytes, demotions so far, and the declarations and bytes skipped since the last line.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// What a copy has seen since it was watched: the pieces (of 64 KiB) uploaded to it and fetched from it.
#[derive(Default)]
pub(super) struct Tracker {
    window_start: u64,
    fetched: u64,
    up_bits: Vec<u64>,
    fetched_bits: Vec<u64>,
    resets: u32,
}

impl Tracker {
    fn set(bits: &mut Vec<u64>, piece: usize) {
        let w = piece / 64;
        if w >= bits.len() {
            bits.resize(w + 1, 0);
        }
        bits[w] |= 1u64 << (piece % 64);
    }

    fn has(bits: &[u64], piece: usize) -> bool {
        bits.get(piece / 64).is_some_and(|&w| (w >> (piece % 64)) & 1 != 0)
    }

    /// The window starts over; whether the copy has had enough of that.
    fn reset(&mut self) -> bool {
        self.resets += 1;
        // The next window begins at the first fetch after this.
        self.window_start = 0;
        self.fetched = 0;
        self.up_bits.iter_mut().for_each(|w| *w = 0);
        self.fetched_bits.iter_mut().for_each(|w| *w = 0);
        self.resets > MAX_RESETS
    }

    /// Pieces `[first, last)` were uploaded to the copy. Whether it is demoted for good.
    pub(super) fn upload(&mut self, mode: u8, promoted: bool, first: usize, last: usize) -> bool {
        if first >= last {
            return false;
        }
        if mode == 1 {
            // Any upload: out of a promotion, and the watching starts over otherwise.
            return promoted || self.reset();
        }
        let mut overlaps = false;
        for p in first..last {
            if Self::has(&self.fetched_bits, p) {
                overlaps = true;
                break;
            }
            if !promoted {
                Self::set(&mut self.up_bits, p);
            }
        }
        if !overlaps {
            return false;
        }
        promoted || self.reset()
    }

    /// Pieces were fetched from the copy in `frame` (shaders wrote them). `(promote, demote)`.
    pub(super) fn fetch(&mut self, mode: u8, frame: u64, pieces: &[usize]) -> (bool, bool) {
        if pieces.is_empty() {
            return (false, false);
        }
        if self.window_start == 0 {
            self.window_start = frame;
        }
        for &p in pieces {
            if mode == 2 && Self::has(&self.up_bits, p) {
                return (false, self.reset());
            }
            Self::set(&mut self.fetched_bits, p);
        }
        self.fetched += pieces.len() as u64;
        (self.fetched >= MIN_FETCHED_PIECES && frame.saturating_sub(self.window_start) >= WARMUP_FRAMES, false)
    }
}

/// Whether another copy of any kind (a buffer's, a window's, a view's) holds some of `[start, start + len)`.
fn has_overlap(start: u64, len: u64, own: u64) -> bool {
    let Some(end) = start.checked_add(len) else {
        return true;
    };
    {
        let map = buffers_read();
        for (_, entry) in map.range(..=(start, usize::MAX)).rev().take(64) {
            if entry.end > start && entry.shadow.as_ref().is_some_and(|s| s.id != own) {
                return true;
            }
        }
        for (_, entry) in map.range((start.saturating_add(1), 0)..(end, 0)) {
            if entry.shadow.as_ref().is_some_and(|s| s.id != own) {
                return true;
            }
        }
    }
    {
        let exact = EXACT.lock().unwrap_or_else(|e| e.into_inner());
        const EXACT_MOST: u64 = 64 << 20;
        for (&(at, n), (s, _)) in exact.1.range((start.saturating_sub(EXACT_MOST), 0)..(end, 0)) {
            if at.saturating_add(n) > start && s.id != own {
                return true;
            }
        }
    }
    {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        for (&(at, n), s) in loose.range((start.saturating_sub(WINDOW), 0)..(end, 0)) {
            if at.saturating_add(n) > start && s.id != own {
                return true;
            }
        }
    }
    false
}

/// Copies watched, other than `skip`, that hold some of `[start, start + len)`, sticky demoted.
fn demote_overlapping(start: u64, len: u64, skip: u64, why: &'static str) {
    let (lo, hi) = (BOUNDS[0].load(Ordering::Relaxed), BOUNDS[1].load(Ordering::Relaxed));
    let end = start.saturating_add(len);
    if hi == 0 || start >= hi || end <= lo || len == 0 {
        return;
    }
    // Vexport: the copies watched, by start ([`WATCHED`]), not every copy in the card's memory: this is asked for
    // each list step that reads title memory, thousands a frame, and walking the 3,400 copies of `CARDED` each time
    // made the frame 450 to 650 ms once the elision was on (session play-1201-004914 and two after).
    let copies: Vec<Arc<Shadow>> = {
        let longest = WATCHED_LONGEST.load(Ordering::Relaxed);
        let mut watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        let found = watched
            .range((start.saturating_sub(longest), 0)..(end, 0))
            .filter_map(|(&key, weak)| match weak.upgrade() {
                None => {
                    gone.push(key);
                    None
                }
                Some(s) => (s.id != skip
                    && s.start.saturating_add(s.len) > start
                    && s.elide.load(Ordering::Relaxed) != DEMOTED)
                    .then_some(s),
            })
            .collect();
        for key in gone {
            watched.remove(&key);
        }
        found
    };
    for shadow in copies {
        shadow.elide_demote(why);
    }
}

/// The copies watched (start, id), for [`demote_overlapping`]; the longest of them, so that a range's search begins
/// far enough down.
static WATCHED: std::sync::Mutex<std::collections::BTreeMap<(u64, u64), std::sync::Weak<Shadow>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
static WATCHED_LONGEST: AtomicU64 = AtomicU64::new(0);

/// `shadow` is watched (see [`Shadow::elide_note_bounds`]).
pub(super) fn watch(shadow: &Arc<Shadow>) {
    if !enabled() || shadow.window || shadow.card.is_none() || shadow.len < min_bytes() {
        return;
    }
    WATCHED_LONGEST.fetch_max(shadow.len, Ordering::Relaxed);
    WATCHED.lock().unwrap_or_else(|e| e.into_inner()).insert((shadow.start, shadow.id), Arc::downgrade(shadow));
}

/// A step of a list reads title memory `[at, at + len)` on the CPU (a buffer copy's source, a fill's,
/// a texture's, a plane's): a copy there is demoted. What the title's own threads read is not seen.
pub(crate) fn cpu_read(at: usize, len: usize) {
    if enabled() && len > 0 {
        demote_overlapping(at as u64, len as u64, 0, "a list step reads it on the CPU");
    }
}

/// A host copy was made, of `shadow`'s memory: copies of the same bytes that are watched are demoted
/// (the new one takes its bytes from title memory, which does not hold what shaders wrote there).
/// Not under the tables' locks.
pub(super) fn made(shadow: &Shadow) {
    if enabled() {
        demote_overlapping(shadow.start, shadow.len, shadow.id, "another host copy of the same memory was made");
    }
}

/// Pieces that were fetched from copies, by copy (consecutive ones together): for the watching.
pub(crate) fn fetched<'a>(pieces: impl Iterator<Item = (&'a Arc<Shadow>, usize, usize)>) {
    if !enabled() {
        return;
    }
    let mut run: Option<(&Arc<Shadow>, Vec<(usize, usize)>)> = None;
    for (shadow, lo, hi) in pieces {
        match &mut run {
            Some((last, ranges)) if Arc::ptr_eq(last, shadow) => ranges.push((lo, hi)),
            _ => {
                if let Some((last, ranges)) = run.take() {
                    last.elide_fetched(&ranges);
                }
                run = Some((shadow, vec![(lo, hi)]));
            }
        }
    }
    if let Some((last, ranges)) = run {
        last.elide_fetched(&ranges);
    }
}

/// A line for the frame lines, when watching.
#[cfg(feature = "diagnostics")]
pub(crate) fn log(frames: f64) {
    if !enabled() {
        return;
    }
    let skipped = STATS[3].swap(0, Ordering::Relaxed) as f64 / frames.max(1.0);
    let bytes = STATS[4].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames.max(1.0);
    let p: [u64; 6] = std::array::from_fn(|i| PROBE_STATS[i].load(Ordering::Relaxed));
    tracing::info!(
        "copy-back elision (VEXPORT_COPYBACK_ELIDE={}, on {}, from {} MB): {} copies promoted ({} MB), {} demoted; {skipped:.1} declarations a frame skipped ({bytes:.1} MB); \
         touch probe (VEXPORT_COPYBACK_PROBE, on {}), since the start: {} looks, {} MB of pages asked about, {} MB taken out of the working set; \
         copies found touched before being left out {}, after {}; with another view of their memory {}",
        mode(),
        on(),
        min_bytes() >> 20,
        STATS[0].load(Ordering::Relaxed),
        STATS[1].load(Ordering::Relaxed) >> 20,
        STATS[2].load(Ordering::Relaxed),
        probe_on(),
        p[0],
        p[1] * PAGE as u64 >> 20,
        p[2] * PAGE as u64 >> 20,
        p[3],
        p[4],
        p[5],
    );
}

impl Shadow {
    /// A new copy (a title buffer's, in the card's memory): the bytes of the ones that are watched are noted.
    pub(super) fn elide_note_bounds(&self) {
        if !enabled() || self.window || self.card.is_none() || self.len < min_bytes() {
            return;
        }
        let end = self.start.saturating_add(self.len);
        start_probe();
        let _ = BOUNDS[0].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(if cur == 0 { self.start } else { cur.min(self.start) }));
        BOUNDS[1].fetch_max(end, Ordering::Relaxed);
    }

    /// Whether the declaration of shaders' writes here is left out: the copy is promoted and the elision on.
    #[inline]
    pub(super) fn elide_skip(&self) -> bool {
        self.elide.load(Ordering::Acquire) == PROMOTED && on()
    }

    /// A declaration of `len` bytes was left out.
    pub(super) fn elide_skipped(&self, len: u64) {
        STATS[3].fetch_add(1, Ordering::Relaxed);
        STATS[4].fetch_add(len, Ordering::Relaxed);
    }

    /// Out of the elision for good; the copy is declared and compared as any.
    pub(super) fn elide_demote(&self, why: &'static str) {
        let was = self.elide.swap(DEMOTED, Ordering::AcqRel);
        if was == PROMOTED {
            STATS[0].fetch_sub(1, Ordering::Relaxed);
            STATS[1].fetch_sub(self.len, Ordering::Relaxed);
            STATS[2].fetch_add(1, Ordering::Relaxed);
            tracing::info!(start = format_args!("{:#x}", self.start), len = self.len, why, "copy no longer left out of the copy-back (VEXPORT_COPYBACK_ELIDE)");
        }
    }

    /// `ranges` (offsets in the copy) went up to the card's side: the CPU wrote them.
    pub(super) fn elide_uploaded(&self, ranges: &[(usize, usize)]) {
        if !enabled() || self.window || self.len < min_bytes() {
            return;
        }
        let state = self.elide.load(Ordering::Acquire);
        if state == DEMOTED || self.card.is_none() {
            return;
        }
        let demote = {
            let mut tracker = self.elide_track.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().filter(|r| r.0 < r.1).any(|&(a, b)| {
                let pieces = self.pieces(a, b);
                tracker.upload(mode(), state == PROMOTED, pieces.start, pieces.end)
            })
        };
        if demote {
            self.elide_demote("the CPU wrote it");
        }
    }

    /// `ranges` (offsets in the copy) were fetched from the card's side: shaders wrote them. May promote.
    pub(super) fn elide_fetched(&self, ranges: &[(usize, usize)]) {
        if self.window || self.len < min_bytes() || ranges.is_empty() || self.elide.load(Ordering::Acquire) != OBSERVING || self.card.is_none() {
            return;
        }
        let mut pieces: Vec<usize> = Vec::with_capacity(ranges.len());
        for &(lo, hi) in ranges {
            if lo < hi {
                pieces.extend(self.pieces(lo, hi));
            }
        }
        note_ours(self.id, &pieces);
        let (promote, demote) = self.elide_track.lock().unwrap_or_else(|e| e.into_inner()).fetch(mode(), crate::frame::current(), &pieces);
        if demote {
            self.elide_demote("uploads and fetches over the same pieces");
            return;
        }
        if !promote {
            return;
        }
        // Not before the probe has looked at what of it is not ours to write ([`probe_tick`]).
        if probe_on() && probe_looks(self.id) < PROBE_LOOKS_FIRST {
            return;
        }
        if has_overlap(self.start, self.len, self.id) {
            self.elide_demote("another host copy of the same memory");
            return;
        }
        if self.elide.compare_exchange(OBSERVING, PROMOTED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            // What shaders store there is not declared: only the dwords the title changes go up.
            self.keep_stores();
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(self.len, Ordering::Relaxed);
            tracing::info!(
                start = format_args!("{:#x}", self.start),
                len = self.len,
                "copy left out of the copy-back: nothing but shaders wrote it for {WARMUP_FRAMES} frames (VEXPORT_COPYBACK_ELIDE)"
            );
        }
    }

    /// Statistics when a copy goes.
    pub(super) fn elide_gone(&self) {
        if self.elide.load(Ordering::Relaxed) == PROMOTED {
            STATS[0].fetch_sub(1, Ordering::Relaxed);
            STATS[1].fetch_sub(self.len, Ordering::Relaxed);
        }
    }
}

// ------------------------------------------------------------------------------------------------ the touch probe

/// Whether the touch probe runs (`VEXPORT_COPYBACK_PROBE=1`, with the elision; off by default).
///
/// Off since its first runs (2026-12-01, sessions play-1201-004914 and the one after, Series X profile, RTX 5070 Ti,
/// 32 GB): frames took 420 to 650 ms in the world, nearly all of it the lists' steps (274 ms of a 293 ms frame), with
/// the probe having taken 1.1 to 1.4 GB of title memory out of the working set. The runtime reads that memory every
/// frame itself (the copies the list steps make, the refreshes), so each look sent those pages out and the next frame
/// faulted them back, from the page file when the PC was short of memory; and those reads of ours bring the pages
/// back as a title's read would, so the probe kept copies in the copy-back for the runtime's own reads. A probe
/// that only asks (no taking out), or one that tells our reads from the title's, is what would make it usable.
pub(super) fn probe_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| enabled() && std::env::var_os("VEXPORT_COPYBACK_PROBE").is_some_and(|v| v != "0"))
}

/// How often the probe looks.
const PROBE_EVERY: std::time::Duration = std::time::Duration::from_millis(500);
/// Looks at a copy before it may be left out.
const PROBE_LOOKS_FIRST: u32 = 2;
/// From a copy's promotion to its pages being taken out (ms): copies back already under way land first.
const PROBE_ARM_MS: u64 = 1000;
const PAGE: usize = 4096;
/// Pages asked about in one call.
const ASK_AT_ONCE: usize = 8192;

/// What the probe keeps of a copy.
#[derive(Default)]
struct Probe {
    /// Pieces (of 64 KiB, as [`super::pieces_of`] cuts them) that copies back of ours wrote since the last look,
    /// and in the look before.
    ours: [Vec<u64>; 2],
    /// Pieces taken out of the working set at the last look.
    out: Vec<u64>,
    looks: u32,
    /// A promoted copy: when its pages are to be taken out (ms since the probe began; 0 not yet set), and whether
    /// they were.
    arm_at: u64,
    armed: bool,
    /// Whether [`other_view`] was asked for it (once).
    views_seen: bool,
}

static PROBES: std::sync::Mutex<std::collections::BTreeMap<u64, Probe>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Looks, pages asked about, pages taken out, copies found touched before promotion, after it, and copies with
/// another view of their memory.
static PROBE_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn bit_set(bits: &mut Vec<u64>, n: usize) {
    let w = n / 64;
    if w >= bits.len() {
        bits.resize(w + 1, 0);
    }
    bits[w] |= 1 << (n % 64);
}

fn bit_has(bits: &[u64], n: usize) -> bool {
    bits.get(n / 64).is_some_and(|&w| w >> (n % 64) & 1 != 0)
}

/// Pieces `pieces` of copy `id` were written by a copy back of ours: the probe does not take them for the title's.
fn note_ours(id: u64, pieces: &[usize]) {
    if !probe_on() || pieces.is_empty() {
        return;
    }
    let mut probes = PROBES.lock().unwrap_or_else(|e| e.into_inner());
    let probe = probes.entry(id).or_default();
    for &p in pieces {
        bit_set(&mut probe.ours[0], p);
    }
}

fn probe_looks(id: u64) -> u32 {
    PROBES.lock().unwrap_or_else(|e| e.into_inner()).get(&id).map_or(0, |p| p.looks)
}

/// Of `n` pieces, those taken out at the last look (`out`) that nothing of ours wrote since (`ours_now`): a page of
/// them back in the working set was touched by another.
fn to_check(n: usize, out: &[u64], ours_now: &[u64]) -> Vec<usize> {
    (0..n).filter(|&p| bit_has(out, p) && !bit_has(ours_now, p)).collect()
}

/// Of `n` pieces, those nothing of ours wrote in this look's time nor the one before: these are taken out, and a
/// copy back under way lands in neither.
fn quiet(n: usize, ours: &[Vec<u64>; 2]) -> Vec<usize> {
    (0..n).filter(|&p| !bit_has(&ours[0], p) && !bit_has(&ours[1], p)).collect()
}

/// The whole pages of title memory that piece `piece` of a copy of `len` bytes from `start` holds: `[from, to)`.
fn pages_of_piece(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = super::piece_at(start, len, piece);
    let from = (start + lo).next_multiple_of(PAGE);
    let to = (start + hi) & !(PAGE - 1);
    (from, to.max(from))
}

/// Takes the pages of `pieces` out of the process's working set. `VirtualUnlock` on pages that are not locked does
/// that, and says it did not unlock them (`ERROR_NOT_LOCKED`): nothing is moved, nothing protected.
fn take_out(start: usize, len: usize, pieces: &[usize]) {
    for &piece in pieces {
        let (from, to) = pages_of_piece(start, len, piece);
        if from < to {
            // SAFETY: committed title memory of a live copy; the call only changes which pages are resident.
            unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(from as *const _, to - from) };
            PROBE_STATS[2].fetch_add(((to - from) / PAGE) as u64, Ordering::Relaxed);
        }
    }
}

/// Whether a page of `pieces` is in the working set.
fn any_back(start: usize, len: usize, pieces: &[usize]) -> bool {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut asked: Vec<[usize; 2]> = Vec::with_capacity(ASK_AT_ONCE);
    let ask = |asked: &mut Vec<[usize; 2]>| -> bool {
        if asked.is_empty() {
            return false;
        }
        PROBE_STATS[1].fetch_add(asked.len() as u64, Ordering::Relaxed);
        // SAFETY: our own process; `asked` holds that many entries of two words each, as the call fills them.
        let ok = unsafe {
            K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32)
        } != 0;
        // Bit 0 of the answer: the page is in the working set. A failed call is taken for a touch.
        let back = !ok || asked.iter().any(|a| a[1] & 1 != 0);
        asked.clear();
        back
    };
    for &piece in pieces {
        let (from, to) = pages_of_piece(start, len, piece);
        for page in (from..to).step_by(PAGE) {
            asked.push([page, 0]);
            if asked.len() == ASK_AT_ONCE && ask(&mut asked) {
                return true;
            }
        }
    }
    ask(&mut asked)
}

/// Whether some 64 KiB of `[start, start + len)` is shown at another address too (`crate::inplace`): a touch
/// through that view brings back its pages, not these, so the probe cannot see it.
fn other_view(start: usize, len: usize) -> bool {
    let first = start & !(PIECE - 1);
    let last = (start + len - 1) & !(PIECE - 1);
    // Not view memory at either end: none of it is (a copy is of one allocation).
    if crate::inplace::pages_of(first).is_empty() && crate::inplace::pages_of(last).is_empty() {
        return false;
    }
    (first..start + len).step_by(PIECE).any(|block| crate::inplace::pages_of(block).len() > 1)
}

const PIECE: usize = 64 << 10;

/// One look at every copy watched (see the module's note): observing, the pages taken out at the last look that
/// came back are a touch, and the copy is never left out; then the pieces nothing of ours wrote lately are taken out
/// again. Left out, the whole copy is taken out once copies back under way have landed, and a page back puts it
/// back in the copy-back at once.
///
/// The table of probes ([`PROBES`]) is held only to read and write a copy's few numbers, never across a call to
/// the system or another lock: the copies back note what they write in it ([`note_ours`]) on the threads that land
/// them, and the first version held it across a whole look (with a look at the views of every 64 KiB of every
/// copy): frames took 450 to 650 ms waiting for it (session play-1201-004914).
fn probe_tick(now_ms: u64) {
    let copies: Vec<Arc<Shadow>> = {
        let carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
        carded
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .filter(|s| !s.window && s.card.is_some() && s.len >= min_bytes() && s.elide.load(Ordering::Acquire) != DEMOTED)
            .collect()
    };
    PROBES.lock().unwrap_or_else(|e| e.into_inner()).retain(|id, _| copies.iter().any(|s| s.id == *id));
    for shadow in &copies {
        let (start, len) = (shadow.start as usize, shadow.len as usize);
        let n = super::pieces_of(start, 0, len).end;
        PROBE_STATS[0].fetch_add(1, Ordering::Relaxed);
        // A copy's numbers, taken under the lock; what was written since the last look moves to "the look before".
        let (views_seen, out, now, before, arm_at, armed) = {
            let mut probes = PROBES.lock().unwrap_or_else(|e| e.into_inner());
            let probe = probes.entry(shadow.id).or_default();
            let now = std::mem::take(&mut probe.ours[0]);
            let before = std::mem::replace(&mut probe.ours[1], now.clone());
            probe.looks += 1;
            (probe.views_seen, probe.out.clone(), now, before, probe.arm_at, probe.armed)
        };
        // Once a copy: whether its memory is shown at another address too.
        if !views_seen {
            if other_view(start, len) {
                PROBE_STATS[5].fetch_add(1, Ordering::Relaxed);
                shadow.elide_demote("another view shows its memory: the touch probe cannot see reads through it");
                shadow.elide.store(DEMOTED, Ordering::Release);
                continue;
            }
            if let Some(probe) = PROBES.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&shadow.id) {
                probe.views_seen = true;
            }
        }
        match shadow.elide.load(Ordering::Acquire) {
            OBSERVING => {
                if any_back(start, len, &to_check(n, &out, &now)) {
                    PROBE_STATS[3].fetch_add(1, Ordering::Relaxed);
                    shadow.elide.store(DEMOTED, Ordering::Release);
                    tracing::info!(
                        start = format_args!("{start:#x}"),
                        len,
                        "copy kept in the copy-back: the title's threads touch its memory (VEXPORT_COPYBACK_PROBE)"
                    );
                    continue;
                }
                let quiet = quiet(n, &[now, before]);
                take_out(start, len, &quiet);
                let mut bits = Vec::new();
                for p in quiet {
                    bit_set(&mut bits, p);
                }
                if let Some(probe) = PROBES.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&shadow.id) {
                    probe.out = bits;
                }
            }
            PROMOTED => {
                let set = |f: &dyn Fn(&mut Probe)| {
                    if let Some(probe) = PROBES.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&shadow.id) {
                        f(probe);
                    }
                };
                if arm_at == 0 {
                    set(&|p| p.arm_at = now_ms + PROBE_ARM_MS);
                } else if now_ms < arm_at {
                } else if !armed {
                    let all: Vec<usize> = (0..n).collect();
                    take_out(start, len, &all);
                    set(&|p| p.armed = true);
                } else if any_back(start, len, &(0..n).collect::<Vec<_>>()) {
                    PROBE_STATS[4].fetch_add(1, Ordering::Relaxed);
                    shadow.elide_demote("the title's threads touched its memory after it was left out (VEXPORT_COPYBACK_PROBE)");
                }
            }
            _ => {}
        }
    }
}

/// Starts the probe's thread, once.
fn start_probe() {
    static STARTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    if !probe_on() {
        return;
    }
    STARTED.get_or_init(|| {
        let began = std::time::Instant::now();
        let started = std::thread::Builder::new().name("vexport copy-back probe".into()).spawn(move || {
            let mut said = std::time::Instant::now() - std::time::Duration::from_secs(60);
            loop {
                std::thread::sleep(PROBE_EVERY);
                let at = std::time::Instant::now();
                probe_tick(began.elapsed().as_millis() as u64);
                // A look that takes long is said (once in 10 s at most): it runs beside the frame, not in it.
                let took = at.elapsed();
                if took > std::time::Duration::from_millis(100) && said.elapsed() > std::time::Duration::from_secs(10) {
                    said = std::time::Instant::now();
                    tracing::warn!(ms = took.as_millis() as u64, "a look of the copy-back touch probe took long (VEXPORT_COPYBACK_PROBE)");
                }
            }
        });
        if let Err(e) = started {
            tracing::warn!(error = %e, "the copy-back touch probe did not start: copies stay in the copy-back");
        }
    });
}

#[cfg(test)]
mod probe_tests {
    use super::{bit_has, bit_set, pages_of_piece, quiet, to_check, PAGE, PIECE};

    fn bits(of: &[usize]) -> Vec<u64> {
        let mut b = Vec::new();
        for &p in of {
            bit_set(&mut b, p);
        }
        b
    }

    /// Pieces our copies back wrote in this look or the last are not taken out; of those taken out, the ones we
    /// wrote since are not looked at.
    #[test]
    fn only_what_nothing_of_ours_wrote_is_taken_out_and_looked_at() {
        let ours = [bits(&[1, 2]), bits(&[2, 5])];
        assert_eq!(quiet(7, &ours), vec![0, 3, 4, 6]);
        let out = bits(&[0, 3, 4, 6]);
        assert_eq!(to_check(7, &out, &bits(&[3])), vec![0, 4, 6]);
        assert!(bit_has(&out, 6) && !bit_has(&out, 7));
    }

    /// A piece's whole pages only: the edges of a copy that do not fill a page are not taken out nor asked about.
    #[test]
    fn a_piece_s_pages_are_whole_pages_within_the_copy() {
        // A copy from 0x1_0100 of 0x2_0000 bytes: piece 0 is [0x1_0100, 0x2_0000), its whole pages from 0x1_1000.
        let start = 0x1_0100;
        assert_eq!(pages_of_piece(start, 0x2_0000, 0), (0x1_1000, 0x2_0000));
        assert_eq!(pages_of_piece(start, 0x2_0000, 1), (0x2_0000, 0x3_0000));
        // The last piece ends at 0x3_0100: its last whole page ends at 0x3_0000.
        assert_eq!(pages_of_piece(start, 0x2_0000, 2), (0x3_0000, 0x3_0000));
        assert_eq!(PIECE % PAGE, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(n: usize) -> Vec<usize> {
        (0..n).collect()
    }

    /// Mode 1: warmed up from the first fetch, enough pieces, and no upload since: promoted. An upload
    /// after that ends it; uploads before it start the window over, and too many end the watching.
    #[test]
    fn mode_one_promotes_after_warmup_and_demotes_on_upload() {
        let mut t = Tracker::default();
        // The boot upload starts the window over.
        assert!(!t.upload(1, false, 0, 16));
        assert_eq!(t.fetch(1, 2, &run(8)), (false, false));
        assert_eq!(t.fetch(1, 2 + WARMUP_FRAMES - 1, &run(MIN_FETCHED_PIECES as usize)), (false, false));
        assert_eq!(t.fetch(1, 2 + WARMUP_FRAMES, &[0]), (true, false));
        assert!(t.upload(1, true, 5, 6));
    }

    #[test]
    fn too_many_uploads_while_watching_end_the_watching() {
        let mut t = Tracker::default();
        for _ in 0..MAX_RESETS {
            assert!(!t.upload(1, false, 0, 1));
        }
        assert!(t.upload(1, false, 0, 1));
    }

    #[test]
    fn an_empty_range_is_nothing() {
        let mut t = Tracker::default();
        assert!(!t.upload(1, true, 3, 3));
        assert_eq!(t.fetch(1, 9, &[]), (false, false));
        // (and does not start the window)
        assert_eq!(t.window_start, 0);
    }

    /// Too few pieces fetched do not promote however long the wait; neither do enough in too few frames.
    #[test]
    fn it_takes_both_enough_pieces_and_enough_frames() {
        let mut t = Tracker::default();
        assert_eq!(t.fetch(1, 10, &run(MIN_FETCHED_PIECES as usize)), (false, false));
        assert_eq!(t.fetch(1, 10 + WARMUP_FRAMES - 1, &[1]), (false, false));
        let mut t = Tracker::default();
        assert_eq!(t.fetch(1, 10, &[0]), (false, false));
        assert_eq!(t.fetch(1, 10 + 10 * WARMUP_FRAMES, &[0]), (false, false));
    }

    /// Mode 2: uploads over other pieces than the ones fetched are fine, before and after promotion; one over a
    /// fetched piece ends it; before promotion it starts over.
    #[test]
    fn mode_two_allows_apart_uploads_and_demotes_on_overlap() {
        let mut t = Tracker::default();
        assert!(!t.upload(2, false, 0, 4));
        let gpu: Vec<usize> = (10..10 + MIN_FETCHED_PIECES as usize).collect();
        assert_eq!(t.fetch(2, 1, &gpu), (false, false));
        assert!(!t.upload(2, false, 0, 4));
        assert_eq!(t.fetch(2, 1 + WARMUP_FRAMES, &[10]), (true, false));
        assert!(!t.upload(2, true, 0, 4));
        assert!(t.upload(2, true, 10, 11));
    }

    /// Mode 2: a piece fetched that was uploaded to before starts the window over, with the pieces forgotten.
    #[test]
    fn mode_two_fetch_over_an_uploaded_piece_starts_over() {
        let mut t = Tracker::default();
        assert!(!t.upload(2, false, 4, 6));
        assert_eq!(t.fetch(2, 5, &[3, 4]), (false, false));
        assert_eq!(t.resets, 1);
        // Forgotten: the same piece is not found uploaded now.
        assert_eq!(t.fetch(2, 6, &[4]), (false, false));
        assert_eq!(t.resets, 1);
        // An overlapping upload before promotion starts over too, and the fetched piece is forgotten.
        assert!(!t.upload(2, false, 4, 5));
        assert_eq!(t.resets, 2);
        assert_eq!(t.fetch(2, 7, &[4]), (false, false));
    }

    /// Mode 2 ends the watching after as many starts over as mode 1.
    #[test]
    fn mode_two_gives_up_too() {
        let mut t = Tracker::default();
        for _ in 0..MAX_RESETS {
            assert!(!t.upload(2, false, 0, 1));
            assert_eq!(t.fetch(2, 1, &[0]), (false, false));
        }
        assert!(!t.upload(2, false, 0, 1));
        assert_eq!(t.fetch(2, 1, &[0]), (false, true));
    }

    #[test]
    fn bits_grow_to_the_piece() {
        let mut bits = Vec::new();
        assert!(!Tracker::has(&bits, 1000));
        Tracker::set(&mut bits, 1000);
        assert!(Tracker::has(&bits, 1000));
        assert!(!Tracker::has(&bits, 999));
        assert!(!Tracker::has(&bits, 100_000));
    }
}
