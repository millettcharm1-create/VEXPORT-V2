//! One copy of the title's GPU read-only memory (`VEXPORT_TITLE_ONE_COPY`, policy.rs `TitleOneCopy`, off).
//!
//! The console has one memory; the PC runtime keeps the title's memory (pagefile-backed sections of physical
//! pages, `vexport-hle` xmem.rs) and host copies of what the card reads (`crate::shadow`: title buffers, their
//! card sides, windows). In gameplay that is 29-30 GB private on a 32 GB PC. Emulators keep one copy by mapping
//! (yuzu's fastmem maps the guest's memory into the host's at fixed offsets; shadPS4 moves toward GPU memory
//! mapped at the guest's address with `VK_EXT_map_memory_placed`, which D3D12 does not have).
//!
//! What D3D12 has, measured in inplace.rs: `OpenExistingHeapFromFileMapping` opens a section made with
//! `SEC_COMMIT` as a heap (the heap is the section's pages, not a view; it locks nothing: 256 MiB in 0.2 ms, no
//! working set), and refuses `SEC_RESERVE`, how xmem made the sections on Windows. With the switch xmem makes
//! them `SEC_COMMIT` (xmem.rs `whole_sections`), and here a new copy of title memory that is
//!
//! - wholly GPU read-only (`crate::memclass`: the console's shaders cannot write it, so nothing comes back),
//! - one run of one view of such a section (`super::pool_run`: scattered pages need one buffer each and are left),
//! - with `VEXPORT_GPU_READ_ONLY_NO_BACK` on (shader writes declared over it are left out of the copy-back), and
//! - not a big title buffer that gets a side in the card's memory, unless the switch is 2,
//!
//! is a buffer placed at the view's offset in the section's heap (`super::place_in_pool`, the same placement
//! `VEXPORT_INPLACE_PAGE_POOL` makes under Wine), instead of a host copy: no CPU side, no card side, no refresh,
//! no guard. Everything else is copied as before. The rules of inplace.rs hold: the placed buffer is
//! `ALLOW_CROSS_ADAPTER` (`super::place`), placed on a 64 KiB line of the section (the view's offset rounded down,
//! the rest a bias into it), and nothing is ever tile-mapped into such a heap (it would remove the device).
//!
//! What it trades: the card reads such memory across the bus (PCIe 5.0 x16 on the RTX 5070 Ti test PC) at every
//! use, where a host copy in the card's memory is read at the card's own speed. Renderer ports 1 and 5, which read
//! all title buffers so, measured 6.4 fps against 20.4 with copies (2026-11-30, docs/findings.md); GPU read-only
//! memory alone, as here, is not measured yet. The title's CPU writes are in what the card reads at its next
//! submission, as on the console, but also while a submission still in the air reads it (the console's title
//! does not write what its GPU still reads; not measured here).
//!
//! A remap, an unmap or a free of the title's lets go of what is placed over the range
//! (`super::title_memory_freeing`, as for the page pool), and a placement that raced a remap is dropped
//! (`super::still_shows`).

use std::sync::atomic::{AtomicU64, Ordering};

use super::{Placed, STATS, not_run_kind, place_in_pool, pool_run, still_shows};

/// `VEXPORT_TITLE_ONE_COPY` as a level: 0 off, 1 on (windows and title buffers that do not get a side in the
/// card's memory), 2 also the big title buffers with a card side. Read once; [`one_copy_for`] asks the policy row
/// as well, so `VEXPORT_AB` can switch it by turns.
fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("VEXPORT_TITLE_ONE_COPY").ok().as_deref().map(str::trim) {
        None | Some("0") => 0,
        Some("2") => 2,
        Some(_) => 1,
    })
}

/// Since the start: copies placed (windows, title buffers) and their bytes; turned down, with their bytes: not
/// wholly GPU read-only, not one run of a committed section, a big card buffer (the switch at 1), the copy-back
/// would take shader writes (`VEXPORT_GPU_READ_ONLY_NO_BACK` off), refused by the host; and placements dropped at
/// once because the title remapped meanwhile.
static ONE: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];

mod at {
    pub(super) const WINDOWS: usize = 0;
    pub(super) const WINDOW_BYTES: usize = 1;
    pub(super) const BUFFERS: usize = 2;
    pub(super) const BUFFER_BYTES: usize = 3;
    pub(super) const CLASS: usize = 4;
    pub(super) const CLASS_BYTES: usize = 5;
    pub(super) const NOT_RUN: usize = 6;
    pub(super) const NOT_RUN_BYTES: usize = 7;
    pub(super) const BIG: usize = 8;
    pub(super) const BIG_BYTES: usize = 9;
    pub(super) const BACK: usize = 10;
    pub(super) const BACK_BYTES: usize = 11;
    pub(super) const HOST: usize = 12;
    pub(super) const HOST_BYTES: usize = 13;
    pub(super) const DROPPED: usize = 14;
}

fn turned_down(which: usize, len: u64) -> Option<Placed> {
    ONE[which].fetch_add(1, Ordering::Relaxed);
    ONE[which + 1].fetch_add(len, Ordering::Relaxed);
    None
}

/// Since the start, of those turned down as not one run of a committed section ([`super::not_run_kind`]): count and
/// bytes where no view holds the first byte, where views hold a part only, where views of more than one place hold
/// it, and where it is one run of a section not made committed.
static WHY_NOT_RUN: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Since the start ([`one_copy_trimmed`]): windows cut to the run their ask lies in and placed so, their bytes, and
/// the bytes of the whole windows they stand in for; cuts tried that were turned down after all.
static TRIMMED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether a window that is not one run is cut to the run its ask lies in (`VEXPORT_TITLE_ONE_COPY_TRIM=1`, off
/// unless set; only with `VEXPORT_TITLE_ONE_COPY` on).
///
/// Windows are cut on a grid of 4 MiB (`crate::shadow`'s `WINDOW`), and the title shows its physical pages in views
/// of 64 KiB and up placed where it likes: in play-1204-160912 (Series X, an RTX 5070 Ti, a 32 GB PC) 4,306 windows
/// (5,553 MB) were turned down as not one run of a committed section, against 1,413 (2,180 MB) placed. An ask with a
/// length (a descriptor's view) reads only its own bytes; when those are one run, a window of the run within the
/// grid's window holds the ask and is read where it lies. Every ask in the same run and grid window gets the same
/// cut, so it is made once (`crate::shadow`'s `loose`).
pub(crate) fn trim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| level() > 0 && std::env::var_os("VEXPORT_TITLE_ONE_COPY_TRIM").is_some_and(|v| v == "1"))
}

/// A window cut to `[start, start + len)` ([`super::run_within`]) in place of the whole window of `whole` bytes,
/// read where it lies, under the rules of [`one_copy_for`] but counted apart: `None` leaves the caller to the whole
/// window, as before.
pub(crate) fn one_copy_trimmed(start: u64, len: u64, whole: u64) -> Option<Placed> {
    let placed = one_copy(start, len, true, false, false);
    match &placed {
        Some(_) => {
            TRIMMED[0].fetch_add(1, Ordering::Relaxed);
            TRIMMED[1].fetch_add(len, Ordering::Relaxed);
            TRIMMED[2].fetch_add(whole, Ordering::Relaxed);
        }
        None => {
            TRIMMED[3].fetch_add(1, Ordering::Relaxed);
        }
    }
    placed
}

/// Why title memory is not served in place, by what [`one_copy_for`] knows: `None` if it may be.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum NotOne {
    /// Not wholly GPU read-only (or no class known).
    Class,
    /// A big title buffer with a side in the card's memory, and the switch at 1.
    Big,
    /// `VEXPORT_GPU_READ_ONLY_NO_BACK` is off: shader writes over it would be copied back from a copy.
    Back,
}

/// The rules that need no look at the views: the memory's class, whether the copy would be a big card buffer
/// (`big`) and the switch's `level`, and whether the copy-back leaves GPU read-only memory out (`no_back`).
pub(crate) fn rules(class: Option<crate::memclass::Class>, big: bool, level: u8, no_back: bool) -> Option<NotOne> {
    if class != Some(crate::memclass::Class::GpuReadOnly) {
        return Some(NotOne::Class);
    }
    if !no_back {
        return Some(NotOne::Back);
    }
    if big && level < 2 {
        return Some(NotOne::Big);
    }
    None
}

/// Title memory `[start, start + len)` read where it lies, for a new window (`window`) or title buffer copy, if
/// the strategy is on and the memory fits the rules above; `None` leaves the caller to make a copy, as before.
/// `big`: a title buffer that would get a side in the card's memory.
pub(crate) fn one_copy_for(start: u64, len: u64, window: bool, big: bool) -> Option<Placed> {
    one_copy(start, len, window, big, true)
}

/// [`one_copy_for`], with what is turned down counted (`count`) or not (a cut window, [`one_copy_trimmed`]).
fn one_copy(start: u64, len: u64, window: bool, big: bool, count: bool) -> Option<Placed> {
    if level() == 0 || !crate::policy::on(crate::policy::Strategy::TitleOneCopy) {
        return None;
    }
    let down = |which: usize| if count { turned_down(which, len) } else { None };
    let no_back = crate::policy::on(crate::policy::Strategy::GpuReadOnlyNoBack);
    match rules(crate::memclass::class_of(start, len), big, level(), no_back) {
        Some(NotOne::Class) => return down(at::CLASS),
        Some(NotOne::Back) => return down(at::BACK),
        Some(NotOne::Big) => return down(at::BIG),
        None => {}
    }
    let Some(run) = pool_run(start as usize, len as usize, || true) else {
        if count {
            let why = not_run_kind(start as usize, len as usize);
            WHY_NOT_RUN[2 * why].fetch_add(1, Ordering::Relaxed);
            WHY_NOT_RUN[2 * why + 1].fetch_add(len, Ordering::Relaxed);
        }
        return down(at::NOT_RUN);
    };
    let host = crate::host::host()?;
    match place_in_pool(&host.device, run.0, run.1, start, len) {
        Ok(placed) => {
            // Counted as `place_for` counts (the copy's drop takes it off with `gone`, and
            // `title_memory_freeing` looks only while something is counted), before the views are looked at
            // again: a remap after that look finds it counted.
            let stat = if window { 0 } else { 2 };
            STATS[stat].fetch_add(1, Ordering::SeqCst);
            STATS[stat + 1].fetch_add(len, Ordering::SeqCst);
            if !still_shows(start as usize, len as usize, run) {
                super::gone(window, len);
                ONE[at::DROPPED].fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let (n, bytes) = if window { (at::WINDOWS, at::WINDOW_BYTES) } else { (at::BUFFERS, at::BUFFER_BYTES) };
            ONE[n].fetch_add(1, Ordering::Relaxed);
            ONE[bytes].fetch_add(len, Ordering::Relaxed);
            Some(placed)
        }
        Err(e) => {
            if let Some(e) = e
                && ONE[at::HOST].load(Ordering::Relaxed) < 8
            {
                tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "VEXPORT_TITLE_ONE_COPY: not opened in place, a copy instead");
            }
            down(at::HOST)
        }
    }
}

/// Whether the one-copy line is wanted (the switch was read on).
pub(crate) fn on() -> bool {
    level() > 0
}

/// The one-copy line: bytes served in place now (every kind of in-place copy, `super::STATS`) against bytes of
/// host copies of title memory alive now (`crate::shadow::live_copies`), what this strategy placed since the start and
/// what it turned down, by why.
pub(crate) fn line() -> String {
    let s: Vec<u64> = ONE.iter().map(|n| n.load(Ordering::Relaxed)).collect();
    let mb = |b: u64| b >> 20;
    let copies = crate::shadow::live_copies();
    let in_place = STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed);
    format!(
        "one copy (VEXPORT_TITLE_ONE_COPY): {} MB of title memory served in place now, {} MB in {} host copies of title memory \
         alive (copied); placed by it since the start: {} windows {} MB, {} title buffers {} MB; turned down: {} not wholly GPU read-only \
         {} MB, {} not one run of a committed section {} MB, {} big card buffers {} MB (VEXPORT_TITLE_ONE_COPY=2 takes them), {} with \
         VEXPORT_GPU_READ_ONLY_NO_BACK off {} MB, {} refused by the host {} MB; {} dropped at once (remapped meanwhile); \
         of those not one run: {} {} MB in no view, {} {} MB with holes, {} {} MB of views of more than one place, {} {} MB \
         a run of a section not committed; cut to the run of their ask (VEXPORT_TITLE_ONE_COPY_TRIM {}): {} windows \
         {} MB placed in place of {} MB of whole windows, {} cuts turned down",
        mb(in_place),
        mb(copies[1]),
        copies[0],
        s[at::WINDOWS],
        mb(s[at::WINDOW_BYTES]),
        s[at::BUFFERS],
        mb(s[at::BUFFER_BYTES]),
        s[at::CLASS],
        mb(s[at::CLASS_BYTES]),
        s[at::NOT_RUN],
        mb(s[at::NOT_RUN_BYTES]),
        s[at::BIG],
        mb(s[at::BIG_BYTES]),
        s[at::BACK],
        mb(s[at::BACK_BYTES]),
        s[at::HOST],
        mb(s[at::HOST_BYTES]),
        s[at::DROPPED],
        WHY_NOT_RUN[0].load(Ordering::Relaxed),
        mb(WHY_NOT_RUN[1].load(Ordering::Relaxed)),
        WHY_NOT_RUN[2].load(Ordering::Relaxed),
        mb(WHY_NOT_RUN[3].load(Ordering::Relaxed)),
        WHY_NOT_RUN[4].load(Ordering::Relaxed),
        mb(WHY_NOT_RUN[5].load(Ordering::Relaxed)),
        WHY_NOT_RUN[6].load(Ordering::Relaxed),
        mb(WHY_NOT_RUN[7].load(Ordering::Relaxed)),
        if trim() { "on" } else { "off" },
        TRIMMED[0].load(Ordering::Relaxed),
        mb(TRIMMED[1].load(Ordering::Relaxed)),
        mb(TRIMMED[2].load(Ordering::Relaxed)),
        TRIMMED[3].load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::{NotOne, rules};
    use crate::memclass::Class;

    /// Only wholly GPU read-only memory, only with the copy-back leaving it out, and big card buffers only at 2.
    #[test]
    fn only_gpu_read_only_memory_is_served_in_place() {
        assert_eq!(rules(Some(Class::GpuReadOnly), false, 1, true), None);
        assert_eq!(rules(Some(Class::GpuReadOnly), true, 2, true), None);
        assert_eq!(rules(Some(Class::GpuReadOnly), true, 1, true), Some(NotOne::Big));
        assert_eq!(rules(Some(Class::GpuReadOnly), false, 1, false), Some(NotOne::Back));
        assert_eq!(rules(None, false, 2, true), Some(NotOne::Class));
        for class in [Class::WriteCombined, Class::Shared, Class::CpuOnly] {
            assert_eq!(rules(Some(class), false, 2, true), Some(NotOne::Class), "{class:?}");
        }
    }
}
