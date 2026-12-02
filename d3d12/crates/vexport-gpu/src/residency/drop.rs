//! Letting go of host copies that can be made again from title memory while the PC runs short
//! (`VEXPORT_DROP_REBUILDABLE`, policy.rs `DropRebuildable`, off by default, not measured yet), and the card sides
//! of windows not used lately put last in line for the card's memory while the card's budget is short.
//!
//! The console has one memory; we keep host copies of title memory beside it. Many are caches only: a window of
//! title memory outside buffers (`crate::shadow`, nothing declared to write it) is filled from title memory on its
//! first refresh, and a texture's staging buffer (`crate::texture`) is detiled from title memory and only spares an
//! upload. Under pressure they stayed in the PC's memory until their idle time ran out (2-5 s at low free memory,
//! 1 s with `VEXPORT_PC_BUDGET`) while the title's own pages went out to disk: driving fast on a 32 GB PC, free
//! memory under 1 GB, 10,000+ page faults a frame and 5-7 fps, crashes with under 1 GB free (2026-12-01/02).
//!
//! With the switch, at each sweep (`host::sweep`, once a second), when the PC's free physical memory is under
//! [`free_line`] (`VEXPORT_DROP_REBUILDABLE_FREE_MB`, 2048): of the windows and staging buffers the usual sweep
//! could let go but for their idle time ([`MIN_IDLE_MS`] and 4 frames are enough here), the ones used longest ago go
//! first, until the shortfall to the line and [`MARGIN`] is let go or [`most_per_sweep`]
//! (`VEXPORT_DROP_REBUILDABLE_MB`, 1024) is. What a list or a slot holds stays, as do windows shaders were declared
//! to write (their bytes need not be in title memory: `VEXPORT_WC_NO_BACK`, the GPU read-only rules) and those with a
//! copy-back pending. What goes waits for the bury lag (`host::retire`). The next use makes it again from title
//! memory by the usual paths (`shadow::loose`, `texture::staging`), and that is counted here: bytes let go and made
//! again, so a run says whether it churns.
//!
//! Card: while the card's use is at [`CARD_SHORT_PERCENT`] of its budget or more, the card sides of windows
//! (`shadow::rebuild::card_windows`) not asked for in [`CARD_IDLE_MS`] get `D3D12_RESIDENCY_PRIORITY_MINIMUM`, so that
//! the system moves them out of the card's memory before what is drawn now; one asked for again goes back to
//! `NORMAL` at the next sweep. Only the priority: nothing is evicted, since a list that reads an evicted buffer is a
//! device loss, and the title's lists name these by address in tables we do not walk. Title buffers' card copies are
//! left alone (whether they are idle is not kept), and textures' host copies have their own sweep under card
//! pressure (`resource::let_go_idle`, `host::vram_keep`).
//!
//! Not used: `OfferVirtualMemory` / `DiscardVirtualMemory`. These copies are D3D12 upload or custom heaps the driver
//! made and mapped; offering their pages is not something D3D12 documents, and a buffer the card may read through
//! the bus must not lose its pages under it. Letting the buffer go is what D3D12 allows.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const MIB: u64 = 1 << 20;

/// The least time, with 4 frames, a copy must have gone unused to be let go here. The usual sweep's own times are
/// 2-5 s at low free memory (`host::ram_idle_ms`) and 1 s with `VEXPORT_PC_BUDGET`; half a second still keeps what
/// the frames of the last half second used.
pub(crate) const MIN_IDLE_MS: u64 = 500;
/// Let go past the line by this much, so that one sweep's freeing is not used up by the title within the second.
const MARGIN: u64 = 512 * MIB;
/// The card is short at this share of its budget in use (`Host::video_memory`'s second over its first).
const CARD_SHORT_PERCENT: u64 = 90;
/// A window's card side not asked for in this long goes last in line for the card's memory while it is short.
const CARD_IDLE_MS: u64 = 2000;

/// Whether the strategy is on now (`VEXPORT_DROP_REBUILDABLE`; `VEXPORT_AB` may switch it by turns).
pub(crate) fn on() -> bool {
    crate::policy::on(crate::policy::Strategy::DropRebuildable)
}

fn mb_setting(value: Option<&str>, default_mb: u64) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default_mb).saturating_mul(MIB)
}

/// `VEXPORT_DROP_REBUILDABLE_FREE_MB`: under this much free physical memory copies are let go (2048).
fn free_line() -> u64 {
    static AT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        let name = "VEXPORT_DROP_REBUILDABLE_FREE_MB";
        mb_setting(std::env::var(name).ok().as_deref(), 2048)
    })
}

/// `VEXPORT_DROP_REBUILDABLE_MB`: the most let go in one sweep (1024; 0: nothing, the card part only).
fn most_per_sweep() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let name = "VEXPORT_DROP_REBUILDABLE_MB";
        mb_setting(std::env::var(name).ok().as_deref(), 1024)
    })
}

/// How many bytes to let go at `free` bytes free: up to the line and the margin, at most `most`; none at or over
/// the line.
fn want(free: u64, line: u64, most: u64) -> u64 {
    if free >= line { 0 } else { (line + MARGIN - free).min(most) }
}

/// Of what can go, which: `(used, bytes)` each, `used` a `host::moment` (frame above, tenths of a second below, so
/// a smaller one is older). The oldest first; at the same moment the larger first. Until `want` bytes are chosen.
/// Returns the indices chosen.
fn pick(candidates: &[(u64, u64)], want: u64) -> Vec<usize> {
    if want == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_unstable_by_key(|&i| (candidates[i].0, std::cmp::Reverse(candidates[i].1)));
    let mut sum = 0u64;
    let mut out = Vec::new();
    for i in order {
        if sum >= want {
            break;
        }
        sum = sum.saturating_add(candidates[i].1);
        out.push(i);
    }
    out
}

/// The kinds counted.
const WINDOWS: usize = 0;
const STAGING: usize = 1;
/// Since the start, by kind: let go here (count, bytes) and made again after it (count, bytes).
static DROPPED: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
static REBUILT: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
/// Sweeps that let something go; and the bytes of windows idle enough but kept because shaders were declared to
/// write them, at the last such sweep.
static SWEEPS: AtomicU64 = AtomicU64::new(0);
static KEPT_WRITTEN: AtomicU64 = AtomicU64::new(0);
/// Card sides lowered to the least priority, raised again, and refused by D3D12 (a placed buffer has no residency
/// of its own: its heap has), since the start.
static CARD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// What was let go here and not made again yet, so that its making again is counted: by kind and key (a window's
/// start and bytes; a staging buffer's texture), when it went (ms). Looked at only once something went
/// ([`ANY`]), so with the switch off the paths that make copies pay a load of a flag.
static GONE: Mutex<Option<HashMap<(usize, u64, u64), u64>>> = Mutex::new(None);
static ANY: AtomicBool = AtomicBool::new(false);
/// The most keys [`GONE`] keeps: past it, those gone longest are forgotten (their making again is not counted).
const GONE_MOST: usize = 1 << 16;

fn note_gone(kind: usize, keys: impl Iterator<Item = (u64, u64, u64)>) {
    let now = crate::host::coarse_ms();
    let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
    let gone = gone.get_or_insert_with(HashMap::new);
    for (a, b, bytes) in keys {
        gone.insert((kind, a, b), now);
        DROPPED[kind][0].fetch_add(1, Ordering::Relaxed);
        DROPPED[kind][1].fetch_add(bytes, Ordering::Relaxed);
    }
    if gone.len() > GONE_MOST {
        let mut times: Vec<u64> = gone.values().copied().collect();
        times.sort_unstable();
        let cut = times[gone.len() - GONE_MOST / 2];
        gone.retain(|_, &mut at| at >= cut);
    }
    ANY.store(true, Ordering::Release);
}

fn made(kind: usize, a: u64, b: u64, bytes: u64) {
    if !ANY.load(Ordering::Acquire) {
        return;
    }
    let was = GONE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|g| g.remove(&(kind, a, b)));
    if was.is_some() {
        REBUILT[kind][0].fetch_add(1, Ordering::Relaxed);
        REBUILT[kind][1].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// A window of title memory `[start, start + len)` was made (`shadow::loose`): counted if it was let go here.
pub(crate) fn window_made(start: u64, len: u64) {
    made(WINDOWS, start, len, len);
}

/// A staging buffer of `bytes` was made for title texture `texture` (`texture::staging`): counted if its last one
/// was let go here.
pub(crate) fn staging_made(texture: usize, bytes: u64) {
    made(STAGING, texture as u64, 0, bytes);
}

/// Once a sweep (`host::sweep`, after the usual letting go): `memory` is `Host::video_memory`'s.
pub(crate) fn sweep(memory: Option<[u64; 4]>) {
    if !on() {
        return;
    }
    card(memory);
    let Some(free) = crate::host::available_physical_ram() else { return };
    let want = want(free, free_line(), most_per_sweep());
    if want == 0 {
        return;
    }
    let (windows, written) = crate::shadow::rebuild::candidates(MIN_IDLE_MS);
    KEPT_WRITTEN.store(written, Ordering::Relaxed);
    let staging = crate::texture::rebuild::candidates(MIN_IDLE_MS);
    // One list, oldest first, whatever the kind.
    let all: Vec<(u64, u64)> =
        windows.iter().map(|w| (w.used, w.bytes)).chain(staging.iter().map(|s| (s.used, s.bytes))).collect();
    let chosen = pick(&all, want);
    if chosen.is_empty() {
        return;
    }
    let (mut window_keys, mut textures) = (Vec::new(), Vec::new());
    for i in chosen {
        if i < windows.len() {
            window_keys.push(windows[i].key);
        } else {
            textures.push(staging[i - windows.len()].texture);
        }
    }
    let went_windows = crate::shadow::rebuild::let_go(&window_keys, MIN_IDLE_MS);
    let went_staging = crate::texture::rebuild::let_go(&textures, MIN_IDLE_MS);
    let bytes: u64 = went_windows.iter().map(|w| w.1).sum::<u64>() + went_staging.iter().map(|s| s.1).sum::<u64>();
    let (nw, ns) = (went_windows.len(), went_staging.len());
    note_gone(WINDOWS, went_windows.into_iter().map(|(start, len)| (start, len, len)));
    note_gone(STAGING, went_staging.into_iter().map(|(texture, bytes)| (texture as u64, 0, bytes)));
    if nw + ns > 0 {
        SWEEPS.fetch_add(1, Ordering::Relaxed);
        crate::host::trail(|| {
            format!(
                "sweep: the PC short ({} MB free, line {} MB): let go, oldest first, {nw} windows and {ns} staging buffers that title memory \
                 makes again ({} MB of {} MB wanted; VEXPORT_DROP_REBUILDABLE)",
                free >> 20,
                free_line() >> 20,
                bytes >> 20,
                want >> 20
            )
        });
    }
}

/// Card sides of windows lowered to the least residency priority, by the copy's number: kept to raise them again.
static LOWERED: Mutex<Option<HashMap<u64, ()>>> = Mutex::new(None);

/// Whether the card is short: in use at [`CARD_SHORT_PERCENT`] of its budget or more.
fn card_short(memory: Option<[u64; 4]>) -> bool {
    matches!(memory, Some([budget, used, ..]) if budget > 0 && u128::from(used) * 100 >= u128::from(budget) * u128::from(CARD_SHORT_PERCENT))
}

fn card(memory: Option<[u64; 4]>) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESIDENCY_PRIORITY, D3D12_RESIDENCY_PRIORITY_MINIMUM, D3D12_RESIDENCY_PRIORITY_NORMAL, ID3D12Device1,
        ID3D12Pageable,
    };
    use windows::core::Interface;
    let short = card_short(memory);
    let mut lowered = LOWERED.lock().unwrap_or_else(|e| e.into_inner());
    let lowered = lowered.get_or_insert_with(HashMap::new);
    if !short && lowered.is_empty() {
        return;
    }
    let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else { return };
    let set = |buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, priority: D3D12_RESIDENCY_PRIORITY| -> bool {
        let Ok(pageable) = buffer.cast::<ID3D12Pageable>() else { return false };
        let objects = [Some(pageable)];
        // SAFETY: one live object of the device's and one priority.
        unsafe { device.SetResidencyPriority(1, objects.as_ptr(), &priority) }.is_ok()
    };
    let windows = crate::shadow::rebuild::card_windows();
    let alive: std::collections::HashSet<u64> = windows.iter().map(|w| w.1).collect();
    lowered.retain(|id, _| alive.contains(id));
    for (buffer, id, used, _) in &windows {
        let idle = crate::host::long_ago(*used, CARD_IDLE_MS, 4);
        let low = lowered.contains_key(id);
        if low && !idle {
            if set(buffer, D3D12_RESIDENCY_PRIORITY_NORMAL) {
                CARD[1].fetch_add(1, Ordering::Relaxed);
            }
            lowered.remove(id);
        } else if short && idle && !low {
            if set(buffer, D3D12_RESIDENCY_PRIORITY_MINIMUM) {
                CARD[0].fetch_add(1, Ordering::Relaxed);
                lowered.insert(*id, ());
            } else {
                CARD[2].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// What the residency line appends: what this did since the start.
#[cfg(feature = "diagnostics")]
pub(crate) fn line_part() -> String {
    let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
    format!(
        "copies that title memory makes again let go with the PC short (VEXPORT_DROP_REBUILDABLE {}, policy.rs DropRebuildable, under \
         {} MB free, at most {} MB a sweep) since the start: in {} sweeps, windows {} {} MB (made again {} {} MB), staging buffers {} {} MB \
         (made again {} {} MB); windows kept because shaders were declared to write them {} MB at the last such sweep; card sides of \
         windows put last for the card's memory {}, raised again {}, refused {}",
        if on() { "on" } else { "off" },
        free_line() >> 20,
        most_per_sweep() >> 20,
        n(&SWEEPS),
        n(&DROPPED[WINDOWS][0]),
        n(&DROPPED[WINDOWS][1]) >> 20,
        n(&REBUILT[WINDOWS][0]),
        n(&REBUILT[WINDOWS][1]) >> 20,
        n(&DROPPED[STAGING][0]),
        n(&DROPPED[STAGING][1]) >> 20,
        n(&REBUILT[STAGING][0]),
        n(&REBUILT[STAGING][1]) >> 20,
        n(&KEPT_WRITTEN) >> 20,
        n(&CARD[0]),
        n(&CARD[1]),
        n(&CARD[2]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nothing at or over the line; under it, up to the line and the margin, never more than the most.
    #[test]
    fn want_is_the_shortfall_to_the_line_and_margin() {
        let line = 2048 * MIB;
        assert_eq!(want(line, line, 1024 * MIB), 0);
        assert_eq!(want(4096 * MIB, line, 1024 * MIB), 0);
        assert_eq!(want(line - MIB, line, 1024 * MIB), MIB + MARGIN);
        assert_eq!(want(1800 * MIB, line, 1024 * MIB), (248 + 512) * MIB);
        assert_eq!(want(200 * MIB, line, 1024 * MIB), 1024 * MIB);
        assert_eq!(want(0, line, 0), 0);
    }

    /// The oldest first, the larger first at the same moment, and no more than reach what is wanted.
    #[test]
    fn the_oldest_go_first_until_enough() {
        let moment = |frame: u64, tenths: u64| (frame << 32) | tenths;
        let c = [
            (moment(100, 50), 4 * MIB), // 0: newest
            (moment(10, 5), MIB),       // 1: oldest
            (moment(50, 20), 2 * MIB),  // 2
            (moment(50, 20), 8 * MIB),  // 3: as old as 2, larger
        ];
        assert_eq!(pick(&c, 1), [1]);
        assert_eq!(pick(&c, 2 * MIB), [1, 3]);
        assert_eq!(pick(&c, 9 * MIB), [1, 3]);
        assert_eq!(pick(&c, 10 * MIB), [1, 3, 2]);
        assert_eq!(pick(&c, u64::MAX), [1, 3, 2, 0]);
        assert!(pick(&c, 0).is_empty());
        assert!(pick(&[], MIB).is_empty());
    }

    /// Unset or not a number: the default; a number of MB as given.
    #[test]
    fn settings_are_read_in_mb() {
        assert_eq!(mb_setting(None, 2048), 2048 * MIB);
        assert_eq!(mb_setting(Some("x"), 2048), 2048 * MIB);
        assert_eq!(mb_setting(Some(" 3000 "), 2048), 3000 * MIB);
        assert_eq!(mb_setting(Some("0"), 1024), 0);
    }

    /// The card is short from 90 % of its budget in use; unknown or no budget is not short.
    #[test]
    fn the_card_is_short_from_ninety_percent() {
        assert!(!card_short(None));
        assert!(!card_short(Some([0, 5, 0, 0])));
        assert!(!card_short(Some([100, 89, 0, 0])));
        assert!(card_short(Some([100, 90, 0, 0])));
        assert!(card_short(Some([10 << 30, 12 << 30, 0, 0])));
    }

    /// What went here and is made again is counted once; what never went here is not.
    #[test]
    fn made_again_is_counted_once_for_what_went_here() {
        let before = REBUILT[STAGING][1].load(Ordering::Relaxed);
        note_gone(STAGING, [(0xdead_0000, 0, 3 * MIB)].into_iter());
        staging_made(0xbeef_0000, MIB);
        assert_eq!(REBUILT[STAGING][1].load(Ordering::Relaxed), before);
        staging_made(0xdead_0000, 3 * MIB);
        assert_eq!(REBUILT[STAGING][1].load(Ordering::Relaxed), before + 3 * MIB);
        staging_made(0xdead_0000, 3 * MIB);
        assert_eq!(REBUILT[STAGING][1].load(Ordering::Relaxed), before + 3 * MIB, "counted once");
    }
}
