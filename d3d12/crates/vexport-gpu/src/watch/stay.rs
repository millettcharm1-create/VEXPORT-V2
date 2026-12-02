//! Guards left open by askings, not by time (`crate::policy::Strategy::GuardStayOpen`, `VEXPORT_GUARD_STAY_OPEN`;
//! off by default, not measured yet).
//!
//! View memory is tracked by guards (`crate::watch`): an asking that finds a 64 KiB block written makes it read-only
//! again (`VirtualProtect`, with every other view of its page), and the title's next write to it faults on the
//! title's own thread, which opens it. In gameplay (2026-12-01) that was ~440 faults a frame (CPU only 155, GPU
//! read-only 171, shared 112) and 14-29 MB a class made read-only again, ~14 us a fault and ~5 us a change of
//! protection. A block the title writes between *every* two askings of it goes round that cycle at each asking, and
//! the asking tells it written all the same: the protection and the fault buy nothing.
//!
//! The rests there are already (`VEXPORT_GUARD_REST`, 3 ms after a fault; `VEXPORT_GUARD_HOT`, longer for a block
//! written again soon after; `VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE`, kept open and compared) go by time. A block left
//! open is told written at every asking, so it is copied whole at every refresh over it: where a block is asked about
//! at a dozen askings a frame and written once, a rest by time copies it a dozen times for one fault saved, which is
//! how the upload-once run came out slower (copies 285-360 MB a frame).
//!
//! Here a block is left open by what the askings found, not by the clock:
//!
//! - **streak**: each asking of a block that finds it written (opened by a fault since the asking before, and not
//!   resting) counts one; an asking that finds it clean ends its record. A block found written at
//!   [`streak`] askings in a row (3 unless `VEXPORT_GUARD_STAY_OPEN_STREAK`) is one whose every asking copies it
//!   anyway.
//! - **stay**: such a block is not made read-only; it stays open for 2 frames, then 4, 8, ... up to [`most`]
//!   (`VEXPORT_GUARD_STAY_OPEN_FRAMES`, 32), told written at every asking meanwhile, as a resting block always was.
//! - **probe**: at the first asking after its stay the block is made read-only again, as any. If the next asking finds
//!   it written again, it stays open at once, twice as long; if it finds it clean, its record ends and it is guarded as
//!   before.
//!
//! What it saves: the change of protection at each asking of such a block and the title's fault after it (and the
//! faults through its page's other views that no copy asks about, which stay open with it: the CPU-only class's
//! guards are such views of pages the GPU reads; a view a copy asks about itself is made read-only by its own asking
//! and stays not clean, told written at each). What it costs: nothing more is copied while the title goes on writing the block at
//! every asking (it was copied at each); when the title stops, the block is copied at its askings until its stay
//! ends (at most [`most`] frames, after a run of stays that doubled), and a lock and a lookup per block an asking
//! finds written.
//!
//! Why no write is missed: the same as for a resting block. A block left open is never clean, so every asking of it
//! tells it written ([`super::guard`]), and its copies take it after the asking; the asking that makes it read-only
//! again tells it written too. Other views of its page cannot be clean while it is open ([`super::protect_alias`]
//! leaves it as it leaves a resting block), so they are told written at every asking too. Nothing here ever makes a
//! block clean, or keeps an asking from telling a block written: it only leaves out a change of protection.

use super::Bits;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the strategy is on now (asked at each asking: `VEXPORT_AB` switches it by turns).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = ON_IN_TEST.get() {
        return on;
    }
    crate::policy::on(crate::policy::Strategy::GuardStayOpen)
}

#[cfg(test)]
thread_local! {
    /// [`on`] for what this thread asks (`None`: the policy's).
    pub(crate) static ON_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// [`frame`] for what this thread asks (`None`: the frame's).
    pub(crate) static FRAME_IN_TEST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// The frame now ([`crate::frame::current`]).
fn frame() -> u64 {
    #[cfg(test)]
    if let Some(frame) = FRAME_IN_TEST.get() {
        return frame;
    }
    crate::frame::current()
}

/// Askings in a row that found a block written before it stays open (`VEXPORT_GUARD_STAY_OPEN_STREAK`, 3 unless
/// given, 2 to 32).
pub(crate) fn streak() -> u8 {
    static N: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *N.get_or_init(|| parse_streak(std::env::var("VEXPORT_GUARD_STAY_OPEN_STREAK").ok().as_deref()))
}

fn parse_streak(v: Option<&str>) -> u8 {
    v.and_then(|v| v.trim().parse::<u8>().ok()).map_or(3, |n| n.clamp(2, 32))
}

/// The longest stay, in frames (`VEXPORT_GUARD_STAY_OPEN_FRAMES`, 32 unless given, 1 to 600).
pub(crate) fn most() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| parse_most(std::env::var("VEXPORT_GUARD_STAY_OPEN_FRAMES").ok().as_deref()))
}

fn parse_most(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).map_or(32, |n| n.clamp(1, 600))
}

/// The first stay, in frames.
const FIRST: u64 = 2;

/// The most blocks with a record; past it, those not staying are forgotten (only what it saves is lost).
const MOST_RECORDS: usize = 1 << 14;

/// What the askings found of a block lately.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Record {
    /// Askings in a row that found it written.
    streak: u8,
    /// Stays in a row (the next is `FIRST << level` frames).
    level: u8,
    /// The frame its stay ends (0: not staying, or its stay ended and it was made read-only again).
    until: u64,
}

/// What [`Record::found_written`] decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Found {
    /// Made read-only, as without the strategy.
    Guard,
    /// Its stay ended: made read-only again to see whether the title still writes it.
    Probe,
    /// A stay begins: left open.
    Begins,
    /// Staying: left open.
    Stays,
}

impl Record {
    /// An asking found the block written (not read-only, not resting) at frame `now`.
    fn found_written(&mut self, now: u64, streak: u8, most: u64) -> Found {
        if self.until != 0 {
            if now < self.until {
                return Found::Stays;
            }
            // Left open for its stay: whether the title still writes it is what the next asking says.
            self.until = 0;
            return Found::Probe;
        }
        self.streak = self.streak.saturating_add(1);
        if self.streak < streak {
            return Found::Guard;
        }
        let frames = FIRST.checked_shl(u32::from(self.level)).unwrap_or(u64::MAX).min(most).max(1);
        self.until = now.saturating_add(frames);
        self.level = self.level.saturating_add(1).min(16);
        Found::Begins
    }

    fn staying(&self, now: u64) -> bool {
        self.until != 0 && now < self.until
    }
}

/// The records, by block.
static RECORDS: Mutex<
    std::collections::HashMap<usize, Record, std::hash::BuildHasherDefault<super::PageHash>>,
> = Mutex::new(std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()));

/// The blocks with a record: a look of a few words for a range with none.
static NOTED: Bits = Bits::new();

/// Since the last line: stays begun, askings that left a block open (changes of protection, and the faults after
/// them, left out), stays ended by a probe, records ended by a clean asking.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const BEGUN: usize = 0;
const LEFT_OPEN: usize = 1;
const PROBES: usize = 2;
const ENDED: usize = 3;

fn records() -> std::sync::MutexGuard<'static, std::collections::HashMap<usize, Record, std::hash::BuildHasherDefault<super::PageHash>>> {
    RECORDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// An asking found `block` written (it is not read-only by our hand, and is not resting) and would make it
/// read-only: whether it is left open instead. Called by [`super::guard`] for blocks of view memory only.
pub(super) fn keeps_open(block: usize) -> bool {
    if !on() {
        return false;
    }
    let now = frame();
    let mut records = records();
    if records.len() >= MOST_RECORDS && !records.contains_key(&block) {
        records.retain(|b, r| {
            let keep = r.staying(now);
            if !keep {
                NOTED.clear(*b);
            }
            keep
        });
        if records.len() >= MOST_RECORDS {
            return false;
        }
    }
    let found = records.entry(block).or_default().found_written(now, streak(), most());
    // (Under the lock, as [`asked`] clears it: a record always has its bit.)
    NOTED.set(block);
    drop(records);
    match found {
        Found::Guard => false,
        Found::Probe => {
            COUNTS[PROBES].fetch_add(1, Relaxed);
            false
        }
        Found::Begins => {
            COUNTS[BEGUN].fetch_add(1, Relaxed);
            COUNTS[LEFT_OPEN].fetch_add(1, Relaxed);
            true
        }
        Found::Stays => {
            COUNTS[LEFT_OPEN].fetch_add(1, Relaxed);
            true
        }
    }
}

/// Whether `block` stays open now ([`super::protect_alias`] leaves it, as a resting block).
pub(super) fn staying(block: usize) -> bool {
    if !NOTED.any(block, block + 1) || !on() {
        return false;
    }
    let now = frame();
    records().get(&block).is_some_and(|r| r.staying(now))
}

/// An asking of blocks `[first, last)` found written `written` (in order) and the others not: the records of those
/// it found clean end.
pub(super) fn asked(first: usize, last: usize, written: &[usize]) {
    if !NOTED.any(first, last) {
        return;
    }
    let clean: Vec<usize> = NOTED.set_in(first, last).filter(|b| written.binary_search(b).is_err()).collect();
    if clean.is_empty() {
        return;
    }
    let mut records = records();
    for block in clean {
        if records.remove(&block).is_some() {
            COUNTS[ENDED].fetch_add(1, Relaxed);
        }
        NOTED.clear(block);
    }
}

/// The title's memory at blocks `[first, last)` was mapped anew or freed: their records go.
pub(super) fn forget(first: usize, last: usize) {
    if !NOTED.any(first, last) {
        return;
    }
    let gone: Vec<usize> = NOTED.set_in(first, last).collect();
    let mut records = records();
    for block in gone {
        records.remove(&block);
        NOTED.clear(block);
    }
}

/// The line of the frame lines, per frame (nothing while the strategy has done nothing).
pub(super) fn line(frames: f64) {
    let n: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    if n.iter().all(|&v| v == 0) {
        return;
    }
    let per = |v: u64| v as f64 / frames.max(1.0);
    tracing::info!(
        "guards left open by askings (VEXPORT_GUARD_STAY_OPEN) per frame: stays begun {:.1}, askings that left a block \
         open {:.1} (a change of protection and the fault after it each, left out), probes {:.1}, records ended by a \
         clean asking {:.1}; blocks with a record {}",
        per(n[BEGUN]),
        per(n[LEFT_OPEN]),
        per(n[PROBES]),
        per(n[ENDED]),
        records().len(),
    );
}

#[cfg(test)]
mod tests {
    use super::{Found, Record, parse_most, parse_streak};

    /// A block found written at `streak` askings in a row stays open; the stay ends at its frame, the next asking
    /// that finds it written again begins a stay twice as long, up to the most.
    #[test]
    fn a_record_stays_open_after_a_streak_and_doubles() {
        let mut r = Record::default();
        assert_eq!(r.found_written(10, 3, 32), Found::Guard);
        assert_eq!(r.found_written(10, 3, 32), Found::Guard);
        assert_eq!(r.found_written(10, 3, 32), Found::Begins);
        assert_eq!(r.until, 12);
        assert!(r.staying(11) && !r.staying(12));
        assert_eq!(r.found_written(11, 3, 32), Found::Stays);
        assert_eq!(r.found_written(12, 3, 32), Found::Probe, "its stay is over: read-only again");
        assert!(!r.staying(12));
        // Written again after the probe: at once, longer.
        assert_eq!(r.found_written(12, 3, 32), Found::Begins);
        assert_eq!(r.until, 16);
        let mut now = 16;
        for want in [8, 16, 32, 32, 32] {
            assert_eq!(r.found_written(now, 3, 32), Found::Probe);
            assert_eq!(r.found_written(now, 3, 32), Found::Begins);
            assert_eq!(r.until - now, want);
            now = r.until;
        }
    }

    #[test]
    fn settings_are_read_within_their_bounds() {
        assert_eq!(parse_streak(None), 3);
        assert_eq!(parse_streak(Some(" 5 ")), 5);
        assert_eq!(parse_streak(Some("1")), 2);
        assert_eq!(parse_streak(Some("x")), 3);
        assert_eq!(parse_most(None), 32);
        assert_eq!(parse_most(Some("0")), 1);
        assert_eq!(parse_most(Some("9999")), 600);
    }
}
