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
//!
//! # By frames (`crate::policy::Strategy::GuardStayFrames`, `VEXPORT_GUARD_STAY_FRAMES`; off by default)
//!
//! In gameplay (play-1201-210317, with `VEXPORT_GUARD_STAY_OPEN=1`) the streak almost never filled: 1.0 stay begun
//! a frame against 116.5 records ended by a clean asking, while 618 blocks a frame were made read-only again and
//! ~470 faults taken. The title writes most such blocks once a frame, and a block is asked about several times a
//! frame: the askings between two writes find it clean, which ended its record. So here, with the switch on, what
//! counts is the frames an asking found a block written in, not the askings in a row:
//!
//! - **written frames**: a record keeps a bit for each of the last 32 frames, set when an asking found the block
//!   written by the title (opened by a fault since it was made read-only). A clean asking sets nothing and ends
//!   nothing; a record with no such frame in the window goes.
//! - **stay**: a block found written in [`Frames::written`] of the last [`Frames::window`] frames (3 of 4 unless
//!   `VEXPORT_GUARD_STAY_FRAMES_WRITTEN`, `VEXPORT_GUARD_STAY_FRAMES_WINDOW`) stays open 2 frames, then 4, ... up to
//!   [`most`], as above, told written at every asking.
//! - **askings' bound**: every asking of an open block copies it whole, where a guarded one written once a frame is
//!   copied once. A block asked about more than [`Frames::askings`] times in the frame before (4 unless
//!   `VEXPORT_GUARD_STAY_FRAMES_ASKINGS`) does not begin a stay, and a stay ends at once (a probe) at the asking
//!   past the bound in a frame: what a stay costs is at most that many whole copies a frame, against a change of
//!   protection (~12 us in that run, with the guards' lock held) and a fault (~14 us) saved.
//! - **probe**: as above; a block found written again in the frame of its probe or the next stays open again at
//!   once, twice as long; one not, starts again from its written frames.
//!
//! Why no write is missed: as above. Only what leaves a block open changes, never what an asking tells.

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

/// Whether the stay by frames is on now (`VEXPORT_GUARD_STAY_FRAMES`; asked at each asking: `VEXPORT_AB` switches
/// it by turns). With it on, the askings in a row ([`on`]) are not looked at.
pub(crate) fn frames_on() -> bool {
    #[cfg(test)]
    if let Some(on) = FRAMES_ON_IN_TEST.get() {
        return on;
    }
    crate::policy::on(crate::policy::Strategy::GuardStayFrames)
}

/// Which rule leaves blocks open now, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Streak,
    Frames,
}

fn mode() -> Option<Mode> {
    if frames_on() {
        Some(Mode::Frames)
    } else if on() {
        Some(Mode::Streak)
    } else {
        None
    }
}

#[cfg(test)]
thread_local! {
    /// [`on`] for what this thread asks (`None`: the policy's).
    pub(crate) static ON_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// [`frames_on`] for what this thread asks (`None`: the policy's).
    pub(crate) static FRAMES_ON_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// [`frame`] for what this thread asks (`None`: the frame's).
    pub(crate) static FRAME_IN_TEST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// The settings of the stay by frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Frames {
    /// Frames found written, of the last [`Frames::window`], before a block stays open.
    pub(crate) written: u32,
    /// The frames looked back over (1 to 32).
    pub(crate) window: u32,
    /// The most askings of an open block in a frame.
    pub(crate) askings: u16,
}

impl Frames {
    fn mask(&self) -> u32 {
        if self.window >= 32 { u32::MAX } else { (1u32 << self.window) - 1 }
    }
}

/// The stay by frames' settings (`VEXPORT_GUARD_STAY_FRAMES_WRITTEN`, `_WINDOW`, `_ASKINGS`).
pub(crate) fn frames() -> Frames {
    static F: std::sync::OnceLock<Frames> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        parse_frames(
            var("VEXPORT_GUARD_STAY_FRAMES_WRITTEN").as_deref(),
            var("VEXPORT_GUARD_STAY_FRAMES_WINDOW").as_deref(),
            var("VEXPORT_GUARD_STAY_FRAMES_ASKINGS").as_deref(),
        )
    })
}

fn parse_frames(written: Option<&str>, window: Option<&str>, askings: Option<&str>) -> Frames {
    let num = |v: Option<&str>| v.and_then(|v| v.trim().parse::<u32>().ok());
    let window = num(window).map_or(4, |n| n.clamp(1, 32));
    let written = num(written).map_or(3, |n| n.clamp(1, window));
    let askings = num(askings).map_or(4, |n| n.clamp(1, 1000)) as u16;
    Frames { written: written.min(window), window, askings }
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

/// The frame of the last sweep of the records when they were full, plus one (0: none yet).
static SWEPT: AtomicU64 = AtomicU64::new(0);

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
    /// By frames: the frame of bit 0 of `written`.
    seen: u64,
    /// By frames: the frames an asking found it written by the title in, bit 0 for `seen`, bit 1 the frame before.
    written: u32,
    /// By frames: askings of it in frame `seen`.
    asks: u16,
    /// By frames: askings of it in the frame before `seen` (0 if it had none, or `seen` came later).
    asks_before: u16,
    /// By frames: the frame of its last probe while it may still stay open again at once (0: none).
    probed: u64,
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
    /// By frames: asked about too often in this frame for its stay: made read-only again, as a probe.
    Cut,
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
        self.begin(now, most)
    }

    /// A stay begins at frame `now`, twice as long as the one before in a row.
    fn begin(&mut self, now: u64, most: u64) -> Found {
        let frames = FIRST.checked_shl(u32::from(self.level)).unwrap_or(u64::MAX).min(most).max(1);
        self.until = now.saturating_add(frames);
        self.level = self.level.saturating_add(1).min(16);
        Found::Begins
    }

    fn staying(&self, now: u64) -> bool {
        self.until != 0 && now < self.until
    }

    /// By frames: on to frame `now` (the bits and askings of the frames between go).
    fn roll(&mut self, now: u64) {
        if now <= self.seen {
            return;
        }
        let gone = now - self.seen;
        self.asks_before = if gone == 1 { self.asks } else { 0 };
        self.asks = 0;
        self.written = if gone >= 32 { 0 } else { self.written << gone };
        self.seen = now;
    }

    /// By frames: an asking at frame `now` found the block written (not read-only by our hand, not resting).
    fn found_written_in_frames(&mut self, now: u64, f: &Frames, most: u64) -> Found {
        self.roll(now);
        self.asks = self.asks.saturating_add(1);
        if self.until != 0 {
            if now < self.until && self.asks <= f.askings {
                return Found::Stays;
            }
            // Its stay is over, or it is asked about too often for one: made read-only again, and what the
            // asking after says decides. (Open, it was not written by the title as far as anyone knows: no bit.)
            let cut = now < self.until;
            self.until = 0;
            self.probed = now;
            return if cut { Found::Cut } else { Found::Probe };
        }
        // Read-only since it was last asked about, and opened by the title's fault since: written in this frame.
        self.written |= 1;
        let bounded = self.asks <= f.askings && self.asks_before <= f.askings;
        if self.probed != 0 {
            let again = now <= self.probed.saturating_add(1);
            self.probed = 0;
            if again && bounded {
                return self.begin(now, most);
            }
            if !again {
                self.level = 0;
            }
        }
        if bounded && (self.written & f.mask()).count_ones() >= f.written {
            return self.begin(now, most);
        }
        Found::Guard
    }

    /// By frames: an asking at frame `now` found the block clean. Whether the record is still wanted.
    fn found_clean_in_frames(&mut self, now: u64, f: &Frames) -> bool {
        self.roll(now);
        self.asks = self.asks.saturating_add(1);
        if self.until != 0 && now >= self.until {
            // Its stay ended and it was made read-only another way (another view's asking): as a probe.
            self.until = 0;
            self.probed = now;
        }
        self.alive_in_frames(now, f)
    }

    /// By frames: whether the record still says anything: staying, just probed, or written within the window.
    fn alive_in_frames(&self, now: u64, f: &Frames) -> bool {
        let gone = now.saturating_sub(self.seen);
        let written = if gone >= 32 { 0 } else { self.written << gone };
        self.until != 0 || (self.probed != 0 && now <= self.probed.saturating_add(1)) || written & f.mask() != 0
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
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const BEGUN: usize = 0;
const LEFT_OPEN: usize = 1;
const PROBES: usize = 2;
const ENDED: usize = 3;
/// By frames: stays ended by the askings' bound.
const CUT: usize = 4;

fn records() -> std::sync::MutexGuard<'static, std::collections::HashMap<usize, Record, std::hash::BuildHasherDefault<super::PageHash>>> {
    RECORDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// An asking found `block` written (it is not read-only by our hand, and is not resting) and would make it
/// read-only: whether it is left open instead. Called by [`super::guard`] for blocks of view memory only.
pub(super) fn keeps_open(block: usize) -> bool {
    let Some(mode) = mode() else {
        return false;
    };
    let now = frame();
    let f = frames();
    let mut records = records();
    if records.len() >= MOST_RECORDS && !records.contains_key(&block) {
        // One sweep a frame at most: what may go changes only with the frame. With the records all staying, each new
        // block swept all 16,384 again under this lock, which the title's write faults take: the submitting thread
        // and the title's threads stood behind one such sweep after another, and no frame began for 4 s
        // (play-1203-221842, frame 5555).
        if SWEPT.load(Relaxed) == now + 1 {
            return false;
        }
        SWEPT.store(now + 1, Relaxed);
        records.retain(|b, r| {
            let keep = match mode {
                Mode::Streak => r.staying(now),
                Mode::Frames => r.staying(now) || r.alive_in_frames(now, &f),
            };
            if !keep {
                NOTED.clear(*b);
            }
            keep
        });
        if records.len() >= MOST_RECORDS {
            return false;
        }
    }
    let record = records.entry(block).or_default();
    let found = match mode {
        Mode::Streak => record.found_written(now, streak(), most()),
        Mode::Frames => record.found_written_in_frames(now, &f, most()),
    };
    // (Under the lock, as [`asked`] clears it: a record always has its bit.)
    NOTED.set(block);
    drop(records);
    match found {
        Found::Guard => false,
        Found::Probe => {
            COUNTS[PROBES].fetch_add(1, Relaxed);
            false
        }
        Found::Cut => {
            COUNTS[CUT].fetch_add(1, Relaxed);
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
    if !NOTED.any(block, block + 1) || mode().is_none() {
        return false;
    }
    let now = frame();
    records().get(&block).is_some_and(|r| r.staying(now))
}

/// An asking of blocks `[first, last)` found written `written` (in order) and the others not: the records of those
/// it found clean end (by frames: are counted, and end once no frame of the window found them written).
pub(super) fn asked(first: usize, last: usize, written: &[usize]) {
    if !NOTED.any(first, last) {
        return;
    }
    let clean: Vec<usize> = NOTED.set_in(first, last).filter(|b| written.binary_search(b).is_err()).collect();
    if clean.is_empty() {
        return;
    }
    let by_frames = mode() == Some(Mode::Frames);
    let (now, f) = (frame(), frames());
    let mut records = records();
    for block in clean {
        if by_frames && records.get_mut(&block).is_some_and(|r| r.found_clean_in_frames(now, &f)) {
            continue;
        }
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
    let by_frames = mode() == Some(Mode::Frames);
    tracing::info!(
        "guards left open {} per frame: stays begun {:.1}, askings that left a block \
         open {:.1} (a change of protection and the fault after it each, left out), probes {:.1}, stays cut by the \
         askings' bound {:.1}, records ended by {} {:.1}; blocks with a record {}",
        if by_frames { "by frames (VEXPORT_GUARD_STAY_FRAMES)" } else { "by askings (VEXPORT_GUARD_STAY_OPEN)" },
        per(n[BEGUN]),
        per(n[LEFT_OPEN]),
        per(n[PROBES]),
        per(n[CUT]),
        if by_frames { "frames with no write" } else { "a clean asking" },
        per(n[ENDED]),
        records().len(),
    );
}

#[cfg(test)]
mod tests {
    use super::{Found, Frames, Record, parse_frames, parse_most, parse_streak};

    const F: Frames = Frames { written: 3, window: 4, askings: 4 };

    /// By frames: a block written once a frame and found clean between stays open from its third frame written;
    /// clean askings end nothing.
    #[test]
    fn by_frames_a_block_written_once_a_frame_stays_open() {
        let mut r = Record::default();
        for now in [100, 101] {
            assert_eq!(r.found_written_in_frames(now, &F, 32), Found::Guard);
            assert!(r.found_clean_in_frames(now, &F), "a clean asking keeps the record");
            assert!(r.found_clean_in_frames(now, &F));
        }
        assert_eq!(r.found_written_in_frames(102, &F, 32), Found::Begins);
        assert_eq!(r.until, 104);
        assert_eq!(r.found_written_in_frames(102, &F, 32), Found::Stays);
        assert_eq!(r.found_written_in_frames(103, &F, 32), Found::Stays);
        assert_eq!(r.found_written_in_frames(104, &F, 32), Found::Probe);
        // Written again in the frame of its probe: open at once, twice as long.
        assert_eq!(r.found_written_in_frames(104, &F, 32), Found::Begins);
        assert_eq!(r.until, 108);
    }

    /// By frames: a gap of a frame is allowed (3 of 4), two are not; and a record no frame of the window found
    /// written goes at its next clean asking.
    #[test]
    fn by_frames_the_window_counts_and_ends_a_record() {
        let mut r = Record::default();
        assert_eq!(r.found_written_in_frames(10, &F, 32), Found::Guard);
        assert_eq!(r.found_written_in_frames(11, &F, 32), Found::Guard);
        assert_eq!(r.found_written_in_frames(13, &F, 32), Found::Begins, "10, 11 and 13 of 10-13");
        let mut r = Record::default();
        assert_eq!(r.found_written_in_frames(10, &F, 32), Found::Guard);
        assert_eq!(r.found_written_in_frames(12, &F, 32), Found::Guard);
        assert_eq!(r.found_written_in_frames(14, &F, 32), Found::Guard, "10 is out of 11-14");
        assert!(r.found_clean_in_frames(17, &F), "14 is still in 14-17");
        assert!(!r.found_clean_in_frames(18, &F), "nothing in 15-18: the record goes");
    }

    /// By frames: a block asked about more than the bound in a frame does not begin a stay, and a stay is cut at
    /// the asking past it (made read-only again, as a probe).
    #[test]
    fn by_frames_too_many_askings_cut_a_stay() {
        let mut r = Record::default();
        assert_eq!(r.found_written_in_frames(1, &F, 32), Found::Guard);
        assert_eq!(r.found_written_in_frames(2, &F, 32), Found::Guard);
        for _ in 0..5 {
            assert!(r.found_clean_in_frames(2, &F));
        }
        assert_eq!(r.found_written_in_frames(3, &F, 32), Found::Guard, "asked about 6 times the frame before");
        // Frame 4 after a quiet frame 3 (one asking): begins.
        assert_eq!(r.found_written_in_frames(4, &F, 32), Found::Begins);
        for _ in 0..3 {
            assert_eq!(r.found_written_in_frames(4, &F, 32), Found::Stays);
        }
        assert_eq!(r.found_written_in_frames(4, &F, 32), Found::Cut, "the fifth asking of frame 4");
        assert!(!r.staying(4));
        // Written again in frame 4, but past the bound: guarded; in frame 5 too (frame 4 was past it); in frame 6,
        // after a frame within it, open again.
        assert_eq!(r.found_written_in_frames(4, &F, 32), Found::Guard);
        assert_eq!(r.found_written_in_frames(5, &F, 32), Found::Guard);
        assert_eq!(r.found_written_in_frames(6, &F, 32), Found::Begins);
    }

    /// By frames: a probe that finds nothing written in its frame and the next starts from the written frames
    /// again, at the first stay's length.
    #[test]
    fn by_frames_a_quiet_probe_starts_again() {
        let mut r = Record::default();
        for now in 1..=3 {
            r.found_written_in_frames(now, &F, 32);
        }
        assert_eq!(r.until, 5);
        assert_eq!(r.found_written_in_frames(5, &F, 32), Found::Probe);
        assert!(r.found_clean_in_frames(6, &F));
        assert_eq!(r.found_written_in_frames(8, &F, 32), Found::Guard, "the stay's frames found nothing");
        assert_eq!(r.found_written_in_frames(9, &F, 32), Found::Guard);
        assert_eq!(r.found_written_in_frames(10, &F, 32), Found::Begins);
        assert_eq!(r.until, 12, "the first stay's length");
    }

    #[test]
    fn frames_settings_are_read_within_their_bounds() {
        assert_eq!(parse_frames(None, None, None), F);
        assert_eq!(parse_frames(Some("9"), Some("6"), Some("0")), Frames { written: 6, window: 6, askings: 1 });
        assert_eq!(parse_frames(Some("1"), Some("99"), Some("x")), Frames { written: 1, window: 32, askings: 4 });
        assert_eq!(F.mask(), 0b1111);
        assert_eq!(Frames { written: 1, window: 32, askings: 1 }.mask(), u32::MAX);
    }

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
