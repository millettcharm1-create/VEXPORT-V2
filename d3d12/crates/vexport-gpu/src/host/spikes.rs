//! Diagnostics: the slow frames' recorder (`VEXPORT_SPIKES`; on unless `0`).
//!
//! The frame-rate lines give averages over a second or five, and a frame of 200 ms among
//! sixty of 16 shows there as a frame time a little higher. At each present this looks at
//! the time since the present before and at what the cheap counters the frame lines already
//! keep grew by in that time (the submitting thread's parts, preparing, copies, textures,
//! copying back, the card's clock, the wait from the title's present to ours, the guards'
//! waits, the process's page faults). A world frame ([`crate::list::world_on_screen`]) whose
//! interval is more than `VEXPORT_SPIKE_FACTOR` (2) times the median of the last
//! [`WINDOW`] world frames, and more than `VEXPORT_SPIKE_MS` (50 ms), gets a line of its
//! parts, largest first, and one of the frame before it; at most `VEXPORT_SPIKE_MOST` (5)
//! such lines a second, those left out counted in the next.
//!
//! A present costs some forty atomic loads, one `K32GetProcessMemoryInfo` (the page faults)
//! and, past 50 ms only, a median of 120 numbers on the stack; nothing is allocated nor
//! locked unless a line is written.
//!
//! The counters: most go back to 0 every second, swapped by the frame-rate line in
//! [`super::Meter::frame`] (and nowhere else). [`Spikes::present`] reads them at the start of
//! that call, before any swap; [`Spikes::swapped`] is called right after the swaps and makes
//! the base of those counters 0, so the next present's growth is all they gathered since
//! their swap. What other threads added between this present's read and the swap (the
//! microseconds of the frame-rate line's own work, once a second) is in no frame: the frame
//! after a swap can come out a little low, never high. Between swaps a counter that went down
//! counts as no growth: [`super::PREPARING`]'s refreshes put the wall time in place of what
//! their nested refreshes added (`fetch_sub`), and a present can fall between the two. The
//! others (the card's idle time since the start, [`super::worked`], the page faults, the
//! draws) are never reset.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// World frames the median is taken over.
pub(super) const WINDOW: usize = 120;

// What is read at each present, by index: the submitting thread's 16 parts ([`super::SPLIT`],
// nanoseconds; the 11th a count), then:
/// [`super::SUBMISSION_US`]: preparing, waiting for the GPU (microseconds).
const PREP: usize = 16;
const GPU: usize = 17;
/// [`super::PREPARING`]: copies (microseconds, bytes), textures (microseconds, bytes).
const COPY_US: usize = 18;
const COPY_BYTES: usize = 19;
const TEXTURE_US: usize = 20;
const TEXTURE_BYTES: usize = 21;
/// [`super::COPY_BACK`]: microseconds, bytes.
const BACK_US: usize = 22;
const BACK_BYTES: usize = 23;
/// The submitting thread standing for the card ([`super::CARD_CLOCK_US`]'s third, microseconds).
const STOOD: usize = 24;
/// From the title's present to ours: microseconds summed, presents ([`crate::queue::present_waited`]).
const PRESENT_WAIT_US: usize = 25;
const PRESENT_WAITS: usize = 26;
/// All threads' waits for the guards' lock (nanoseconds, [`crate::watch::guard_wait_ns`]).
const GUARDS_NS: usize = 27;
/// Those before this go back to 0 with the frame-rate line; those from it on never do.
const SWAPPED: usize = 28;
/// The card with nothing of ours queued, since the start ([`super::CARD_IDLE_TOTAL_US`]).
const CARD_IDLE_US: usize = 28;
/// The submitting thread working, since the start ([`super::worked`], microseconds).
const WORKED_US: usize = 29;
/// The process's page faults since the start.
const FAULTS: usize = 30;
/// Draws recorded since the start.
const DRAWS: usize = 31;
const COUNTERS: usize = 32;

/// The counters now, without taking them.
fn read() -> [u64; COUNTERS] {
    let get = |a: &AtomicU64| a.load(Relaxed);
    let mut c = [0; COUNTERS];
    for (c, split) in c.iter_mut().zip(&super::SPLIT) {
        *c = get(split);
    }
    c[PREP] = get(&super::SUBMISSION_US[0]);
    c[GPU] = get(&super::SUBMISSION_US[1]);
    for (i, p) in super::PREPARING.iter().enumerate() {
        c[COPY_US + i] = get(p);
    }
    c[BACK_US] = get(&super::COPY_BACK[0]);
    c[BACK_BYTES] = get(&super::COPY_BACK[1]);
    c[STOOD] = get(&super::CARD_CLOCK_US[2]);
    [c[PRESENT_WAIT_US], c[PRESENT_WAITS]] = crate::queue::present_waited();
    c[GUARDS_NS] = crate::watch::guard_wait_ns();
    c[CARD_IDLE_US] = get(&super::CARD_IDLE_TOTAL_US);
    c[WORKED_US] = super::worked();
    c[FAULTS] = crate::copystat::page_faults();
    c[DRAWS] = crate::draw::drawn();
    c
}

/// What a counter grew by from `was` to `is`: nothing when it went down (a correction, see
/// the module's note; a swap to 0 is not seen here, as the base is made 0 with it).
pub(super) fn grown(was: u64, is: u64) -> u64 {
    is.saturating_sub(was)
}

/// [`grown`], counter by counter.
fn growth<const N: usize>(was: &[u64; N], is: &[u64; N]) -> [u64; N] {
    std::array::from_fn(|i| grown(was[i], is[i]))
}

/// The base after the frame-rate line's swaps: those counters start again from 0.
fn rebase<const N: usize>(base: &mut [u64; N], swapped: usize) {
    base[..swapped.min(N)].fill(0);
}

/// The intervals of the last [`WINDOW`] world frames, in milliseconds.
#[derive(Clone, Debug)]
pub(super) struct Intervals {
    ms: [f32; WINDOW],
    len: usize,
    next: usize,
}

impl Intervals {
    pub(super) const fn new() -> Self {
        Intervals { ms: [0.0; WINDOW], len: 0, next: 0 }
    }

    pub(super) fn push(&mut self, ms: f32) {
        self.ms[self.next] = ms;
        self.next = (self.next + 1) % WINDOW;
        self.len = (self.len + 1).min(WINDOW);
    }

    /// Their median (of an even count, the mean of the middle two); `None` with none yet.
    /// A copy on the stack is sorted: some microseconds, asked only of frames past the floor.
    pub(super) fn median(&self) -> Option<f64> {
        if self.len == 0 {
            return None;
        }
        let mut sorted = self.ms;
        let sorted = &mut sorted[..self.len];
        sorted.sort_unstable_by(f32::total_cmp);
        let half = self.len / 2;
        Some(if self.len % 2 == 1 {
            f64::from(sorted[half])
        } else {
            (f64::from(sorted[half - 1]) + f64::from(sorted[half])) / 2.0
        })
    }
}

/// Whether a frame of `ms` is slow: past `factor` times the `median` and past `floor_ms`
/// (the floor alone with no median yet).
pub(super) fn slow(ms: f64, median: Option<f64>, factor: f64, floor_ms: f64) -> bool {
    ms > (factor * median.unwrap_or(0.0)).max(floor_ms)
}

/// The order of `ms`, largest first (equal ones in their own order).
pub(super) fn rank<const P: usize>(ms: &[f64; P]) -> [usize; P] {
    let mut order: [usize; P] = std::array::from_fn(|i| i);
    order.sort_by(|&a, &b| ms[b].total_cmp(&ms[a]));
    order
}

/// At most so many lines a second; those left out are counted for the next.
#[derive(Clone, Debug, Default)]
pub(super) struct Limit {
    /// When the second began (microseconds), and the lines written in it.
    since_us: Option<u64>,
    written: u32,
    left_out: u64,
}

impl Limit {
    /// Whether a line may be written at `now_us`: `Some` with the lines left out before it,
    /// `None` when it is left out (and counted).
    pub(super) fn admit(&mut self, now_us: u64, most: u32) -> Option<u64> {
        match self.since_us {
            Some(since) if now_us.saturating_sub(since) < 1_000_000 => {}
            _ => {
                self.since_us = Some(now_us);
                self.written = 0;
            }
        }
        if self.written >= most {
            self.left_out += 1;
            return None;
        }
        self.written += 1;
        Some(std::mem::take(&mut self.left_out))
    }
}

/// What goes beside a part's time.
#[derive(Clone, Copy)]
enum Beside {
    Nothing,
    /// That counter's bytes, as MB.
    Bytes(usize),
    /// That counter's count.
    Count(usize),
}

/// A part of a frame: its name, the counter of its time and how many nanoseconds that
/// counts in, and what goes beside it.
struct Part {
    name: &'static str,
    time: usize,
    unit_ns: u64,
    beside: Beside,
}

const fn ns(name: &'static str, time: usize) -> Part {
    Part { name, time, unit_ns: 1, beside: Beside::Nothing }
}

const fn us(name: &'static str, time: usize, beside: Beside) -> Part {
    Part { name, time, unit_ns: 1000, beside }
}

/// The parts in a line, as [`super::split_line`] and the fps line name them. Some are within
/// others (the steps' refreshes within the steps, copies within preparing): each is the
/// counter's own time, ranked with the rest.
const PARTS: [Part; 25] = [
    ns("asking the write watch", 0),
    ns("write watch finding what to ask", 8),
    ns("title bytes under flights' writes", 1),
    ns("lists' steps", 2),
    ns("steps' refreshes", 6),
    ns("steps' copies and fills", 7),
    Part { name: "refreshes one at a time", time: 9, unit_ns: 1, beside: Beside::Count(10) },
    ns("snapshots", 3),
    ns("copies in the card's memory", 4),
    ns("sending the lists", 5),
    ns("waiting for the submission lock", 11),
    ns("planning steps done on the card", 12),
    ns("waiting for flights", 13),
    ns("heaps' records and sweeping", 14),
    ns("waiting for the heaps' records", 15),
    us("preparing", PREP, Beside::Nothing),
    us("on the GPU", GPU, Beside::Nothing),
    us("copies", COPY_US, Beside::Bytes(COPY_BYTES)),
    us("textures", TEXTURE_US, Beside::Bytes(TEXTURE_BYTES)),
    us("copying back", BACK_US, Beside::Bytes(BACK_BYTES)),
    us("waiting for the card", STOOD, Beside::Nothing),
    us("title's present to ours", PRESENT_WAIT_US, Beside::Count(PRESENT_WAITS)),
    ns("guard waits, all threads", GUARDS_NS),
    us("card idle", CARD_IDLE_US, Beside::Nothing),
    us("submitting thread working", WORKED_US, Beside::Nothing),
];

/// The parts and the card's busy time (the interval less its idle time).
const RANKED: usize = PARTS.len() + 1;

/// A frame: the time since the present before (microseconds) and what the counters grew by.
#[derive(Clone, Copy, Debug)]
pub(super) struct Frame {
    interval_us: u64,
    grew: [u64; COUNTERS],
}

impl Frame {
    /// The parts' milliseconds, [`PARTS`] then the card's busy time.
    fn ms(&self) -> [f64; RANKED] {
        let mut ms = [0.0; RANKED];
        for (ms, part) in ms.iter_mut().zip(&PARTS) {
            *ms = (self.grew[part.time] * part.unit_ns) as f64 / 1e6;
        }
        ms[PARTS.len()] = self.interval_us.saturating_sub(self.grew[CARD_IDLE_US]) as f64 / 1e3;
        ms
    }

    /// The frame in short: `<interval> ms: ` then [`Frame::parts`].
    fn text(&self) -> String {
        format!("{:.1} ms: {}", self.interval_us as f64 / 1e3, self.parts())
    }

    /// Its parts of 0.05 ms or more, largest first (with MB or a count where there is one),
    /// then its page faults and draws.
    fn parts(&self) -> String {
        use std::fmt::Write;
        let ms = self.ms();
        let mut out = String::new();
        for i in rank(&ms) {
            if ms[i] < 0.05 {
                break;
            }
            if !out.is_empty() {
                out.push_str(", ");
            }
            let name = PARTS.get(i).map_or("card busy", |p| p.name);
            let _ = write!(out, "{name} {:.1} ms", ms[i]);
            match PARTS.get(i).map_or(Beside::Nothing, |p| p.beside) {
                Beside::Nothing => {}
                Beside::Bytes(at) => {
                    let _ = write!(out, " {:.1} MB", self.grew[at] as f64 / 1e6);
                }
                Beside::Count(at) => {
                    let _ = write!(out, " ({})", self.grew[at]);
                }
            }
        }
        if out.is_empty() {
            out.push_str("nothing counted");
        }
        let _ = write!(out, "; page faults {}, draws {}", self.grew[FAULTS], self.grew[DRAWS]);
        out
    }
}

/// The slow-frame line: `slow frame: <interval> ms (median <m> ms) at <s> s: <parts>; page
/// faults <n>, draws <n>; free physical memory <MB> MB`, then, if lines were left out since
/// the last, `; <n> slow frames before it not logged (VEXPORT_SPIKE_MOST)`.
fn slow_text(frame: &Frame, median_ms: f64, at_s: f64, free: Option<u64>, left_out: u64) -> String {
    use std::fmt::Write;
    let mut out = format!(
        "slow frame: {:.1} ms (median {median_ms:.1} ms) at {at_s:.1} s: {}",
        frame.interval_us as f64 / 1e3,
        frame.parts()
    );
    match free {
        Some(bytes) => {
            let _ = write!(out, "; free physical memory {} MB", bytes >> 20);
        }
        None => out.push_str("; free physical memory not known"),
    }
    if left_out > 0 {
        let _ = write!(out, "; {left_out} slow frames before it not logged (VEXPORT_SPIKE_MOST)");
    }
    out
}

/// The settings, from the environment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Settings {
    pub(super) factor: f64,
    pub(super) floor_ms: f64,
    pub(super) most: u32,
}

/// A positive number, else `default`.
fn number(value: Option<&str>, default: f64) -> f64 {
    value.and_then(|v| v.trim().parse::<f64>().ok()).filter(|n| n.is_finite() && *n > 0.0).unwrap_or(default)
}

impl Settings {
    pub(super) fn of(factor: Option<&str>, floor_ms: Option<&str>, most: Option<&str>) -> Settings {
        Settings {
            factor: number(factor, 2.0),
            floor_ms: number(floor_ms, 50.0),
            most: number(most, 5.0).round().clamp(1.0, f64::from(u32::MAX)) as u32,
        }
    }

    fn from_environment() -> Settings {
        let var = |name: &str| std::env::var(name).ok();
        Settings::of(
            var("VEXPORT_SPIKE_FACTOR").as_deref(),
            var("VEXPORT_SPIKE_MS").as_deref(),
            var("VEXPORT_SPIKE_MOST").as_deref(),
        )
    }
}

/// The recorder, one to a presenter (its [`super::Meter`]).
pub(super) struct Spikes {
    on: bool,
    settings: Settings,
    /// The last present, and the counters then (those swapped since made 0).
    last: Option<Instant>,
    base: [u64; COUNTERS],
    /// The frame before the one now.
    before: Option<Frame>,
    intervals: Intervals,
    limit: Limit,
}

impl Spikes {
    pub(super) fn new() -> Spikes {
        let on = std::env::var_os("VEXPORT_SPIKES").is_none_or(|v| v != "0");
        let settings = Settings::from_environment();
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            if on {
                tracing::info!(
                    "slow frames: a world frame is logged when longer than {} times the median of the last {WINDOW} and than {} ms \
                     (VEXPORT_SPIKE_FACTOR, VEXPORT_SPIKE_MS), at most {} lines a second (VEXPORT_SPIKE_MOST); VEXPORT_SPIKES=0 turns it off",
                    settings.factor,
                    settings.floor_ms,
                    settings.most
                );
            }
        });
        Spikes { on, settings, last: None, base: [0; COUNTERS], before: None, intervals: Intervals::new(), limit: Limit::default() }
    }

    /// A present: before the frame-rate line's swaps.
    pub(super) fn present(&mut self) {
        if !self.on {
            return;
        }
        let now = Instant::now();
        let counters = read();
        let grew = growth(&self.base, &counters);
        self.base = counters;
        let Some(last) = self.last.replace(now) else {
            return;
        };
        let frame = Frame { interval_us: now.duration_since(last).as_micros() as u64, grew };
        if crate::list::world_on_screen() {
            let ms = frame.interval_us as f64 / 1e3;
            let Settings { factor, floor_ms, most } = self.settings;
            // (Under the floor it cannot be slow: no median is taken.)
            if ms > floor_ms {
                let median = self.intervals.median();
                if slow(ms, median, factor, floor_ms) {
                    let now_us = super::now_us();
                    if let Some(left_out) = self.limit.admit(now_us, most) {
                        let free = crate::residency::free_physical();
                        tracing::info!("{}", slow_text(&frame, median.unwrap_or(0.0), now_us as f64 / 1e6, free, left_out));
                        if let Some(before) = &self.before {
                            tracing::info!("slow frame, the frame before it: {}", before.text());
                        }
                    }
                }
            }
            self.intervals.push(ms as f32);
        }
        self.before = Some(frame);
    }

    /// The frame-rate line swapped its counters to 0.
    pub(super) fn swapped(&mut self) {
        rebase(&mut self.base, SWAPPED);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_is_the_difference_and_nothing_when_a_counter_went_down() {
        assert_eq!(grown(100, 250), 150);
        assert_eq!(grown(250, 250), 0);
        // A refresh put its wall time in place of its nested refreshes' sum.
        assert_eq!(grown(250, 240), 0);
        assert_eq!(growth(&[1, 5, 9], &[4, 5, 3]), [3, 0, 0]);
    }

    #[test]
    fn after_the_swap_a_counter_grows_from_zero() {
        // Present 1 reads 900 µs; the frame-rate line swaps the counter to 0; 40 µs come in;
        // present 2 sees 40, all of it this frame's. A never-reset counter keeps its base.
        let mut base = [900, 5_000];
        rebase(&mut base, 1);
        assert_eq!(base, [0, 5_000]);
        assert_eq!(growth(&base, &[40, 5_016]), [40, 16]);
        // Without the rebase the swapped counter would have shown no growth at all.
        assert_eq!(growth(&[900, 5_000], &[40, 5_016]), [0, 16]);
    }

    #[test]
    fn every_counter_before_the_mark_is_rebased_and_none_after() {
        let mut base = [7u64; COUNTERS];
        rebase(&mut base, SWAPPED);
        assert!(base[..SWAPPED].iter().all(|&n| n == 0));
        assert!(base[SWAPPED..].iter().all(|&n| n == 7));
        assert_eq!([CARD_IDLE_US, WORKED_US, FAULTS, DRAWS], [28, 29, 30, 31]);
        assert!(GUARDS_NS < SWAPPED && PRESENT_WAITS < SWAPPED);
    }

    #[test]
    fn the_median_of_the_window() {
        let mut w = Intervals::new();
        assert_eq!(w.median(), None);
        w.push(16.0);
        assert_eq!(w.median(), Some(16.0));
        w.push(18.0);
        assert_eq!(w.median(), Some(17.0));
        w.push(500.0);
        assert_eq!(w.median(), Some(18.0));
        // The window keeps the last 120: 120 frames of 33 ms push the others out.
        for _ in 0..WINDOW {
            w.push(33.0);
        }
        assert_eq!(w.median(), Some(33.0));
        // A few spikes do not move it.
        for _ in 0..10 {
            w.push(400.0);
        }
        assert_eq!(w.median(), Some(33.0));
    }

    #[test]
    fn slow_is_past_both_the_factor_and_the_floor() {
        // 60 fps: the floor of 50 ms decides.
        assert!(!slow(49.0, Some(16.7), 2.0, 50.0));
        assert!(slow(51.0, Some(16.7), 2.0, 50.0));
        // 30 fps steady with a 40 ms median: twice it, 80 ms, decides.
        assert!(!slow(70.0, Some(40.0), 2.0, 50.0));
        assert!(slow(81.0, Some(40.0), 2.0, 50.0));
        // No median yet: the floor alone.
        assert!(slow(60.0, None, 2.0, 50.0));
        assert!(!slow(50.0, None, 2.0, 50.0));
    }

    #[test]
    fn ranking_is_largest_first_and_steady_for_equals() {
        assert_eq!(rank(&[1.0, 9.0, 3.0, 9.0, 0.0]), [1, 3, 2, 0, 4]);
    }

    #[test]
    fn at_most_so_many_lines_a_second_and_the_rest_counted() {
        let mut limit = Limit::default();
        let at = |s: f64| (s * 1e6) as u64;
        for i in 0..5 {
            assert_eq!(limit.admit(at(10.0 + f64::from(i) * 0.01), 5), Some(0));
        }
        assert_eq!(limit.admit(at(10.2), 5), None);
        assert_eq!(limit.admit(at(10.9), 5), None);
        // A second later: written, with the two left out.
        assert_eq!(limit.admit(at(11.1), 5), Some(2));
        assert_eq!(limit.admit(at(11.2), 5), Some(0));
    }

    #[test]
    fn settings_default_and_refuse_nonsense() {
        assert_eq!(Settings::of(None, None, None), Settings { factor: 2.0, floor_ms: 50.0, most: 5 });
        assert_eq!(Settings::of(Some("3"), Some(" 33.3 "), Some("10")), Settings { factor: 3.0, floor_ms: 33.3, most: 10 });
        assert_eq!(Settings::of(Some("-1"), Some("x"), Some("0")), Settings { factor: 2.0, floor_ms: 50.0, most: 5 });
    }

    fn synthetic() -> Frame {
        let mut grew = [0u64; COUNTERS];
        grew[0] = 3_200_000; // asking the write watch, ns
        grew[2] = 41_500_000; // the lists' steps
        grew[6] = 30_000_000; // of them refreshes
        grew[PREP] = 52_000;
        grew[GPU] = 61_000;
        grew[COPY_US] = 18_400;
        grew[COPY_BYTES] = 96_500_000;
        grew[TEXTURE_US] = 9_100;
        grew[TEXTURE_BYTES] = 12_000_000;
        grew[BACK_US] = 1_200;
        grew[BACK_BYTES] = 3_000_000;
        grew[PRESENT_WAIT_US] = 4_000;
        grew[PRESENT_WAITS] = 1;
        grew[GUARDS_NS] = 7_700_000;
        grew[CARD_IDLE_US] = 54_000;
        grew[WORKED_US] = 70_000;
        grew[FAULTS] = 15_234;
        grew[DRAWS] = 6_012;
        Frame { interval_us: 131_400, grew }
    }

    #[test]
    fn a_slow_frame_line_ranks_its_parts() {
        let line = slow_text(&synthetic(), 16.7, 812.34, Some(3 << 30), 0);
        assert_eq!(
            line,
            "slow frame: 131.4 ms (median 16.7 ms) at 812.3 s: card busy 77.4 ms, submitting thread working 70.0 ms, \
             on the GPU 61.0 ms, card idle 54.0 ms, preparing 52.0 ms, lists' steps 41.5 ms, steps' refreshes 30.0 ms, \
             copies 18.4 ms 96.5 MB, textures 9.1 ms 12.0 MB, guard waits, all threads 7.7 ms, title's present to ours 4.0 ms (1), \
             asking the write watch 3.2 ms, copying back 1.2 ms 3.0 MB; page faults 15234, draws 6012; free physical memory 3072 MB"
        );
        let more = slow_text(&synthetic(), 16.7, 812.34, None, 3);
        assert!(more.ends_with("; free physical memory not known; 3 slow frames before it not logged (VEXPORT_SPIKE_MOST)"));
    }

    #[test]
    fn a_quiet_frame_in_short() {
        let mut grew = [0u64; COUNTERS];
        grew[CARD_IDLE_US] = 16_900;
        assert_eq!(Frame { interval_us: 16_900, grew }.text(), "16.9 ms: card idle 16.9 ms; page faults 0, draws 0");
        assert_eq!(Frame { interval_us: 0, grew: [0; COUNTERS] }.text(), "0.0 ms: nothing counted; page faults 0, draws 0");
    }
}
