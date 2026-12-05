//! Who the submitting thread waits for, and where the relay's landing goes: diagnostics appended to
//! the frame-rate lines. And the line's account that lets a thread wait for landings without the
//! submission lock (`crate::policy::Strategy::SettleUnlocked`, [`super::settle_now`]).
//!
//! The frame is bound by the submitting thread, and two of its waits are the copy-back's: for the
//! submission lock ("waiting for the submission lock" on the preparing line) and for flights to land
//! ("waiting for flights"). The thread that lands flights ([`super::relay_worker`]) never takes the
//! lock; but every wait for landings ([`super::relay_wait`]) was made under it, and some are made by
//! threads that are not the submitting one, from [`super::settle_now`]: a title thread blocked on a
//! fence without an event, a queue standing at a memory value, a draw that finds no descriptor slots,
//! a bake's uploads. While such a thread waits for everything in the air to land (the card running
//! it, then the relay fetching, merging and telling), the submitting thread stands at the lock.
//!
//! Counted in diagnostics builds:
//! - each wait of the submitting thread at the lock, by who held it when the wait began ([`lock`]),
//!   and the holders' own waits for landings under it;
//! - each wait for landings: how much of it the relay was landing (and of that, fetching from the
//!   card) and how much it waited for the card or stood idle, how many flights were in the air when it
//!   began and how many landings it took ([`Waited`]);
//! - the relay's landing by part ([`part`]), so that its time ("copying back") adds up.

use super::*;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicU64;

/// Who holds the submission lock ([`lock`]).
pub(super) const SENT_AHEAD: usize = 0;
pub(super) const SYNC_SUBMISSION: usize = 1;
pub(super) const SETTLE_SYNC: usize = 2;
pub(super) const SETTLE_VALUE: usize = 3;
pub(super) const SETTLE_FENCE: usize = 4;
pub(super) const SETTLE_OTHER: usize = 5;
pub(super) const HELPER: usize = 6;
pub(super) const TICKET: usize = 7;
#[cfg(feature = "diagnostics")]
const KINDS: usize = 8;
#[cfg(feature = "diagnostics")]
const KIND_NAMES: [&str; KINDS + 1] = [
    "submissions sent ahead",
    "synchronous submissions",
    "settles for a present or a step of ours",
    "settles for a memory value",
    "settles for a blocking fence wait, descriptor slots or a bake",
    "settles for another reason",
    "the helper thread or a gate",
    "notes of how far the line goes (VEXPORT_SETTLE_UNLOCKED)",
    "not known",
];

/// The holder's kind for a [`super::settle_now`] for `why`.
pub(super) fn settle_kind(why: usize) -> usize {
    match why {
        WHY_SYNC => SETTLE_SYNC,
        WHY_VALUE => SETTLE_VALUE,
        WHY_FENCE => SETTLE_FENCE,
        _ => SETTLE_OTHER,
    }
}

/// Whether a [`super::settle_now`] for `why` waits for landings without the submission lock
/// ([`crate::policy::Strategy::SettleUnlocked`]): only with the relay (its thread lands flights
/// without the lock) and only for the waits that need what was sent before them, not a moment with
/// nothing in the air: a blocking fence wait (with descriptor slots and a bake's uploads, which wait
/// that way too) and a memory value. `on` is asked last.
pub(super) fn unlocked(why: usize, relay: bool, on: impl FnOnce() -> bool) -> bool {
    relay && matches!(why, WHY_FENCE | WHY_VALUE) && on()
}

impl Line {
    /// How far the line goes now: everything put in it so far, landed, being landed or not (with the
    /// relay). A wait for landings that notes this under the submission lock counts in what was sent
    /// before it, and a submission being prepared when it asked.
    pub(super) fn ticket(&self) -> u64 {
        self.taken + self.line.len() as u64
    }

    /// Whether everything up to `ticket` ([`Line::ticket`]) has landed: what the flights' shaders
    /// wrote is in title memory, their read-backs are done and the title is told.
    pub(super) fn landed_through(&self, ticket: u64) -> bool {
        self.done >= ticket
    }

    /// Nothing in the air and nothing being landed.
    pub(super) fn all_landed(&self) -> bool {
        self.line.is_empty() && !self.settling
    }

    /// The thread that lands flights takes the first `n` things of the line.
    pub(super) fn take_landable(&mut self, n: usize) -> Vec<Late> {
        self.settling = true;
        self.taken += n as u64;
        self.line.drain(..n).collect()
    }

    /// The `n` things taken last ([`Line::take_landable`]) have landed.
    pub(super) fn finish_landing(&mut self, n: u64) {
        self.settling = false;
        self.done += n;
    }
}

/// `ranges` (address, end) less what lies in `away`: in order, joined.
pub(super) fn subtract(ranges: &[(usize, usize)], away: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let (mut ranges, mut away) = (ranges.to_vec(), away.to_vec());
    let mut joined = Vec::new();
    join_ranges(&mut joined, ranges.drain(..));
    ranges = joined;
    let mut gone = Vec::new();
    join_ranges(&mut gone, away.drain(..));
    let mut out = Vec::with_capacity(ranges.len());
    let mut i = 0;
    for (mut from, to) in ranges {
        // (Both in order: what lies wholly before this range is passed for good.)
        while i < gone.len() && gone[i].1 <= from {
            i += 1;
        }
        let mut j = i;
        while from < to {
            match gone.get(j) {
                Some(&(a, b)) if a < to => {
                    if a > from {
                        out.push((from, a));
                    }
                    from = from.max(b);
                    j += 1;
                }
                _ => {
                    out.push((from, to));
                    break;
                }
            }
        }
    }
    out
}

/// [`crate::policy::Strategy::WrittenEarly`]: the title memory flights may write, once the thread
/// that lands flights knows which pieces of copies in the card's memory it fetches for those it lands:
/// what the flights still in the line may write (`in_line`), what the landing flights may write that
/// stays whole (`kept`: copies in the PC's memory, textures read back, what of copies in the card's
/// memory no plan of theirs takes), and the pieces fetched (`fetched`). In order, joined.
pub(super) fn narrowed(
    in_line: impl IntoIterator<Item = (usize, usize)>,
    kept: &[(usize, usize)],
    fetched: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    let mut written = Vec::new();
    join_ranges(
        &mut written,
        in_line
            .into_iter()
            .chain(kept.iter().copied())
            .chain(fetched.iter().copied()),
    );
    written
}

/// [`crate::policy::Strategy::WrittenEarly`]: of the declared writes of `flights`, which are being
/// landed, what stays in the line's written ranges whatever their fetch brings ([`narrow`]): their
/// textures read back, their copies in the PC's memory, and of copies in the card's memory what no
/// range of `plans` (theirs) compares or fetches whole. A plan's range that `crate::picked` only
/// looks at is not landed, so it takes nothing away.
pub(super) fn kept_landing(flights: &[&Flight], plans: &[(&CardPlan, u64)]) -> Vec<(usize, usize)> {
    // By copy: what their plans take, cut to the copy.
    let mut taken: std::collections::HashMap<usize, Vec<(usize, usize)>> =
        std::collections::HashMap::new();
    for r in plans
        .iter()
        .flat_map(|p| p.0.ranges.iter())
        .filter(|r| !r.picked)
    {
        let (start, len) = r.shadow.span();
        let (start, end) = (start as usize, (start + len) as usize);
        taken
            .entry(std::sync::Arc::as_ptr(&r.shadow) as usize)
            .or_default()
            .push((r.declared.0.max(start), r.declared.1.min(end)));
    }
    let mut kept = Vec::new();
    for flight in flights {
        kept.extend(flight.texture_back_ranges.iter().copied());
        for (shadow, ranges) in &flight.back {
            match taken.get(&(std::sync::Arc::as_ptr(shadow) as usize)) {
                Some(taken) if shadow.carded() => kept.extend(subtract(ranges, taken)),
                _ => kept.extend(ranges.iter().copied()),
            }
        }
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, kept);
    joined
}

/// Bytes in `ranges` (in order, joined).
fn bytes(ranges: &[(usize, usize)]) -> u64 {
    ranges.iter().map(|r| (r.1 - r.0) as u64).sum()
}

/// Since the last frame-rate line ([`crate::policy::Strategy::WrittenEarly`]): landings that
/// narrowed the line's written ranges, and the bytes they let go of.
static NARROWED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`crate::policy::Strategy::WrittenEarly`], on the thread that lands flights, before it fetches:
/// the line's written ranges become [`narrowed`] of the flights in the line now, `kept` and
/// `fetched`, and whoever waits for landings looks again.
pub(super) fn narrow(kept: &[(usize, usize)], fetched: &[(usize, usize)]) {
    {
        let mut line = line();
        let in_line: Vec<(usize, usize)> = line
            .line
            .iter()
            .filter_map(|item| match item {
                Late::Run(flight) => Some(flight),
                _ => None,
            })
            .flat_map(|flight| {
                flight
                    .back
                    .iter()
                    .flat_map(|(_, r)| r.iter().copied())
                    .chain(flight.texture_back_ranges.iter().copied())
            })
            .collect();
        // Never wider than before (a piece fetched whole reaches past what was declared): only what
        // the landing flights declared and will not land goes.
        let gone = subtract(&line.written, &narrowed(in_line, kept, fetched));
        if gone.is_empty() {
            return;
        }
        line.written = subtract(&line.written, &gone);
        NARROWED[0].fetch_add(1, Ordering::Relaxed);
        NARROWED[1].fetch_add(bytes(&gone), Ordering::Relaxed);
    }
    LINE_LANDED.notify_all();
}

/// Appended to the line of the settles' waits ([`crate::policy::Strategy::WrittenEarly`]).
#[cfg(feature = "diagnostics")]
fn narrow_text(frames: f64) -> String {
    let [n, b] = [0, 1].map(|i| NARROWED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    format!(
        "; landings that narrowed what flights may write before they fetched (VEXPORT_WRITTEN_EARLY={}): {n:.2} a frame, {:.1} MB let go",
        u8::from(crate::policy::on(crate::policy::Strategy::WrittenEarly)),
        b / (1 << 20) as f64,
    )
}

/// The submission lock, for a holder of `kind`. In diagnostics builds: a wait of the submitting
/// thread is counted by who held the lock when it began.
pub(super) fn lock(submitted: &Mutex<u64>, kind: usize) -> std::sync::MutexGuard<'_, u64> {
    #[cfg(feature = "diagnostics")]
    {
        let guard = match submitted.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let behind = HOLDER.load(Ordering::Relaxed).min(KINDS);
                let waiting = std::time::Instant::now();
                let guard = submitted.lock().unwrap_or_else(|e| e.into_inner());
                if kind == SENT_AHEAD {
                    BEHIND[behind][0].fetch_add(1, Ordering::Relaxed);
                    BEHIND[behind][1]
                        .fetch_add(waiting.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                guard
            }
        };
        HOLDER.store(kind, Ordering::Relaxed);
        guard
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = kind;
        submitted.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Who took the submission lock last ([`lock`]; [`KINDS`]: not known yet).
#[cfg(feature = "diagnostics")]
static HOLDER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(KINDS);

/// Since the last frame-rate line, by who held the lock when the wait began: the submitting
/// thread's waits for the lock, and their nanoseconds.
#[cfg(feature = "diagnostics")]
static BEHIND: [[AtomicU64; 2]; KINDS + 1] =
    [const { [const { AtomicU64::new(0) }; 2] }; KINDS + 1];

/// Since the last frame-rate line, by the holder's kind: microseconds it waited for landings while
/// it held the lock.
#[cfg(feature = "diagnostics")]
static LANDINGS_UNDER_LOCK: [AtomicU64; KINDS + 1] = [const { AtomicU64::new(0) }; KINDS + 1];

/// The thread that lands flights: nanoseconds landing and fetching so far, since when it does each
/// now, and its landings so far.
#[cfg(feature = "diagnostics")]
struct Clock {
    landing: u64,
    landing_since: Option<std::time::Instant>,
    fetching: u64,
    fetching_since: Option<std::time::Instant>,
    landings: u64,
}

#[cfg(feature = "diagnostics")]
static CLOCK: Mutex<Clock> = Mutex::new(Clock {
    landing: 0,
    landing_since: None,
    fetching: 0,
    fetching_since: None,
    landings: 0,
});

#[cfg(feature = "diagnostics")]
fn clock() -> std::sync::MutexGuard<'static, Clock> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The thread that lands flights begins (`on`) or ends a landing.
pub(super) fn landing(on: bool) {
    #[cfg(feature = "diagnostics")]
    {
        let now = std::time::Instant::now();
        let mut clock = clock();
        match (on, clock.landing_since.take()) {
            (true, _) => clock.landing_since = Some(now),
            (false, Some(since)) => {
                clock.landing += (now - since).as_nanos() as u64;
                clock.landings += 1;
            }
            (false, None) => {}
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = on;
}

/// The thread that lands flights begins (`on`) or ends waiting for a fetch from the card.
pub(super) fn fetching(on: bool) {
    #[cfg(feature = "diagnostics")]
    {
        let now = std::time::Instant::now();
        let mut clock = clock();
        match (on, clock.fetching_since.take()) {
            (true, _) => clock.fetching_since = Some(now),
            (false, Some(since)) => clock.fetching += (now - since).as_nanos() as u64,
            (false, None) => {}
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = on;
}

/// The relay's clock as of now: nanoseconds landing, of them fetching; landings ended.
#[cfg(feature = "diagnostics")]
fn clock_now() -> (u64, u64, u64) {
    let now = std::time::Instant::now();
    let clock = clock();
    let open = |since: Option<std::time::Instant>| {
        since.map_or(0, |s| now.saturating_duration_since(s).as_nanos() as u64)
    };
    (
        clock.landing + open(clock.landing_since),
        clock.fetching + open(clock.fetching_since),
        clock.landings,
    )
}

/// Since the last frame-rate line, by who waited for landings (the submitting thread, another thread
/// under the lock, a thread without it): waits, microseconds, of them the relay landing and fetching,
/// flights in the air when they began, landings until they ended.
#[cfg(feature = "diagnostics")]
static WAITS: [[AtomicU64; 6]; 3] = [const { [const { AtomicU64::new(0) }; 6] }; 3];

/// One wait for landings ([`super::relay_wait`]), begun.
pub(super) struct Waited {
    #[cfg(feature = "diagnostics")]
    at: (u64, u64, u64),
    #[cfg(feature = "diagnostics")]
    flights: u64,
    #[cfg(feature = "diagnostics")]
    who: usize,
    #[cfg(feature = "diagnostics")]
    holder: Option<usize>,
}

impl Waited {
    /// A wait begins, with the line as it is; `locked`: the waiter holds the submission lock.
    pub(super) fn begin(line: &Line, locked: bool) -> Waited {
        #[cfg(feature = "diagnostics")]
        {
            let holder = locked.then(|| HOLDER.load(Ordering::Relaxed).min(KINDS));
            let who = match holder {
                Some(SENT_AHEAD) => 0,
                Some(_) => 1,
                None => 2,
            };
            let flights = line
                .line
                .iter()
                .filter(|l| matches!(l, Late::Run(_)))
                .count()
                + usize::from(line.settling);
            Waited {
                at: clock_now(),
                flights: flights as u64,
                who,
                holder,
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            let _ = (line, locked);
            Waited {}
        }
    }

    /// The wait ended after `us` microseconds.
    pub(super) fn end(self, us: u64) {
        #[cfg(feature = "diagnostics")]
        {
            let (landing, fetching, landings) = clock_now();
            let w = &WAITS[self.who];
            let parts = [
                1,
                us,
                landing.saturating_sub(self.at.0) / 1000,
                fetching.saturating_sub(self.at.1) / 1000,
                self.flights,
                landings.saturating_sub(self.at.2),
            ];
            for (w, n) in w.iter().zip(parts) {
                w.fetch_add(n, Ordering::Relaxed);
            }
            if let Some(holder) = self.holder {
                LANDINGS_UNDER_LOCK[holder].fetch_add(us, Ordering::Relaxed);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = us;
    }
}

/// Parts of a landing ([`part`]), in order.
pub(super) const TABLES: usize = 0;
pub(super) const EARLY: usize = 1;
pub(super) const LOOK: usize = 2;
pub(super) const PIECES: usize = 3;
pub(super) const CHECK: usize = 4;
pub(super) const SEND: usize = 5;
pub(super) const BESIDE: usize = 6;
pub(super) const FETCH: usize = 7;
pub(super) const MERGE: usize = 8;
pub(super) const AFTER: usize = 9;
pub(super) const OTHERS: usize = 10;
pub(super) const DONE: usize = 11;
pub(super) const TELL: usize = 12;
pub(super) const REST: usize = 13;
pub(super) const ACCOUNT: usize = 14;
#[cfg(feature = "diagnostics")]
const PARTS: usize = 15;
#[cfg(feature = "diagnostics")]
const PART_NAMES: [&str; PARTS] = [
    "tables' slots given back",
    "the title told first (VEXPORT_TELL_EARLY)",
    "what to look through gathered",
    "which pieces to fetch",
    "the fetch check and counts",
    "the fetch's room, recorded and sent",
    "looking through copies beside the fetch",
    "waiting for the fetch after that",
    "merging what was fetched",
    "after the merge",
    "merging the others",
    "ranges done with",
    "read-backs and the title told",
    "messages",
    "the line's account",
];

/// Since the last frame-rate line: nanoseconds of the landings by part.
#[cfg(feature = "diagnostics")]
static PART_NS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];

/// The time since `from` was part `which` of a landing; now. (Without diagnostics: nothing counted,
/// `from` back.)
#[inline]
pub(super) fn part(which: usize, from: std::time::Instant) -> std::time::Instant {
    #[cfg(feature = "diagnostics")]
    {
        let now = std::time::Instant::now();
        PART_NS[which].fetch_add(
            now.saturating_duration_since(from).as_nanos() as u64,
            Ordering::Relaxed,
        );
        now
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = which;
        from
    }
}

/// Now, to begin counting parts again after a call that counted its own. (Without diagnostics: `from`.)
#[inline]
pub(super) fn again(from: std::time::Instant) -> std::time::Instant {
    #[cfg(feature = "diagnostics")]
    {
        let _ = from;
        std::time::Instant::now()
    }
    #[cfg(not(feature = "diagnostics"))]
    from
}

/// Appended to the preparing line: the submitting thread's waits for the lock by who held it, and the
/// holders' waits for landings under it.
#[cfg(feature = "diagnostics")]
pub(super) fn lock_text(frames: f64) -> String {
    let mut behind = Vec::new();
    for (name, b) in KIND_NAMES.iter().zip(&BEHIND) {
        let [n, ns] = [0, 1].map(|i| b[i].swap(0, Ordering::Relaxed) as f64 / frames);
        if n > 0.0 {
            behind.push(format!("{name} {:.2} ms in {n:.1}", ns / 1e6));
        }
    }
    let mut under = Vec::new();
    for (name, u) in KIND_NAMES.iter().zip(&LANDINGS_UNDER_LOCK) {
        let us = u.swap(0, Ordering::Relaxed) as f64 / frames;
        if us > 0.0 {
            under.push(format!("{name} {:.2}", us / 1000.0));
        }
    }
    let or_none = |v: Vec<String>| {
        if v.is_empty() {
            "none".to_owned()
        } else {
            v.join(", ")
        }
    };
    format!(
        "; the submitting thread waited for the submission lock behind (who held it when the wait began): {}; held while waiting \
         for flights to land, ms: {} (VEXPORT_SETTLE_UNLOCKED is {})",
        or_none(behind),
        or_none(under),
        if super::relay() && crate::policy::on(crate::policy::Strategy::SettleUnlocked) {
            "on"
        } else {
            "off"
        },
    )
}

/// Appended to the line of the settles' waits: with the relay, what the waits for landings waited for.
#[cfg(feature = "diagnostics")]
pub(super) fn wait_text(frames: f64) -> String {
    const WHO: [&str; 3] = [
        "the submitting thread",
        "other threads under the lock",
        "threads without it",
    ];
    let mut text = Vec::new();
    for (who, w) in WHO.iter().zip(&WAITS) {
        let v: Vec<f64> = w
            .iter()
            .map(|w| w.swap(0, Ordering::Relaxed) as f64)
            .collect();
        if v[0] == 0.0 {
            continue;
        }
        let waiting = v[1] / 1000.0 / frames;
        let landing = (v[2] / 1000.0 / frames).min(waiting);
        text.push(format!(
            "{who} {:.2} waits {waiting:.2} ms, of it the relay landing {landing:.2} ms ({:.2} of that fetching) and waiting for the card \
             or idle {:.2}; {:.1} flights in the air at a wait's start, {:.1} landings to its end",
            v[0] / frames,
            v[3] / 1000.0 / frames,
            waiting - landing,
            v[4] / v[0],
            v[5] / v[0],
        ));
    }
    if text.is_empty() {
        return narrow_text(frames);
    }
    format!(
        "; with the relay, the waits for landings per frame: {}{}",
        text.join("; "),
        narrow_text(frames)
    )
}

/// Appended to the relay's line: its landing by part, against `landing_ms` in all (which ends before
/// the line's account, the last part).
#[cfg(feature = "diagnostics")]
pub(super) fn parts_text(frames: f64, landing_ms: f64) -> String {
    let ms: Vec<f64> = PART_NS
        .iter()
        .map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames)
        .collect();
    let sum: f64 = ms.iter().sum();
    if sum == 0.0 {
        return String::new();
    }
    let parts: Vec<String> = PART_NAMES
        .iter()
        .zip(&ms)
        .filter(|(_, ms)| **ms >= 0.005)
        .map(|(name, ms)| format!("{name} {ms:.2}"))
        .collect();
    format!(
        "; its landing by part, ms: {} (the last after the landing's end); in no part {:.2}",
        parts.join(", "),
        (landing_ms - (sum - ms[ACCOUNT])).max(0.0)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line() -> Line {
        Line {
            line: Vec::new(),
            written: Vec::new(),
            lists: 0,
            target: 0,
            settling: false,
            poke: false,
            landed: Vec::new(),
            in_hand: Vec::new(),
            landing: Vec::new(),
            taken: 0,
            done: 0,
        }
    }

    /// A thing in the line that tells nothing to anyone (the tests never land it).
    fn thing() -> Late {
        Late::Signal(0, 0)
    }

    /// Only the waits that need what was sent before them go without the lock, only with the relay
    /// and the switch; the switch is not asked otherwise.
    #[test]
    fn only_fence_and_value_waits_go_without_the_lock() {
        assert!(unlocked(WHY_FENCE, true, || true));
        assert!(unlocked(WHY_VALUE, true, || true));
        assert!(!unlocked(WHY_FENCE, true, || false));
        assert!(!unlocked(WHY_FENCE, false, || panic!(
            "asked without the relay"
        )));
        for why in [
            WHY_SYNC,
            WHY_CARD_DONE,
            WHY_STALE,
            WHY_READ,
            WHY_RUN,
            WHY_MOST,
            WHY_WRITES,
        ] {
            assert!(!unlocked(why, true, || panic!("asked for {why}")), "{why}");
        }
        assert_eq!(settle_kind(WHY_FENCE), SETTLE_FENCE);
        assert_eq!(settle_kind(WHY_VALUE), SETTLE_VALUE);
        assert_eq!(settle_kind(WHY_SYNC), SETTLE_SYNC);
        assert_eq!(settle_kind(WHY_MOST), SETTLE_OTHER);
    }

    /// Ranges less others: every byte of the first not in the second, and no other, in order and
    /// joined, whatever order and overlaps either comes in.
    #[test]
    fn subtract_keeps_every_byte_not_taken_away() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 8) as usize % n
        };
        for _ in 0..2000 {
            let make = |next: &mut dyn FnMut(usize) -> usize| -> Vec<(usize, usize)> {
                (0..next(8))
                    .map(|_| {
                        let a = next(200);
                        (a, a + next(40))
                    })
                    .collect()
            };
            let (ranges, away) = (make(&mut next), make(&mut next));
            let out = subtract(&ranges, &away);
            let inside = |all: &[(usize, usize)], x: usize| all.iter().any(|&(a, b)| a <= x && x < b);
            for x in 0..260 {
                assert_eq!(
                    inside(&out, x),
                    inside(&ranges, x) && !inside(&away, x),
                    "{x}: {ranges:?} less {away:?} gave {out:?}"
                );
            }
            assert!(out.iter().all(|r| r.0 < r.1));
            assert!(out.windows(2).all(|w| w[0].1 < w[1].0), "in order, apart: {out:?}");
        }
        assert_eq!(subtract(&[(0, 100)], &[]), vec![(0, 100)]);
        assert_eq!(subtract(&[(0, 100)], &[(0, 100)]), Vec::<(usize, usize)>::new());
        assert_eq!(subtract(&[(0, 100)], &[(10, 20), (30, 40)]), vec![(0, 10), (20, 30), (40, 100)]);
        assert_eq!(subtract(&[(0, 10), (20, 30)], &[(5, 25)]), vec![(0, 5), (25, 30)]);
    }

    /// What flights may write, narrowed: the flights still in the line and what stays whole of
    /// those landing keep all they declared, the landing flights' copies in the card's memory only
    /// the pieces fetched; and the line's ranges never grow by it (`narrow` takes what goes away
    /// from what was there).
    #[test]
    fn narrowed_keeps_the_line_and_the_fetched_pieces() {
        let in_line = vec![(0x1000, 0x2000), (0x9000, 0x9100)];
        // The landing flights declared 0x10000..0x50000 in a copy in the card's memory and
        // 0x60000..0x61000 in one in the PC's memory; their plan takes the first.
        let declared = [(0x10000usize, 0x50000usize)];
        let kept = {
            let mut kept = subtract(&declared, &[(0x10000, 0x50000)]);
            kept.push((0x60000, 0x61000));
            kept
        };
        // Two pieces of 64 KiB fetched, one reaching past what was declared.
        let fetched = [(0x20000, 0x30000), (0x40000, 0x50000), (0x50000, 0x58000)];
        let n = narrowed(in_line.iter().copied(), &kept, &fetched);
        assert_eq!(
            n,
            vec![
                (0x1000, 0x2000),
                (0x9000, 0x9100),
                (0x20000, 0x30000),
                (0x40000, 0x58000),
                (0x60000, 0x61000)
            ]
        );
        // As `narrow` does it, against what the line held.
        let mut was = Vec::new();
        join_ranges(
            &mut was,
            in_line
                .iter()
                .copied()
                .chain(declared)
                .chain([(0x60000, 0x61000)]),
        );
        let gone = subtract(&was, &n);
        assert_eq!(gone, vec![(0x10000, 0x20000), (0x30000, 0x40000)]);
        let now = subtract(&was, &gone);
        assert_eq!(
            now,
            vec![
                (0x1000, 0x2000),
                (0x9000, 0x9100),
                (0x20000, 0x30000),
                (0x40000, 0x50000),
                (0x60000, 0x61000)
            ]
        );
        assert!(bytes(&now) < bytes(&was));
        // Nothing fetched: only the declared writes to the card's copies go.
        let none = subtract(&was, &subtract(&was, &narrowed(in_line.iter().copied(), &kept, &[])));
        assert_eq!(none, vec![(0x1000, 0x2000), (0x9000, 0x9100), (0x60000, 0x61000)]);
    }

    /// A ticket counts in everything put in the line before it, being landed or not, and nothing put
    /// in after it; it is reached when all of that has landed, even while newer things are in the air
    /// or being landed together with the last of it.
    #[test]
    fn a_ticket_is_reached_when_what_came_before_it_has_landed() {
        let mut l = line();
        assert!(
            l.landed_through(l.ticket()),
            "nothing in the line: reached at once"
        );
        l.line.extend([thing(), thing(), thing()]);
        let t = l.ticket();
        assert_eq!(t, 3);
        // Two taken: being landed, not landed.
        let items = l.take_landable(2);
        assert_eq!(items.len(), 2);
        assert!(l.settling && !l.all_landed());
        assert_eq!(l.ticket(), 3, "taken things still count");
        assert!(!l.landed_through(t));
        // Newer things come in meanwhile.
        l.line.extend([thing(), thing()]);
        let later = l.ticket();
        assert_eq!(later, 5);
        l.finish_landing(2);
        assert!(!l.landed_through(t), "the third is not landed");
        // The third lands with the two newer ones.
        let items = l.take_landable(3);
        assert_eq!(items.len(), 3);
        assert!(!l.landed_through(t));
        l.finish_landing(3);
        assert!(l.landed_through(t) && l.landed_through(later) && l.all_landed());
        // A ticket taken with things being landed counts them in.
        l.line.push(thing());
        let _ = l.take_landable(1);
        let t = l.ticket();
        assert!(!l.landed_through(t));
        l.finish_landing(1);
        assert!(l.landed_through(t));
    }

    /// The lock and the line of a model of the relay: the submitting thread puts things in the line
    /// under the submission lock; the thread that lands takes all that is there, stands `land` (the
    /// card and the landing), and finishes; a thread that waits for landings does so as
    /// [`super::super::settle_now`] does, under the lock until nothing is in the air, or
    /// ([`unlocked`]) only noting its ticket under it. Synthetic: no card, no title memory.
    struct Model {
        submitted: Mutex<u64>,
        line: Mutex<Line>,
        moved: std::sync::Condvar,
        landed: std::sync::Condvar,
        stop: std::sync::atomic::AtomicBool,
    }

    impl Model {
        fn new() -> Model {
            Model {
                submitted: Mutex::new(0),
                line: Mutex::new(line()),
                moved: std::sync::Condvar::new(),
                landed: std::sync::Condvar::new(),
                stop: std::sync::atomic::AtomicBool::new(false),
            }
        }

        fn lands(&self, land: std::time::Duration) {
            let mut l = self.line.lock().unwrap();
            loop {
                if self.stop.load(Ordering::Relaxed) {
                    return;
                }
                if l.line.is_empty() {
                    l = self
                        .moved
                        .wait_timeout(l, std::time::Duration::from_millis(5))
                        .unwrap()
                        .0;
                    continue;
                }
                let n = l.line.len();
                let items = l.take_landable(n);
                drop(l);
                spin(land);
                drop(items);
                l = self.line.lock().unwrap();
                l.finish_landing(n as u64);
                self.landed.notify_all();
            }
        }

        /// One submission: `prepare` under the lock, then one thing in the line. The time it stood at
        /// the lock.
        fn submit(&self, prepare: std::time::Duration) -> std::time::Duration {
            let asked = std::time::Instant::now();
            let mut submitted = self.submitted.lock().unwrap();
            let stood = asked.elapsed();
            spin(prepare);
            *submitted += 1;
            self.line.lock().unwrap().line.push(thing());
            self.moved.notify_one();
            stood
        }

        /// A wait for landings of everything sent so far; whether all of it had landed at its end.
        fn settle(&self, unlocked: bool) -> bool {
            if unlocked {
                let ticket = {
                    let _submitted = self.submitted.lock().unwrap();
                    self.line.lock().unwrap().ticket()
                };
                let mut l = self.line.lock().unwrap();
                while !l.landed_through(ticket) {
                    l = self.landed.wait(l).unwrap();
                }
                l.landed_through(ticket)
            } else {
                let _submitted = self.submitted.lock().unwrap();
                let ticket = self.line.lock().unwrap().ticket();
                let mut l = self.line.lock().unwrap();
                while !l.all_landed() {
                    l = self.landed.wait(l).unwrap();
                }
                l.landed_through(ticket)
            }
        }
    }

    fn spin(d: std::time::Duration) {
        let until = std::time::Instant::now() + d;
        while std::time::Instant::now() < until {
            std::hint::spin_loop();
        }
    }

    /// Runs the model: `submissions` submissions of `prepare` each (more until the waiter has made
    /// `settles` settles), a gap of `gap` between them, a landing of `land`, and a waiter that settles
    /// every `every`. The submitting thread's time in all and at the lock, its submissions, and the
    /// settles made (each checked to find all before it landed).
    fn run(
        unlocked: bool,
        submissions: usize,
        settles: usize,
        prepare: std::time::Duration,
        gap: std::time::Duration,
        land: std::time::Duration,
        every: std::time::Duration,
    ) -> (std::time::Duration, std::time::Duration, usize, usize) {
        let model = std::sync::Arc::new(Model::new());
        let relay = {
            let model = model.clone();
            std::thread::spawn(move || model.lands(land))
        };
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let made = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let waiter = {
            let (model, done, made) = (model.clone(), done.clone(), made.clone());
            std::thread::spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    spin(every);
                    assert!(
                        model.settle(unlocked),
                        "a settle came back before what was sent before it landed"
                    );
                    made.fetch_add(1, Ordering::Relaxed);
                }
            })
        };
        let began = std::time::Instant::now();
        let mut stood = std::time::Duration::ZERO;
        let mut sent = 0;
        while sent < submissions || made.load(Ordering::Relaxed) < settles {
            stood += model.submit(prepare);
            spin(gap);
            sent += 1;
        }
        let took = began.elapsed();
        done.store(true, Ordering::Relaxed);
        waiter.join().unwrap();
        model.stop.store(true, Ordering::Relaxed);
        model.moved.notify_all();
        relay.join().unwrap();
        (took, stood, sent, made.load(Ordering::Relaxed))
    }

    /// The model's settles come back only once what was sent before them has landed, with the lock
    /// and without it, and one without it is not held up for ever by submissions that keep coming.
    #[test]
    fn settles_see_everything_sent_before_them_landed() {
        let us = std::time::Duration::from_micros;
        for unlocked in [false, true] {
            // (Comes back only once the waiter has made its settles while submissions kept coming.)
            let (_, _, _, settles) = run(unlocked, 20, 5, us(50), us(50), us(400), us(1000));
            assert!(settles >= 5, "unlocked {unlocked}");
        }
    }

    /// Release benchmark (`cargo test --release -p vexport-gpu settle_unlocked_benchmark -- --ignored
    /// --nocapture`): the model at about the frame's scale of the relay (a landing of 2 ms behind each
    /// batch, submissions of 0.3 ms prepared 0.2 ms apart, a title thread's blocking fence wait every
    /// 4 ms), with the waits under the lock against without it. Prints the submitting thread's time and
    /// its time at the lock.
    #[test]
    #[ignore]
    fn settle_unlocked_benchmark() {
        let us = std::time::Duration::from_micros;
        for round in 0..2 {
            for unlocked in [false, true] {
                let (took, stood, sent, settles) =
                    run(unlocked, 2000, 0, us(300), us(200), us(2000), us(4000));
                println!(
                    "round {round} VEXPORT_SETTLE_UNLOCKED={}: {sent} submissions in {:.1} ms, {:.1} ms of it at the submission lock, {settles} settles",
                    u8::from(unlocked),
                    took.as_secs_f64() * 1e3,
                    stood.as_secs_f64() * 1e3,
                );
            }
        }
    }
}
