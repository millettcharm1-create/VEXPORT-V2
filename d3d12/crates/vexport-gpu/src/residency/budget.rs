//! A PC game's budget for the PC's memory while it is under pressure (`VEXPORT_PC_BUDGET`, policy.rs `PcBudget`, off
//! by default, not measured yet), and the memory line's rates: how fast each kind of our memory grows, and how fast
//! it is let go with the PC under pressure and without.
//!
//! What grows when the title drives into a new area (session play-1130-232126, a 32 GB PC: committed memory +3.5 GB
//! in ~20 s, the PC's free memory 2.3 -> 0.4 GB, frames up to 940 ms waiting on paging):
//! - host copies of title memory (`crate::shadow`), most of them windows outside buffers, ~+1.1 GB: every new piece
//!   of title memory a list reads gets one. A window goes only when nothing names it (no list not yet reset, no
//!   descriptor slot that views it) and it was idle for `ram_idle_ms` and 4 frames: 2-5 s at the PC's free memory
//!   of a burst (`host::ram_idle_for`). Those slots still show keep the old area's windows past that.
//! - their CPU sides, in blocks of shared buffers (`pool::small`, 8 MiB blocks), ~+0.5 GB: a block goes back only
//!   once every piece in it has (and a piece waits for the bury lag, `host::bury_lag`).
//! - staging of textures (`crate::texture`), ~+0.4 GB: one per texture uploaded, kept while the texture is used, in
//!   64 MiB blocks (`pool::staging`); a piece given back rests 2.5 s before it is used again, so a burst makes new
//!   blocks while pieces rest.
//!
//! What the budget does, only while `crate::residency::pressured` says the PC is short and only with the switch:
//! - [`idle_ms`]: windows and staging that nothing holds go after [`PRESSURE_IDLE_MS`] idle (with the same 4 frames)
//!   instead of 2-5 s. What a list or a slot holds stays, and what goes still waits for the bury lag.
//! - [`admit_staging_growth`]: new staging memory for textures fetched ahead (speculative: the slot stays due and is
//!   asked for again, `residency::note_staging_deferred`) is capped at `VEXPORT_PC_BUDGET_STAGING_MB_S` a second.
//!   Pieces of blocks already made are still taken (the pool looks there first), so reuse comes before growth. A
//!   staging buffer a list needs now is never refused, and neither are host copies of title memory or their shared
//!   buffers: each of those is data a list reads, and one refused from a block would be made on its own instead.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

const MIB: u64 = 1 << 20;

/// How long a window or a staging buffer that nothing holds must have been idle to go, under pressure with the
/// budget: the sweep's own period (`host::sweep`, once a second).
pub(crate) const PRESSURE_IDLE_MS: u64 = 1000;
/// New staging bytes a second for textures fetched ahead, under pressure with the budget, unless
/// `VEXPORT_PC_BUDGET_STAGING_MB_S` says otherwise: one 64 MiB block.
const STAGING_GROWTH_MB_S: u64 = 64;

/// Whether the budget is on now (`VEXPORT_PC_BUDGET`; `VEXPORT_AB` may switch it by turns).
pub(crate) fn on() -> bool {
    crate::policy::on(crate::policy::Strategy::PcBudget)
}

/// The idle time after which what nothing holds goes: `usual` (`host::ram_idle_ms`), or less under pressure with
/// the budget.
pub(crate) fn idle_ms(usual: u64) -> u64 {
    idle_for(usual, crate::residency::pressured(), on())
}

fn idle_for(usual: u64, pressured: bool, on: bool) -> u64 {
    if on && pressured { usual.min(PRESSURE_IDLE_MS) } else { usual }
}

/// [`let_go_sooner`]'s kinds.
pub(crate) const SOONER_WINDOWS: usize = 0;
pub(crate) const SOONER_STAGING: usize = 1;
/// Of each kind: how many went sooner than they would have without the budget, and their bytes, since the start.
static SOONER: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];

/// One of `kind` went for the budget's shorter idle time, one the usual time would have kept.
pub(crate) fn let_go_sooner(kind: usize, bytes: u64) {
    SOONER[kind][0].fetch_add(1, Ordering::Relaxed);
    SOONER[kind][1].fetch_add(bytes, Ordering::Relaxed);
}

/// The bytes of growth admitted in one second.
#[derive(Default)]
struct Allowance {
    second: u64,
    used: u64,
}

/// Whether `bytes` more fit in this second's `cap` (bytes). The first request of a second may cross the cap alone
/// (a 64 MiB block over a smaller cap), as one texture crosses `residency::prefetch_limit`; a cap of 0 admits none.
fn admit_in(allowance: &mut Allowance, now_ms: u64, bytes: u64, cap: u64) -> bool {
    if cap == 0 {
        return false;
    }
    let second = now_ms / 1000;
    if second != allowance.second {
        *allowance = Allowance { second, used: 0 };
    }
    if allowance.used > 0 && allowance.used.saturating_add(bytes) > cap {
        return false;
    }
    allowance.used = allowance.used.saturating_add(bytes);
    true
}

/// `VEXPORT_PC_BUDGET_STAGING_MB_S`, in bytes: whole MB a second, unset or not a number [`STAGING_GROWTH_MB_S`].
fn staging_cap_of(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(STAGING_GROWTH_MB_S).saturating_mul(MIB)
}

fn staging_cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| staging_cap_of(std::env::var("VEXPORT_PC_BUDGET_STAGING_MB_S").ok().as_deref()))
}

static STAGING_ALLOWANCE: Mutex<Allowance> = Mutex::new(Allowance { second: 0, used: 0 });
/// Since the start, of new staging memory for textures fetched ahead under pressure with the budget: asked for,
/// refused, bytes admitted, bytes refused.
static GROWTH: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether new staging memory of `bytes` may be made for a texture fetched ahead (the caller asks only for those:
/// one refused is asked for again later). Always without the budget or without pressure.
pub(crate) fn admit_staging_growth(bytes: u64) -> bool {
    if !on() || !crate::residency::pressured() {
        return true;
    }
    let admitted = {
        let mut allowance = STAGING_ALLOWANCE.lock().unwrap_or_else(|e| e.into_inner());
        admit_in(&mut allowance, crate::host::coarse_ms(), bytes, staging_cap())
    };
    GROWTH[0].fetch_add(1, Ordering::Relaxed);
    if admitted {
        GROWTH[2].fetch_add(bytes, Ordering::Relaxed);
    } else {
        GROWTH[1].fetch_add(1, Ordering::Relaxed);
        GROWTH[3].fetch_add(bytes, Ordering::Relaxed);
    }
    admitted
}

/// The kinds whose rates the memory line gives ([`Rates`]).
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) const KINDS: usize = 7;
#[cfg(any(test, feature = "diagnostics"))]
const NAMES: [&str; KINDS] = [
    "host copies of title memory",
    "staging of textures",
    "blocks of staging",
    "blocks of shared buffers",
    "blocks of upload buffers",
    "private bytes",
    "the card's share of the PC's memory",
];
/// Whether a kind has a count of bytes let go of its own; the others say only what they shrank by.
#[cfg(any(test, feature = "diagnostics"))]
const COUNTS_LET_GO: [bool; KINDS] = [true, true, true, true, true, false, false];

/// One look at our memory: when (ms), the bytes of each kind alive, the bytes of each kind let go since the start,
/// and whether the PC was under pressure at that sweep (what was let go since the look before was let go by it).
#[cfg(any(test, feature = "diagnostics"))]
#[derive(Clone, Copy, Default)]
pub(crate) struct Sample {
    pub(crate) at_ms: u64,
    pub(crate) alive: [u64; KINDS],
    pub(crate) let_go: [u64; KINDS],
    pub(crate) pressured: bool,
}

/// What the looks since the last line add up to. `[0]` not under pressure, `[1]` under pressure.
#[cfg(any(test, feature = "diagnostics"))]
#[derive(Default)]
pub(crate) struct Rates {
    last: Option<Sample>,
    ms: [u64; 2],
    grew: [u64; KINDS],
    /// The most a kind grew in one look's time, in bytes a second.
    peak: [u64; KINDS],
    let_go: [[u64; KINDS]; 2],
    shrank: [[u64; KINDS]; 2],
}

/// [`Rates::take`]: MB a second, by kind.
#[cfg(any(test, feature = "diagnostics"))]
#[derive(Debug, PartialEq)]
pub(crate) struct Report {
    /// Seconds looked at, not under pressure and under it.
    pub(crate) seconds: [f64; 2],
    pub(crate) grew: [f64; KINDS],
    pub(crate) peak: [f64; KINDS],
    pub(crate) let_go: [[f64; KINDS]; 2],
    pub(crate) shrank: [[f64; KINDS]; 2],
}

#[cfg(any(test, feature = "diagnostics"))]
impl Rates {
    pub(crate) fn observe(&mut self, now: Sample) {
        let Some(last) = self.last.replace(now) else { return };
        let dt = now.at_ms.saturating_sub(last.at_ms);
        let p = usize::from(now.pressured);
        self.ms[p] += dt;
        for k in 0..KINDS {
            let (was, is) = (last.alive[k], now.alive[k]);
            if is > was {
                self.grew[k] += is - was;
                self.peak[k] = self.peak[k].max((is - was).saturating_mul(1000) / dt.max(1));
            } else {
                self.shrank[p][k] += was - is;
            }
            self.let_go[p][k] += now.let_go[k].saturating_sub(last.let_go[k]);
        }
    }

    /// The rates since the last take, and a new beginning (the last look stays, for the next interval).
    pub(crate) fn take(&mut self) -> Report {
        let last = self.last;
        let taken = std::mem::replace(self, Rates { last, ..Rates::default() });
        let seconds = taken.ms.map(|ms| ms as f64 / 1000.0);
        let all = seconds[0] + seconds[1];
        let per = |bytes: u64, s: f64| if s > 0.0 { bytes as f64 / MIB as f64 / s } else { 0.0 };
        Report {
            seconds,
            grew: taken.grew.map(|b| per(b, all)),
            peak: taken.peak.map(|b| b as f64 / MIB as f64),
            let_go: [0, 1].map(|p| taken.let_go[p].map(|b| per(b, seconds[p]))),
            shrank: [0, 1].map(|p| taken.shrank[p].map(|b| per(b, seconds[p]))),
        }
    }
}

#[cfg(any(test, feature = "diagnostics"))]
impl Report {
    /// For the memory line.
    pub(crate) fn describe(&self) -> String {
        let kinds: Vec<String> = (0..KINDS)
            .map(|k| {
                let gone = if COUNTS_LET_GO[k] {
                    format!("let go {:.1} and {:.1}", self.let_go[1][k], self.let_go[0][k])
                } else {
                    "let go (not counted)".to_owned()
                };
                format!(
                    "{} grew {:.1} (most {:.0} in a second), {gone}, shrank {:.1} and {:.1}",
                    NAMES[k], self.grew[k], self.peak[k], self.shrank[1][k], self.shrank[0][k]
                )
            })
            .collect();
        format!(
            "since the last line ({:.0} s, {:.0} s of them with the PC short), MB a second by kind (let go and shrank: with the PC short, \
             and not): {}",
            self.seconds[0] + self.seconds[1],
            self.seconds[1],
            kinds.join("; ")
        )
    }
}

#[cfg(feature = "diagnostics")]
static RATES: Mutex<Rates> = Mutex::new(Rates {
    last: None,
    ms: [0; 2],
    grew: [0; KINDS],
    peak: [0; KINDS],
    let_go: [[0; KINDS]; 2],
    shrank: [[0; KINDS]; 2],
});

/// Looks at our memory once, at the sweep after it let go of what it lets go (`host::sweep`): `card_shared` is the
/// card's use of the PC's memory (`Host::video_memory`'s fourth).
#[cfg(feature = "diagnostics")]
pub(crate) fn sample(card_shared: Option<u64>) {
    use crate::pool::{BLOCK_BYTES, COUNTED_SHARED, COUNTED_STAGING, COUNTED_UPLOAD, LET_GO_BYTES};
    let [copies, windows_let_go] = crate::shadow::copies_and_let_go_bytes();
    let [_, staging_let_go] = crate::texture::let_go();
    let blocks = |i: usize| [BLOCK_BYTES[i].load(Ordering::Relaxed), LET_GO_BYTES[i].load(Ordering::Relaxed)];
    let [staging_blocks, staging_blocks_let_go] = blocks(COUNTED_STAGING);
    let [shared_blocks, shared_blocks_let_go] = blocks(COUNTED_SHARED);
    let [upload_blocks, upload_blocks_let_go] = blocks(COUNTED_UPLOAD);
    let (_, private) = crate::copystat::process_memory();
    let sample = Sample {
        at_ms: crate::host::now_ms(),
        alive: [
            copies,
            crate::texture::live_staging_bytes(),
            staging_blocks,
            shared_blocks,
            upload_blocks,
            private,
            card_shared.unwrap_or(0),
        ],
        let_go: [windows_let_go, staging_let_go, staging_blocks_let_go, shared_blocks_let_go, upload_blocks_let_go, 0, 0],
        pressured: crate::residency::pressured(),
    };
    RATES.lock().unwrap_or_else(|e| e.into_inner()).observe(sample);
}

/// What the residency line appends: the rates since the last line ([`Rates`]) and what the budget did since the start.
#[cfg(feature = "diagnostics")]
pub(crate) fn line_part() -> String {
    let rates = RATES.lock().unwrap_or_else(|e| e.into_inner()).take().describe();
    let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
    format!(
        "{rates}; the PC budget (VEXPORT_PC_BUDGET {}, policy.rs PcBudget) since the start: let go sooner for it {} windows {} MB and {} \
         staging buffers {} MB; new staging for textures fetched ahead with the PC short asked for {}, refused {} ({} MB admitted, {} MB \
         refused, VEXPORT_PC_BUDGET_STAGING_MB_S {})",
        if on() { "on" } else { "off" },
        n(&SOONER[SOONER_WINDOWS][0]),
        n(&SOONER[SOONER_WINDOWS][1]) >> 20,
        n(&SOONER[SOONER_STAGING][0]),
        n(&SOONER[SOONER_STAGING][1]) >> 20,
        n(&GROWTH[0]),
        n(&GROWTH[1]),
        n(&GROWTH[2]) >> 20,
        n(&GROWTH[3]) >> 20,
        staging_cap() >> 20,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without the switch or without pressure the usual time; with both, at most a second, never longer than usual.
    #[test]
    fn idle_things_go_sooner_only_under_pressure_with_the_budget() {
        assert_eq!(idle_for(5_000, false, false), 5_000);
        assert_eq!(idle_for(5_000, true, false), 5_000);
        assert_eq!(idle_for(5_000, false, true), 5_000);
        assert_eq!(idle_for(5_000, true, true), PRESSURE_IDLE_MS);
        assert_eq!(idle_for(2_000, true, true), PRESSURE_IDLE_MS);
        assert_eq!(idle_for(300_000, true, true), PRESSURE_IDLE_MS);
        // Already shorter: kept.
        assert_eq!(idle_for(500, true, true), 500);
    }

    /// The cap holds within a second, the first request may cross it alone, and the next second begins anew.
    #[test]
    fn growth_is_capped_per_second() {
        let cap = 64 * MIB;
        let mut a = Allowance::default();
        assert!(admit_in(&mut a, 10_000, 32 * MIB, cap));
        assert!(admit_in(&mut a, 10_100, 32 * MIB, cap));
        assert!(!admit_in(&mut a, 10_200, MIB, cap), "the second's cap is used up");
        assert!(!admit_in(&mut a, 10_999, 64 * MIB, cap));
        // A new second.
        assert!(admit_in(&mut a, 11_000, 64 * MIB, cap));
        assert!(!admit_in(&mut a, 11_500, 64 * MIB, cap));
        // One request bigger than the cap goes alone, first in its second.
        let mut b = Allowance::default();
        assert!(admit_in(&mut b, 20_000, 128 * MIB, cap));
        assert!(!admit_in(&mut b, 20_001, 4096, cap));
        // A cap of 0 admits nothing.
        let mut c = Allowance::default();
        assert!(!admit_in(&mut c, 30_000, 4096, 0));
    }

    /// Unset or not a number: 64 MB a second; a number of MB as given; 0 none.
    #[test]
    fn the_staging_cap_is_read_in_mb_a_second() {
        assert_eq!(staging_cap_of(None), 64 * MIB);
        assert_eq!(staging_cap_of(Some("x")), 64 * MIB);
        assert_eq!(staging_cap_of(Some(" 128 ")), 128 * MIB);
        assert_eq!(staging_cap_of(Some("0")), 0);
    }

    fn sample(at_ms: u64, alive: u64, let_go: u64, pressured: bool) -> Sample {
        let mut s = Sample { at_ms, pressured, ..Sample::default() };
        s.alive[0] = alive;
        s.let_go[0] = let_go;
        s
    }

    /// A burst: copies grow 200 MB a second for two seconds, then the PC is short and 300 MB go in a second while
    /// 100 MB are made. Growth is by all seconds, letting go by the seconds of its own pressure.
    #[test]
    fn rates_split_growth_and_letting_go_by_pressure() {
        let mut r = Rates::default();
        r.observe(sample(0, 1000 * MIB, 0, false));
        r.observe(sample(1000, 1200 * MIB, 0, false));
        r.observe(sample(2000, 1400 * MIB, 0, false));
        // Under pressure: +100 made, 300 let go: alive -200.
        r.observe(sample(3000, 1200 * MIB, 300 * MIB, true));
        let report = r.take();
        assert_eq!(report.seconds, [2.0, 1.0]);
        assert!((report.grew[0] - 400.0 / 3.0).abs() < 1e-9, "{report:?}");
        assert_eq!(report.peak[0], 200.0);
        assert_eq!(report.let_go[1][0], 300.0);
        assert_eq!(report.let_go[0][0], 0.0);
        assert_eq!(report.shrank[1][0], 200.0);
        assert_eq!(report.shrank[0][0], 0.0);
        // The next interval begins from the last look.
        r.observe(sample(4000, 1300 * MIB, 300 * MIB, false));
        let next = r.take();
        assert_eq!(next.seconds, [1.0, 0.0]);
        assert_eq!(next.grew[0], 100.0);
        assert_eq!(next.let_go[1][0], 0.0, "no pressure: no rate under it");
        assert!(next.describe().contains("host copies of title memory grew 100.0"), "{}", next.describe());
    }

    /// Nothing looked at: all rates 0, no division by zero; one look alone is only a beginning.
    #[test]
    fn rates_of_nothing_are_zero() {
        let mut r = Rates::default();
        assert_eq!(r.take().grew, [0.0; KINDS]);
        r.observe(sample(5000, 10 * MIB, 0, true));
        let report = r.take();
        assert_eq!(report.seconds, [0.0, 0.0]);
        assert_eq!(report.let_go[1], [0.0; KINDS]);
        // Two looks in the same millisecond: counted, the peak by one millisecond.
        r.observe(sample(5000, 11 * MIB, 0, true));
        assert_eq!(r.take().peak[0], 1000.0);
    }
}
