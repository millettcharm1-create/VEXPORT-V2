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

// Card first (`VEXPORT_CARD_FIRST`, policy.rs `CardFirst`, off by default, not measured yet).
//
// The PC of 2026-12-01 (32 GB, RTX 5070 Ti of 16 GB with resizable BAR and GPU upload heaps) ran out of its own
// memory (29-30 GB private) while the card held some 6.4 GB of ours by the census, and the memory line said
// "the PC's shared with the card 2018 MB": shared buffers of host copies (shadow.rs, 855 MB), blocks of shared
// buffers (pool/small.rs, 608 MB) and upload buffers, most of them blocks of texture staging (pool.rs, ~400 MB).
// Much of that the CPU only writes, and the card's memory the CPU maps (D3D12_HEAP_TYPE_GPU_UPLOAD) takes it as
// well: it is the card's own memory (L1, counted in its local budget), write-combined for the CPU, so writes go
// over the bus at about the speed of upload memory's while a CPU read of it crosses the bus uncached, a few bytes at
// a time (not measured here; MJP's "GPU Memory Pools in D3D12", NVIDIA's "Optimizing DX12 Resource Uploads to the
// GPU Using CPU-Visible VRAM"). Over its budget the system may page such memory out to the PC's memory (Microsoft's
// residency notes: "only as an extreme last resort"), so card first stays under a line of the budget with a margin
// and stops before the card is full.
//
// What it does, only with the switch, on a card apart from the PC's memory that offers GPU upload heaps:
// - [`card_first_room`]: new card memory for these is made only while the card's use, the new bytes and
//   [`card_first_margin`] stay under [`card_first_line`] percent of its budget, and not while it is tight;
// - [`card_first_observe`] (once a second, `pool::room`): past the line the card is tight until its use is 5 points
//   under it; while tight the pools keep no empty card block, so card blocks go back as their pieces do, and new
//   pieces are the PC's. Live buffers are not moved: a buffer's place is its address for lists in the air.

/// The line, in percent of the card's budget, under which card first makes card memory: `VEXPORT_CARD_FIRST_LINE`
/// (default 85), from 50 up to 4 under the textures' line (`resource::room_percent`, 90: textures go first).
pub(crate) fn card_first_line() -> u64 {
    static LINE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LINE.get_or_init(|| {
        line_of(std::env::var("VEXPORT_CARD_FIRST_LINE").ok().as_deref(), crate::resource::room_percent())
    })
}

fn line_of(value: Option<&str>, texture_room: u64) -> u64 {
    let asked = value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(85);
    asked.min(texture_room.saturating_sub(4)).max(50)
}

/// Bytes of the card's budget card first leaves free under its line: `VEXPORT_CARD_FIRST_MARGIN_MB` (default 512).
fn card_first_margin() -> u64 {
    static MARGIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MARGIN.get_or_init(|| {
        std::env::var("VEXPORT_CARD_FIRST_MARGIN_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(512) * MIB
    })
}

/// Whether `bytes` more fit: `used + bytes + margin` within `line` percent of `budget`.
fn card_fits(budget: u64, used: u64, bytes: u64, line: u64, margin: u64) -> bool {
    u128::from(used) + u128::from(bytes) + u128::from(margin) <= u128::from(budget) * u128::from(line) / 100
}

/// Whether the card is tight after a look at it: past the line it becomes so, and it stays so until its use is 5
/// points under the line.
fn tight_after(was: bool, budget: u64, used: u64, line: u64) -> bool {
    let used = u128::from(used) * 100;
    let budget = u128::from(budget);
    if was { used > budget * u128::from(line.saturating_sub(5)) } else { used > budget * u128::from(line) }
}

static CARD_TIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Times the card became tight since the start.
static CARD_TIGHT_TIMES: AtomicU64 = AtomicU64::new(0);

/// Whether card first is on for memory made now: the switch, a card apart from the PC's memory, and GPU upload heaps.
pub(crate) fn card_first_on() -> bool {
    crate::policy::on(crate::policy::Strategy::CardFirst)
        && crate::placement::separate_card_memory()
        && crate::host::host().is_some_and(|h| h.mapped_card_memory())
}

/// Whether card first is on and the card tight now ([`card_first_observe`]).
pub(crate) fn card_first_tight() -> bool {
    CARD_TIGHT.load(Ordering::Relaxed)
}

/// The card's memory looked at once a second (`pool::room`; `memory` is `Host::video_memory`): tight or not.
pub(crate) fn card_first_observe(memory: Option<[u64; 4]>) {
    let Some([budget, used, ..]) = memory else { return };
    if budget == 0 {
        return;
    }
    let was = CARD_TIGHT.load(Ordering::Relaxed);
    let now = tight_after(was, budget, used, card_first_line());
    if now != was {
        CARD_TIGHT.store(now, Ordering::Relaxed);
        if now {
            CARD_TIGHT_TIMES.fetch_add(1, Ordering::Relaxed);
        }
        if card_first_on() {
            tracing::info!(
                tight = now,
                used_mb = used >> 20,
                budget_mb = budget >> 20,
                line = card_first_line(),
                "card first (VEXPORT_CARD_FIRST): the card's memory {}",
                if now { "is tight: no new card memory for what the CPU only writes, card blocks drain" } else { "has room again" }
            );
        }
    }
}

/// Whether `bytes` of card memory the CPU maps may be made now for what the CPU only writes: card first on, the card
/// not tight, and the bytes under the line with the margin, by the card's use as the system counts it now. Counted
/// as turned down when not.
pub(crate) fn card_first_room(bytes: u64) -> bool {
    if !card_first_on() {
        return false;
    }
    let fits = !card_first_tight()
        && crate::host::host()
            .and_then(|h| h.video_memory())
            .is_some_and(|[budget, used, ..]| budget > 0 && card_fits(budget, used, bytes, card_first_line(), card_first_margin()));
    if !fits {
        CARD_FIRST_REFUSED[0].fetch_add(1, Ordering::Relaxed);
        CARD_FIRST_REFUSED[1].fetch_add(bytes, Ordering::Relaxed);
    }
    fits
}

/// What card first places, by kind: blocks of texture staging, blocks of small upload buffers, blocks of small
/// shared buffers, shared buffers of their own (over 4 MiB).
pub(crate) const CARD_STAGING_BLOCKS: usize = 0;
pub(crate) const CARD_UPLOAD_BLOCKS: usize = 1;
pub(crate) const CARD_SHARED_BLOCKS: usize = 2;
pub(crate) const CARD_SHARED_OWN: usize = 3;
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const CARD_KINDS: [&str; 4] =
    ["blocks of texture staging", "blocks of upload buffers", "blocks of shared buffers", "shared buffers of their own"];
/// Of each kind: bytes made in card memory since the start (each byte the PC's memory did not have to give), and
/// bytes alive.
static CARD_FIRST_MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static CARD_FIRST_ALIVE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Asked for and turned down since the start ([`card_first_room`]): how many, bytes.
static CARD_FIRST_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `bytes` of `kind` were made in card memory for card first.
pub(crate) fn card_first_made(kind: usize, bytes: u64) {
    CARD_FIRST_MADE[kind].fetch_add(bytes, Ordering::Relaxed);
    CARD_FIRST_ALIVE[kind].fetch_add(bytes, Ordering::Relaxed);
}

/// `bytes` of `kind` made for card first went.
pub(crate) fn card_first_gone(kind: usize, bytes: u64) {
    CARD_FIRST_ALIVE[kind].fetch_sub(bytes, Ordering::Relaxed);
}

/// The memory line's part of card first: empty while it is off and never placed anything.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn card_first_text() -> String {
    let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let made: u64 = CARD_FIRST_MADE.iter().map(n).sum();
    if !card_first_on() && made == 0 {
        return String::new();
    }
    let kinds: Vec<String> = (0..CARD_KINDS.len())
        .map(|k| format!("{} {} MB alive ({} MB made)", CARD_KINDS[k], n(&CARD_FIRST_ALIVE[k]) >> 20, n(&CARD_FIRST_MADE[k]) >> 20))
        .collect();
    format!(
        "card first (VEXPORT_CARD_FIRST {}, line {} % of the card's budget less {} MB, {}; tight {} times): moved from the PC's \
         memory into card memory the CPU maps {} MB alive ({} MB made since the start): {}; turned down {} ({} MB)",
        if card_first_on() { "on" } else { "off" },
        card_first_line(),
        card_first_margin() >> 20,
        if card_first_tight() { "tight now" } else { "room now" },
        n(&CARD_TIGHT_TIMES),
        CARD_FIRST_ALIVE.iter().map(n).sum::<u64>() >> 20,
        made >> 20,
        kinds.join(", "),
        n(&CARD_FIRST_REFUSED[0]),
        n(&CARD_FIRST_REFUSED[1]) >> 20,
    )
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
    let card_first = match card_first_text() {
        t if t.is_empty() => t,
        t => format!("; {t}"),
    };
    format!(
        "{rates}{card_first}; the PC budget (VEXPORT_PC_BUDGET {}, policy.rs PcBudget) since the start: let go sooner for it {} windows {} MB and {} \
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

    /// The line: 85 unless asked, never past 4 under the textures' line nor under 50.
    #[test]
    fn the_card_first_line_stays_under_the_textures() {
        assert_eq!(line_of(None, 90), 85);
        assert_eq!(line_of(Some(" 80 "), 90), 80);
        assert_eq!(line_of(Some("95"), 90), 86);
        assert_eq!(line_of(Some("10"), 90), 50);
        assert_eq!(line_of(Some("x"), 97), 85);
    }

    /// Bytes fit with the margin under the line; the card is tight past the line and stays so until 5 under it.
    #[test]
    fn card_first_fits_under_the_line_and_waits_5_points_under_it_once_tight() {
        let budget = 14_483 * MIB;
        // 6.4 GB in use of 14.5: an 8 MiB block fits with 512 MB kept free under 85 %.
        assert!(card_fits(budget, 6_400 * MIB, 8 * MIB, 85, 512 * MIB));
        // 85 % is 12,310 MB: 11,800 + 8 + 512 is past it.
        assert!(!card_fits(budget, 11_800 * MIB, 8 * MIB, 85, 512 * MIB));
        assert!(card_fits(budget, 11_700 * MIB, 8 * MIB, 85, 512 * MIB));
        assert!(!card_fits(0, 0, 1, 85, 0));
        // Tight past 85 %, and still at 82 %; room again under 80 %.
        assert!(!tight_after(false, 100, 85, 85));
        assert!(tight_after(false, 100, 86, 85));
        assert!(tight_after(true, 100, 82, 85));
        assert!(tight_after(true, 100, 81, 85));
        assert!(!tight_after(true, 100, 80, 85));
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
