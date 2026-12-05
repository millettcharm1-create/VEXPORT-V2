//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VEXPORT_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VEXPORT_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at % 4 == 0 && len % 4 == 0
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VEXPORT_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VEXPORT_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

/// Runs of whole words longer than pairs take, in one dispatch a copy
/// (`crate::policy::Strategy::SendGather`): the runs' bytes lie in the
/// submission's memory as for a copy command each, and at `at` a description
/// of each piece of [`CHUNK_WORDS`] words or fewer (where it is in the memory,
/// where it goes in the copy, how many words), a group a piece. The root
/// signature is the scatter's, so the two share it in a list.
const GATHER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer memory : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    if (group.x >= count) return;
    uint3 piece = memory.Load3(at + group.x * 12u);
    uint whole = piece.z & ~3u;
    [loop]
    for (uint w = thread * 4u; w < whole; w += 256u) {
        card.Store4(piece.y + w * 4u, memory.Load4(piece.x + w * 4u));
    }
    if (thread < piece.z - whole) {
        uint w = whole + thread;
        card.Store(piece.y + w * 4u, memory.Load(piece.x + w * 4u));
    }
}
"#;

/// The words of a piece of a gathered run: a group of 64 threads copies 16
/// bytes each, four times.
const CHUNK_WORDS: usize = 1024;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// [`GATHER`], with [`Pass::root`]; `None` if it could not be made (the
    /// runs then go as copies, as before).
    gather: Option<ID3D12PipelineState>,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let make = |code: &[u8]| {
                host.device.CreateComputePipelineState::<ID3D12PipelineState>(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
            };
            let pso = make(&code).ok()?;
            name(&pso, || "vexport: changed words sent to the card".into());
            let gather = match compile(GATHER, windows::core::s!("main"), windows::core::s!("cs_5_1")).and_then(|code| make(&code)) {
                Ok(gather) => {
                    name(&gather, || "vexport: runs of words sent to the card, gathered".into());
                    Some(gather)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "the gather of runs sent up could not be made: they go as copies (VEXPORT_SEND_GATHER)");
                    None
                }
            };
            Some(Pass { root, pso, gather })
        }
    })
    .as_ref()
}

/// Whether a run of `len` bytes at offset `at` of a copy goes in the copy's
/// gather ([`GATHER`], `crate::policy::Strategy::SendGather`): whole words,
/// longer than pairs take, at offsets a dword of the gather holds.
fn gathered(at: usize, len: usize) -> bool {
    at % 4 == 0 && len % 4 == 0 && len > SHORT && at + len <= u32::MAX as usize
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    kept_with(on_card(), crate::residency::pressured())
}

/// [`kept`]: 256 MB of the card's memory; 768 MB of the PC's, and 128 MB while the PC is short of memory
/// (`crate::residency::pressured`). A submission sends 46 to 71 MB a frame in the city (sessions play-1201-162450
/// and play-1201-171722), from memory of its own taken here and given back when it has run, so 128 MB kept is two
/// frames' worth beside those in the air; the 17 buffers alive held 424 MB of the PC's memory while it had 57 to
/// 300 MB free.
fn kept_with(on_card: bool, pressured: bool) -> u64 {
    match (on_card, pressured) {
        (true, _) => 256 << 20,
        (false, false) => 768 << 20,
        (false, true) if spare_fit() => 192 << 20,
        (false, true) => 128 << 20,
    }
}

/// `VEXPORT_SEND_SPARE_FIT=1` (off by default): the memory a submission's bytes are taken to is made in steps of 16
/// MiB, not doubles, and 192 MB of it is kept while the PC is short of memory, not 128. By doubles a 71 MB send took
/// 128 MB, and 128 MB kept was one such buffer: with two submissions in the air the next missed, and its new buffer
/// was waited for until the card had it (`host::resident`). In play-1203-230306 (Series X, under pressure 165 s of
/// 448) that wait was the stall of 4 s at frame 16059, as at frames 1908 and 2610 of the two runs before.
fn spare_fit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_SEND_SPARE_FIT").is_some_and(|v| v == "1"))
}

/// The size memory of [`memory`] is made in for `size` bytes: 8 MiB at least; by doubles, or with `fit` in steps of
/// 16 MiB.
fn sized(size: u64, fit: bool) -> u64 {
    let size = size.max(8 << 20);
    if fit { size.next_multiple_of(16 << 20) } else { size.next_power_of_two() }
}

/// Lets go of spare memory past [`kept`] (called once a second while the PC is short of memory: what was kept
/// before the pressure began goes then, not only at the next give-back).
pub(crate) fn trim_spare() {
    let gone: Vec<Memory> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
            gone.push(spare.remove(0));
        }
        gone
    };
    // Released outside the lock.
    drop(gone);
}

#[cfg(test)]
mod kept_tests {
    #[test]
    fn less_is_kept_while_the_pc_is_short_of_memory() {
        const M: u64 = 1 << 20;
        assert_eq!(super::kept_with(false, false), 768 * M);
        assert_eq!(super::kept_with(false, true), 128 * M);
        assert_eq!(super::kept_with(true, false), 256 * M);
        assert_eq!(super::kept_with(true, true), 256 * M);
        // (Sizes: by doubles, or in steps of 16 MiB.)
        assert_eq!(super::sized(71 * M, false), 128 * M);
        assert_eq!(super::sized(71 * M, true), 80 * M);
        assert_eq!(super::sized(1, false), 8 * M);
        assert_eq!(super::sized(1, true), 16 * M);
        assert_eq!(super::sized(32 * M, true), 32 * M);
    }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VEXPORT_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = sized(size, spare_fit());
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides (with [`take_beside`],
/// and of waiting for the copies given to the kept threads: [`Own::settle`]).
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many); ranges gathered
/// ([`GATHER`]: as the copied ones), and their pieces' descriptions (where in
/// the memory, how many).
#[derive(Debug, Default, PartialEq, Eq)]
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
    gathered: Vec<(usize, u64, usize)>,
    chunks: (u64, u32),
}

impl Copy {
    /// Whether it is written by a dispatch (pairs or gathered pieces).
    fn stored(&self) -> bool {
        self.pairs.1 > 0 || self.chunks.1 > 0
    }
}

/// Where a take's bytes go in its memory, for copies with these changed
/// ranges (in order, apart): each copy's runs that are not pairs, as copies
/// or (with `gather`, those [`gathered`] says) gathered, 16-byte aligned;
/// then its pairs, then its gathered pieces' descriptions. With the bytes
/// it all takes.
fn lay_out<'a>(ranges: impl Iterator<Item = &'a [(usize, usize)]>, gather: bool) -> (Vec<Copy>, u64) {
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::new();
    for ranges in ranges {
        let mut copy = Copy::default();
        for &(a, b) in ranges.iter().filter(|r| !short(r)) {
            if gather && gathered(a, b - a) {
                copy.gathered.push((a, at, b - a));
            } else {
                copy.runs.push((a, at, b - a));
            }
            at += ((b - a) as u64).next_multiple_of(16);
        }
        let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
        copy.pairs = (at, words as u32);
        at += (words as u64 * 8).next_multiple_of(16);
        let chunks: usize = copy.gathered.iter().map(|g| (g.2 / 4).div_ceil(CHUNK_WORDS)).sum();
        copy.chunks = (at, chunks as u32);
        at += (chunks as u64 * 12).next_multiple_of(16);
        copies.push(copy);
    }
    (copies, at)
}

/// The descriptions of a copy's gathered pieces ([`GATHER`]): where each is in
/// the memory, where it goes in the copy, its words.
fn chunks_of(copy: &Copy) -> impl Iterator<Item = [u32; 3]> + '_ {
    copy.gathered.iter().flat_map(|&(a, from, n)| {
        let words = n / 4;
        (0..words.div_ceil(CHUNK_WORDS)).map(move |k| {
            let w = k * CHUNK_WORDS;
            [(from + (w * 4) as u64) as u32, (a + w * 4) as u32, (words - w).min(CHUNK_WORDS) as u32]
        })
    })
}

/// Diagnostics, since the last frame-rate line: where the submitting thread's
/// time "for copies in the card's memory" goes (the split line's part: around
/// and in `Host::card_before`), in nanoseconds, and what the lists it makes
/// hold ([`at`] names the places). Counted with the feature only.
static SPLIT: [std::sync::atomic::AtomicU64; at::N] = [const { std::sync::atomic::AtomicU64::new(0) }; at::N];

/// The places of [`SPLIT`].
pub(super) mod at {
    /// Nanoseconds: settling the flights for room in the compare's results
    /// (`Host::card_results_low`), declaring the shader writes, waiting for
    /// the queue's order (with the relay), taking what changed
    /// (`crate::shadow::card_dirty`), waiting for the compare's lists, making
    /// hashes of copies declared the first time, taking the bytes
    /// ([`super::take`]), resetting the send list, recording the sends,
    /// recording the hash passes, waiting for the take's copies beside,
    /// closing and sending the list, the compare's plan and list, the placed
    /// copies behind.
    pub(crate) const LOW: usize = 0;
    pub(crate) const DECLARE: usize = 1;
    pub(crate) const ORDER: usize = 2;
    pub(crate) const DIRTY: usize = 3;
    pub(crate) const WORK: usize = 4;
    pub(crate) const PREP: usize = 5;
    pub(crate) const TAKE: usize = 6;
    pub(crate) const RESET: usize = 7;
    pub(crate) const SENDS: usize = 8;
    pub(crate) const REHASH: usize = 9;
    pub(crate) const SETTLE: usize = 10;
    pub(crate) const EXECUTE: usize = 11;
    pub(crate) const COMPARE: usize = 12;
    pub(crate) const PLACED: usize = 13;
    /// The places of times are those below this.
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) const TIMES: usize = 14;
    /// Counts: plans made, send lists sent, copies sent to, their ranges,
    /// copy commands, barriers (each transition), scatter dispatches, gather
    /// dispatches, runs gathered, hash dispatches, compare dispatches.
    pub(crate) const PLANS: usize = 14;
    pub(crate) const LISTS: usize = 15;
    pub(crate) const COPIES: usize = 16;
    pub(crate) const RANGES: usize = 17;
    pub(crate) const COPY_CALLS: usize = 18;
    pub(crate) const BARRIERS: usize = 19;
    pub(crate) const SCATTERS: usize = 20;
    pub(crate) const GATHERS: usize = 21;
    pub(crate) const GATHERED: usize = 22;
    pub(crate) const REHASHES: usize = 23;
    pub(crate) const COMPARES: usize = 24;
    pub(crate) const N: usize = 25;
}

/// Adds `n` at `place` of [`SPLIT`] (diagnostics builds).
pub(super) fn count(place: usize, n: u64) {
    if cfg!(feature = "diagnostics") {
        SPLIT[place].fetch_add(n, Ordering::Relaxed);
    }
}

/// Times the parts of [`SPLIT`] one after the other (diagnostics builds;
/// nothing without).
pub(super) struct Clock(#[cfg(feature = "diagnostics")] std::cell::Cell<std::time::Instant>);

impl Clock {
    pub(super) fn start() -> Clock {
        Clock(
            #[cfg(feature = "diagnostics")]
            std::cell::Cell::new(std::time::Instant::now()),
        )
    }

    /// What came since the last lap (or the start) was `place`.
    pub(super) fn lap(&self, place: usize) {
        #[cfg(feature = "diagnostics")]
        {
            let now = std::time::Instant::now();
            SPLIT[place].fetch_add((now - self.0.replace(now)).as_nanos() as u64, Ordering::Relaxed);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = place;
    }
}

/// [`SPLIT`], taken, as the end of the line of our passes over copies in the
/// card's memory (`frames` since the last).
#[cfg(feature = "diagnostics")]
pub(super) fn split_text(frames: f64) -> String {
    let n: Vec<f64> = SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0)).collect();
    split_text_of(&n)
}

#[cfg(any(test, feature = "diagnostics"))]
fn split_text_of(n: &[f64]) -> String {
    let ms = |i: usize| n[i] / 1e6;
    let commands = n[at::COPY_CALLS] + n[at::BARRIERS] + n[at::SCATTERS] + n[at::GATHERS] + n[at::REHASHES];
    let per_command = if commands > 0.0 { (n[at::SENDS] + n[at::REHASH]) / 1e3 / commands } else { 0.0 };
    format!(
        "; the submitting thread for them per frame: {:.2} ms in all, {:.2} settling for room in the compare's results, {:.2} \
         declaring shader writes, {:.2} waiting for the queue's order, {:.2} taking what changed, {:.2} waiting for the \
         compare's lists, {:.2} hashes of copies declared the first time, {:.2} taking the bytes, {:.2} resetting the send \
         list, {:.2} recording the sends, {:.2} recording the hash passes, {:.2} waiting for the take's copies beside, \
         {:.2} closing and sending the list, {:.2} the compare after the lists, {:.2} placed copies; in {:.1} plans and \
         {:.1} send lists: {:.0} copies' {:.0} ranges, {:.0} copy commands, {:.0} barriers, {:.0} scatter and {:.0} gather \
         dispatches ({:.0} runs gathered, VEXPORT_SEND_GATHER), {:.0} hash and {:.0} compare dispatches; {:.2} us \
         recording a send or hash command",
        (0..at::TIMES).map(ms).sum::<f64>(),
        ms(at::LOW),
        ms(at::DECLARE),
        ms(at::ORDER),
        ms(at::DIRTY),
        ms(at::WORK),
        ms(at::PREP),
        ms(at::TAKE),
        ms(at::RESET),
        ms(at::SENDS),
        ms(at::REHASH),
        ms(at::SETTLE),
        ms(at::EXECUTE),
        ms(at::COMPARE),
        ms(at::PLACED),
        n[at::PLANS],
        n[at::LISTS],
        n[at::COPIES],
        n[at::RANGES],
        n[at::COPY_CALLS],
        n[at::BARRIERS],
        n[at::SCATTERS],
        n[at::GATHERS],
        n[at::GATHERED],
        n[at::REHASHES],
        n[at::COMPARES],
        per_command,
    )
}

/// Whether the long copies of [`take`] run on the kept threads while the
/// thread that prepares the submission records the list that sends them,
/// and are waited for before that list is closed ([`Own::settle`];
/// `VEXPORT_SEND_TAKE_BESIDE=0`: waited for in `take`, as before; `check`:
/// the bytes are compared with where they came from when they are waited
/// for, which reads upload memory and is slow; `VEXPORT_AB` can name it).
///
/// The list names offsets only, and until it is closed nothing reads the
/// memory or writes the CPU sides the bytes come from: the card reads the
/// memory when the list runs, the copies at their place in the lists and
/// the next submission's refreshes come after `Host::card_before`, and a
/// landing leaves out what was taken for a later send. A take of less than
/// 512 KiB is copied at once (`crate::shadow::copy_all_beside`).
///
/// Here `take` was 2.4 to 2.6 ms a frame of the submitting thread for 18 to
/// 32 MB (medians over the frame lines of runs d8-lprof to d12-bkab that
/// sent more than 5 MB); `copy_all` copies a take of up to 4 MiB on that
/// thread alone. After ReZOnGithub/VIctory-lap 003e55a (GPL-3.0-or-later):
/// there "17.6 MB a frame at the boat, 1.9 to 2.1 ms a frame of the thread
/// that prepares submissions", and A/B run ab_g12 (boat phases): "frame
/// median -0.52 +-0.32 ms, mean -0.45 +-0.39; the preparing thread's time
/// in the take 2.1 -> 0.5 ms a frame, its work 33.5 -> 32.5"; with `check`,
/// run sm10: "3,351 takes, 2,513 MB, 0 that differed". Here (Series X, RTX
/// 4060 Ti, 2026-11-29): `check` moving, 21,883 takes of 49,572 MB compared, 0
/// that differed; in turns of 4 s with three other switches the submitting
/// thread worked -0.54 +-0.33 ms a frame standing, the frame's mean -0.82
/// +-0.54 standing and its median -1.41 +-1.51 moving.
fn take_beside() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VEXPORT_SEND_TAKE_BESIDE") {
        return u8::from(on);
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VEXPORT_SEND_TAKE_BESIDE").as_deref() {
        Ok("0") => 0,
        Ok("check") => 2,
        _ => 1,
    })
}

/// `VEXPORT_SEND_TAKE_BESIDE=check`, since the start: takes compared when
/// they were waited for, bytes compared, and takes that were not the bytes
/// they came from (must be 0).
static BESIDE_CHECK: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For the frame line, with `VEXPORT_SEND_TAKE_BESIDE=check`.
#[cfg(feature = "diagnostics")]
pub(crate) fn beside_line() -> Option<String> {
    (take_beside() == 2).then(|| {
        format!(
            "submissions' own bytes copied beside (VEXPORT_SEND_TAKE_BESIDE=check), since the start: {} takes compared when waited for, {} MB, {} that differed (must be 0)",
            BESIDE_CHECK[0].load(Ordering::Relaxed),
            BESIDE_CHECK[1].load(Ordering::Relaxed) >> 20,
            BESIDE_CHECK[2].load(Ordering::Relaxed)
        )
    })
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    /// The long copies into the memory, while they are not waited for
    /// ([`take_beside`]). (First: dropped, it waits, before the memory
    /// goes.)
    beside: Option<crate::shadow::Beside>,
    /// With `VEXPORT_SEND_TAKE_BESIDE=check`: those copies (from, to,
    /// bytes).
    moved: Vec<(usize, usize, usize)>,
    memory: Memory,
    copies: Vec<Copy>,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let sides: Vec<(usize, &[(usize, usize)])> =
        dirty.iter().map(|(shadow, ranges)| (shadow.card_data() as usize, ranges.as_slice())).collect();
    take_from(host, &sides, crate::policy::on(crate::policy::Strategy::SendGather))
}

/// [`take`] of copies whose CPU sides are at these addresses, with these
/// changed ranges; with `gather`, runs of whole words go in a dispatch a copy
/// ([`GATHER`]) if it could be made.
pub(super) fn take_from(host: &Host, sides: &[(usize, &[(usize, usize)])], gather: bool) -> Option<Own> {
    let began = std::time::Instant::now();
    let gather = gather && pass(host)?.gather.is_some();
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let (mut copies, mut at) = lay_out(sides.iter().map(|s| s.1), gather);
    if gather && at > u64::from(u32::MAX) {
        // (The gather's places are dwords.)
        (copies, at) = lay_out(sides.iter().map(|s| s.1), false);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    for (&(from, ranges), copy) in sides.iter().zip(&copies) {
        moves.extend(copy.runs.iter().chain(&copy.gathered).map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        let mut to = (memory.data + copy.chunks.0 as usize) as *mut [u32; 3];
        for chunk in chunks_of(copy) {
            // SAFETY: inside the memory, which has room for every piece's
            // description, at the copy's place for them.
            unsafe {
                to.write_unaligned(chunk);
                to = to.add(1);
            }
        }
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        for ranges in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                work.push((from, ranges, to));
                to += words * 8;
            }
        }
    }
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    crate::land::each_under(work.len(), &one);
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    let mode = take_beside();
    let moved = if mode == 2 { moves.clone() } else { Vec::new() };
    let beside = if mode == 0 {
        crate::shadow::copy_all(moves);
        None
    } else {
        Some(crate::shadow::copy_all_beside(moves))
    };
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { beside, moved, memory, copies })
}

impl Own {
    /// The bytes are all in the memory when this returns ([`take_beside`]):
    /// called before anything reads the memory, the card included (the list
    /// that sends them goes to the queue), and before the CPU sides they
    /// came from are written again.
    pub(super) fn settle(&self) {
        let Some(beside) = &self.beside else {
            return;
        };
        let began = std::time::Instant::now();
        beside.join();
        STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        if !self.moved.is_empty() {
            let mut bytes = 0;
            let same = self.moved.iter().all(|&(src, dst, len)| {
                bytes += len as u64;
                // SAFETY: both sides of a copy of `take`: a copy's CPU side
                // (the caller holds the copy) and the memory; no one writes
                // either now.
                unsafe { std::slice::from_raw_parts(src as *const u8, len) == std::slice::from_raw_parts(dst as *const u8, len) }
            });
            BESIDE_CHECK[0].fetch_add(1, Ordering::Relaxed);
            BESIDE_CHECK[1].fetch_add(bytes, Ordering::Relaxed);
            if !same {
                let n = BESIDE_CHECK[2].fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    tracing::warn!(n, "a submission's own bytes, copied beside, are not the bytes they came from when waited for (VEXPORT_SEND_TAKE_BESIDE=check)");
                }
            }
        }
    }

    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
    ) {
        let targets: Vec<(&ID3D12Resource, bool, bool)> = dirty
            .iter()
            .zip(&self.copies)
            .map(|((shadow, _), copy)| {
                let sent = !copy.runs.is_empty() || copy.stored();
                let hashed = sent && shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
                (&shadow.buffer, looked(shadow), hashed)
            })
            .collect();
        // SAFETY: the caller's.
        unsafe { self.record_into(host, list, &targets) };
    }

    /// [`Own::record`] into the card sides `targets` (one for each copy of the
    /// take, in its order): each with whether it is in `COPY_DEST` (else in
    /// the common state) and whether it is left readable by compute shaders.
    /// Counts what it records ([`count`]).
    ///
    /// # Safety
    /// As [`Own::record`]; the buffers are live and hold the copies' ranges.
    pub(super) unsafe fn record_into(&self, host: &Host, list: &ID3D12GraphicsCommandList, targets: &[(&ID3D12Resource, bool, bool)]) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        let mut calls = 0u64;
        for (&(buffer, looked, hashed), copy) in targets.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(buffer, a as u64, &self.memory.buffer, from, n as u64) };
            }
            calls += copy.runs.len() as u64;
            let mut state = (looked || !copy.runs.is_empty()).then_some(dest);
            if copy.stored() {
                if let Some(was) = state {
                    first.push(transition(buffer, was, write));
                }
                state = Some(write);
            }
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.stored())
            {
                last.push(transition(buffer, was, read));
            }
        }
        count(at::COPY_CALLS, calls);
        count(at::BARRIERS, (first.len() + last.len()) as u64);
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(Copy::stored)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetComputeRootShaderResourceView(1, self.memory.buffer.GetGPUVirtualAddress());
                // Each word of a run is the pairs' or a gathered piece's, never both: no copy needs a barrier between
                // the two.
                if self.copies.iter().any(|c| c.pairs.1 > 0) {
                    list.SetPipelineState(&pass.pso);
                    for (&(buffer, ..), copy) in targets.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                        list.SetComputeRootUnorderedAccessView(2, buffer.GetGPUVirtualAddress());
                        const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                        let (at, words) = copy.pairs;
                        let mut done = 0;
                        while done < words {
                            let n = (words - done).min(MOST);
                            let constants = [at as u32 + done * 8, n];
                            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                            list.Dispatch(n.div_ceil(64), 1, 1);
                            count(at::SCATTERS, 1);
                            done += n;
                        }
                    }
                }
                if let Some(gather) = &pass.gather
                    && self.copies.iter().any(|c| c.chunks.1 > 0)
                {
                    list.SetPipelineState(gather);
                    for (&(buffer, ..), copy) in targets.iter().zip(&self.copies).filter(|(_, c)| c.chunks.1 > 0) {
                        list.SetComputeRootUnorderedAccessView(2, buffer.GetGPUVirtualAddress());
                        const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                        let (at, chunks) = copy.chunks;
                        let mut done = 0;
                        while done < chunks {
                            let n = (chunks - done).min(MOST);
                            let constants = [at as u32 + done * 12, n];
                            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                            list.Dispatch(n, 1, 1);
                            count(at::GATHERS, 1);
                            done += n;
                        }
                        count(at::GATHERED, copy.gathered.len() as u64);
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory, to be kept until the submission has run. (The copies
    /// given to the kept threads are waited for before it returns, if
    /// [`Own::settle`] has not.)
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests;
