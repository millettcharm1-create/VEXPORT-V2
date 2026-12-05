//! The console's memory classes, and what each is on the PC.
//!
//! The console has one memory that both processors reach; the PC has two, the
//! PC's own and the card's, joined by the bus. Most of this crate is the
//! bridge between them: host copies of title memory on the card
//! (`crate::shadow`), what the title's CPU writes found and sent up, what
//! shaders write fetched back and landed. Bridged the same way for all of
//! it, every byte of title memory costs as if both processors read and wrote
//! it all the time.
//!
//! They do not, and the title says which of them may when it asks for the
//! memory: the protection it passes to `XMemVirtualAlloc` carries, beside the
//! CPU's access, how the CPU caches the pages (0x200 uncached, 0x400
//! write-combined) and the GPU's own access (0x800 none, 0x1000 read,
//! 0x2000 read and write, 0x4000 to 0x10000 the same with execute), and its
//! XMem flags say whether the GPU maps the memory at all (bit 1). That is the
//! console's own classification of its one memory, the one its programmers
//! chose for each block, and it is what decides here how a block is put on
//! the PC ([`Class`]):
//!
//! | Class | The console | On the PC |
//! |---|---|---|
//! | [`Class::CpuOnly`] | the GPU does not map it | the PC's memory alone: no shader can reach it, so nothing of it is copied, watched for the card or landed ([`cpu_only_no_back`]); its whole 64 KiB blocks are neither guarded nor refreshed ([`cpu_only_unguarded`]) |
//! | [`Class::GpuReadOnly`] | the GPU reads it, a write would fault | a copy on the card that only goes up; nothing comes back (`VEXPORT_GPU_READ_ONLY_NO_BACK`, `crate::shadow`) |
//! | [`Class::WriteCombined`] | the CPU writes it uncached and does not read it back | a copy on the card; what shaders write there stays there (`VEXPORT_WC_NO_BACK`, `crate::shadow`) |
//! | [`Class::Shared`] | both read and write it, cached | both ways, as before |
//!
//! Before this file the two rules that already followed the classes kept a
//! list each, filled by two calls from `vexport-hle`'s `xmem` that read the
//! protection each their own way; the class of everything else was never
//! kept. Here every block the title asks for is noted once with its class,
//! a block noted inside another (the parts of the title's 32-bit graphics
//! heap, which it asks for again with their own protection) takes its part
//! from the outer one, and the frame-rate line says how much title memory
//! each class has and how much of what shaders are declared to write falls
//! in each ([`line`]): which class the bridge's cost is in.
//!
//! What the title asked for, in one session of 2026-11-29 (the same
//! executable, an RTX 5070 Ti): CPU-only 16.6 GB of reservations (0x4, flags
//! 0x21); shared 4.0 GB (0x2004) and 1.4 GB (0x22004); write-combined 1.8 and
//! 1.3 GB (0x2404); the 32-bit graphics heap 185 MB, whose GPU read-only parts
//! hold 38 MB.
//!
//! shortcut: a protection the title changes later (`VirtualProtect` of its
//! own) is not seen; the class stays the one it asked for.

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The console's GPU access bits of a protection: `PAGE_GRAPHICS_NOACCESS`
/// 0x800, `_READONLY` 0x1000, `_READWRITE` 0x2000, `_EXECUTE` 0x4000,
/// `_EXECUTE_READ` 0x8000, `_EXECUTE_READWRITE` 0x10000.
const GPU_ACCESS: u32 = 0x800 | 0x1000 | 0x2000 | 0x4000 | 0x8000 | 0x1_0000;
/// Of them, those with which the GPU reaches the memory at all.
const GPU_REACHES: u32 = GPU_ACCESS & !0x800;
/// Of them, those that let it write.
const GPU_WRITES: u32 = 0x2000 | 0x1_0000;
/// The CPU's write-combined bit.
const WRITE_COMBINE: u32 = 0x400;
/// The XMem flag of memory the GPU maps (`GRAPHICS` is 3 in `xmem`: both
/// processors).
const FLAG_GPU: u64 = 2;

/// How a block of title memory is used, by what the title asked for it as.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
pub enum Class {
    /// No GPU access asked for, and not GPU memory by its flags.
    CpuOnly = 0,
    /// The GPU reads it and may not write it.
    GpuReadOnly = 1,
    /// The CPU writes it write-combined; the GPU reads and writes it.
    WriteCombined = 2,
    /// Both reach it, the CPU through its caches.
    Shared = 3,
}

impl Class {
    pub const ALL: [Class; 4] = [Class::CpuOnly, Class::GpuReadOnly, Class::WriteCombined, Class::Shared];

    /// The class of a block asked for with the console's protection
    /// `protect` and XMem `flags`.
    ///
    /// CPU-only takes both signs, no GPU access in the protection and no
    /// GPU flag: one alone (the protection of a reservation whose parts are
    /// asked for again with their own, the 32-bit heap's 0x1 with flags 7)
    /// is not taken for it.
    pub fn of(protect: u32, flags: u64) -> Class {
        let gpu = protect & GPU_REACHES;
        if gpu == 0 && protect & GPU_ACCESS != 0 {
            // `PAGE_GRAPHICS_NOACCESS`: mapped for the GPU, which may not touch it.
            return Class::GpuReadOnly;
        }
        if gpu == 0 {
            return if flags & FLAG_GPU == 0 { Class::CpuOnly } else { Class::Shared };
        }
        if gpu & GPU_WRITES == 0 {
            Class::GpuReadOnly
        } else if protect & WRITE_COMBINE != 0 {
            Class::WriteCombined
        } else {
            Class::Shared
        }
    }

    fn name(self) -> &'static str {
        match self {
            Class::CpuOnly => "CPU only",
            Class::GpuReadOnly => "GPU read-only",
            Class::WriteCombined => "write-combined",
            Class::Shared => "shared",
        }
    }
}

/// Title memory by class: `[start, end)` and its class, by start, none
/// overlapping; and the allocations by their start, with their ends, for a
/// release that names only the start.
#[derive(Default)]
struct Regions {
    by_start: BTreeMap<u64, (u64, Class)>,
    allocations: BTreeMap<u64, u64>,
}

impl Regions {
    /// `[start, end)` is `class`: what was there before is cut away.
    fn note(&mut self, start: u64, end: u64, class: Class) {
        if start >= end {
            return;
        }
        self.cut(start, end);
        self.by_start.insert(start, (end, class));
    }

    /// Nothing is known of `[start, end)` any more; what reaches past it on
    /// either side keeps its part.
    fn cut(&mut self, start: u64, end: u64) {
        if let Some((&from, &(to, class))) = self.by_start.range(..start).next_back()
            && to > start
        {
            self.by_start.insert(from, (start, class));
            if to > end {
                self.by_start.insert(end, (to, class));
            }
        }
        let inside: Vec<u64> = self.by_start.range(start..end).map(|(&from, _)| from).collect();
        for from in inside {
            let (to, class) = self.by_start.remove(&from).expect("listed");
            if to > end {
                self.by_start.insert(end, (to, class));
            }
        }
    }

    /// The parts of `[start, end)` that have a class, in order and cut to it.
    fn parts(&self, start: u64, end: u64) -> Vec<(u64, u64, Class)> {
        if start >= end {
            return Vec::new();
        }
        let before = self.by_start.range(..start).next_back().filter(|(_, (to, _))| *to > start);
        before
            .into_iter()
            .chain(self.by_start.range(start..end))
            .map(|(&from, &(to, class))| (from.max(start), to.min(end), class))
            .collect()
    }

    /// The stretch `at` lies in and its slot in [`COST`] ([`slot_at`]): the
    /// region with its class, or the gap between regions with
    /// [`NO_CLASS`].
    fn around(&self, at: u64) -> (u64, u64, u8) {
        use std::ops::Bound::{Excluded, Unbounded};
        let before = self.by_start.range(..=at).next_back();
        if let Some((&from, &(to, class))) = before
            && to > at
        {
            return (from, to, class as u8);
        }
        let gap_from = before.map_or(0, |(_, &(to, _))| to);
        let gap_to = self.by_start.range((Excluded(at), Unbounded)).next().map_or(u64::MAX, |(&from, _)| from);
        (gap_from, gap_to, NO_CLASS)
    }

    /// The class of all of `[start, end)`, if all of it has one and the same.
    fn whole(&self, start: u64, end: u64) -> Option<Class> {
        let parts = self.parts(start, end);
        let class = parts.first()?.2;
        let mut at = start;
        for &(from, to, c) in &parts {
            if from != at || c != class {
                return None;
            }
            at = to;
        }
        (at >= end).then_some(class)
    }
}

static REGIONS: RwLock<Option<Regions>> = RwLock::new(None);

/// Bytes of title memory asked for, by class, since the start.
static ASKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Bytes shaders were declared to write, by class of the memory under them,
/// and with none, since the last frame-rate line ([`declared`]).
static DECLARED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The title asked for `[at, at + len)` with the console's protection
/// `protect` and XMem `flags` (`vexport-hle`'s `XMemVirtualAlloc`, also for
/// a part of a reservation it asks for again). `allocation`: a block of its
/// own, which a release by its start alone takes away whole.
pub fn title_memory_class(at: usize, len: usize, protect: u32, flags: u64, allocation: bool) {
    if len == 0 {
        return;
    }
    let class = Class::of(protect, flags);
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    {
        let mut regions = REGIONS.write().unwrap_or_else(|e| e.into_inner());
        let regions = regions.get_or_insert_with(Default::default);
        regions.note(start, end, class);
        if allocation {
            regions.allocations.insert(start, end);
        }
        // (Under the lock, after the change: [`slot_at`]'s caches.)
        GENERATION.fetch_add(1, Ordering::Release);
    }
    ASKED[class as usize].fetch_add(len as u64, Ordering::Relaxed);
}

/// The title let go of `[at, at + len)`; `len` 0: of the allocation that
/// starts at `at`.
pub(crate) fn freed(at: usize, len: usize) {
    let mut regions = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    let Some(regions) = regions.as_mut() else {
        return;
    };
    let start = at as u64;
    let end = if len == 0 {
        match regions.allocations.remove(&start) {
            Some(end) => end,
            None => match regions.by_start.get(&start) {
                Some(&(end, _)) => end,
                None => return,
            },
        }
    } else {
        start.saturating_add(len as u64)
    };
    regions.cut(start, end);
    GENERATION.fetch_add(1, Ordering::Release);
}

/// Whether shaders never write `[at, at + len)`, by the console's class of all of it (CPU-only or GPU read-only):
/// then the title's bytes are all there is of it, and the copies on the card only follow them. xmem holds pages as
/// write-watched memory only there (`xmem/watched.rs`): what it tells the GPU side then re-sends the range from the
/// title's bytes, which would undo what shaders wrote into a copy of memory they write and that is not copied back.
pub fn title_memory_gpu_never_writes(at: usize, len: usize) -> bool {
    matches!(class_of(at as u64, len as u64), Some(Class::CpuOnly | Class::GpuReadOnly))
}

/// The class of all of `[start, start + len)`, if it has one.
pub(crate) fn class_of(start: u64, len: u64) -> Option<Class> {
    REGIONS.read().unwrap_or_else(|e| e.into_inner()).as_ref()?.whole(start, start + len.max(1))
}

/// The parts of `[start, end)` whose class `want` takes, in order and cut to
/// the range.
pub(crate) fn parts_where(start: u64, end: u64, want: impl Fn(Class) -> bool) -> Vec<(u64, u64)> {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let Some(regions) = regions.as_ref() else {
        return Vec::new();
    };
    regions.parts(start, end).into_iter().filter(|&(_, _, class)| want(class)).map(|(from, to, _)| (from, to)).collect()
}

/// Shaders are declared to write `[start, start + len)`: counted by the
/// class of the memory under it ([`line`]).
pub(crate) fn declared(start: u64, len: u64) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let parts = regions.as_ref().map(|r| r.parts(start, start + len)).unwrap_or_default();
    drop(regions);
    let mut classed = 0;
    for (from, to, class) in parts {
        DECLARED[class as usize].fetch_add(to - from, Ordering::Relaxed);
        classed += to - from;
    }
    DECLARED[4].fetch_add(len.saturating_sub(classed), Ordering::Relaxed);
}

/// Whether what shaders are declared to write in CPU-only title memory is
/// left out of the copy-back (`VEXPORT_CPU_ONLY_NO_BACK=1`; off by default).
/// The console's GPU does not map such memory, so no shader there writes it;
/// a view the host binds over it reaches it only by its size (a view of a
/// GPU block next to it, cut on the 64 KiB grid). [`line`] says how much is
/// declared there before this is turned on. Not run in the title yet.
pub(crate) fn cpu_only_no_back() -> bool {
    // The policy table decides it (crate::policy, one row per strategy).
    crate::policy::on(crate::policy::Strategy::CpuOnlyNoBack)
}

/// Whether a host copy of `[start, start + len)` about to get a shared buffer may get it in card memory the CPU maps
/// with card first (`VEXPORT_CARD_FIRST`, `crate::pool::small::card_first_shared`): only where no CPU reads that
/// buffer, as the CPU reads card memory across the bus, uncached. That is
/// - a `window` outside buffers: no shader is declared to write one (`crate::shadow`'s `window_mapped_most`, which
///   puts windows in such memory already with `VEXPORT_WINDOWS_BAR_MB`), so no snapshot or compare reads it; the
///   refresh only writes it;
/// - a title buffer copy with no side on the card (`one_sided`) wholly in GPU read-only memory while shader writes
///   there are left out of the copy-back (`VEXPORT_GPU_READ_ONLY_NO_BACK`, now) and neither strategy that compares
///   such a copy with title memory can be on (`VEXPORT_GPU_READ_ONLY_SEND_CHANGED`,
///   `VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE`): nothing then snapshots, compares or fetches it.
///
/// Every other copy stays the PC's: the copy-back snapshots and compares its CPU side on the CPU.
pub(crate) fn card_first_shared_wanted(start: u64, len: u64, window: bool, one_sided: bool) -> bool {
    use crate::policy::{Strategy, ever_on, on};
    if !on(Strategy::CardFirst) {
        return false;
    }
    window
        || one_sided
            && unread_copy(
                class_of(start, len),
                on(Strategy::GpuReadOnlyNoBack),
                ever_on(Strategy::GpuReadOnlySendChanged) || ever_on(Strategy::GpuReadOnlyUploadOnce),
            )
}

/// [`card_first_shared_wanted`] for a title buffer copy, of the class of its memory and the strategies.
fn unread_copy(class: Option<Class>, no_back: bool, compared: bool) -> bool {
    class == Some(Class::GpuReadOnly) && no_back && !compared
}

/// Whether 64 KiB blocks wholly in CPU-only title memory are left out of the
/// guards and the refreshes (`VEXPORT_CPU_ONLY_UNGUARDED`, on unless `0`;
/// `VEXPORT_AB` switches it by turns): never made read-only, never told
/// written by an asking of `crate::watch` (the guards' and the kernel's
/// write watch alike), so a host copy over such a block takes it once and
/// then leaves it as it is. The console's GPU does not map that memory, so no
/// shader reads a copy's bytes there; the title's own CPU reads and writes go
/// to title memory, which keeps no protection of ours. A block partly in
/// another class (or in none) is guarded and refreshed as before.
///
/// Why: in a gameplay run (Series X profile, RTX 5070 Ti) the cost line said,
/// per frame and all threads, "CPU only 59-62 faults in 0.66-0.71 ms (11-11.5
/// us each), 4.2-5.0 MB made read-only in 0.73-0.93 ms (11-12 us a 64 KiB
/// block)", about 1.5 ms a frame of guard work, the faults on the title's own
/// threads; and "CPU only: 0 copies 0 MB": the guards came from copies that
/// start in a GPU class and reach into CPU-only memory (`crate::watch`'s
/// `guard` makes every block of an asked range that is not clean read-only,
/// the range rounded out to 64 KiB: windows of 4 MiB on the 1 MiB grid, views
/// bound by size over a GPU block next to it), or from other views of a
/// guarded page (`protect_alias`), which stay guarded: a write through a
/// CPU-only view of a page that is also shown at a GPU address is a write of
/// the GPU's memory.
///
/// What it risks: a class the title changes later with `VirtualProtect` (to
/// give the GPU access) is not seen (this file's shortcut), and a copy's bytes
/// there would stay as first taken. The copy-back needs nothing of it: what
/// shaders wrote is found by comparing a copy with what it held, which the
/// copy's CPU-only bytes still are ([`cpu_only_no_back`] stays its own
/// switch, for what it saves).
pub(crate) fn cpu_only_unguarded() -> bool {
    // The policy table decides it (crate::policy, one row per strategy).
    crate::policy::on(crate::policy::Strategy::CpuOnlyUnguarded)
}

/// The runs of `block`-byte blocks of `[first, last)` (block numbers) that lie
/// wholly in CPU-only title memory, in order, `[from, to)` each; a block
/// partly in another class or in none is not one. From [`stretch_at`]'s
/// per-thread cache: the regions' lock is taken only where the walk leaves
/// the thread's last stretch. Empty while no CPU-only memory was ever asked
/// for.
pub(crate) fn cpu_only_blocks(first: usize, last: usize, block: usize) -> Vec<(usize, usize)> {
    if ASKED[Class::CpuOnly as usize].load(Ordering::Relaxed) == 0 {
        return Vec::new();
    }
    whole_blocks_of(first, last, block, Class::CpuOnly as u8, stretch_at)
}

/// [`cpu_only_blocks`] of the slot `slot`, with `stretch` for
/// [`stretch_at`]: stretches of the slot that meet are one.
fn whole_blocks_of(first: usize, last: usize, block: usize, slot: u8, mut stretch: impl FnMut(u64) -> (u64, u64, u8)) -> Vec<(usize, usize)> {
    let size = block as u64;
    let (start, end) = ((first as u64).saturating_mul(size), (last as u64).saturating_mul(size));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut close = |from: u64, to: u64| {
        let (a, b) = (from.div_ceil(size) as usize, (to / size) as usize);
        if a < b {
            match runs.last_mut() {
                Some((_, e)) if *e == a => *e = b,
                _ => runs.push((a, b)),
            }
        }
    };
    let mut run: Option<u64> = None;
    let mut at = start;
    while at < end {
        let (_, to, s) = stretch(at);
        // (The stretch holds `at`: it ends past it.)
        let next = to.clamp(at + 1, end);
        if s == slot {
            run.get_or_insert(at);
        } else if let Some(from) = run.take() {
            close(from, at);
        }
        at = next;
    }
    if let Some(from) = run {
        close(from, end);
    }
    runs
}

/// Whether 64 KiB block `block` is left stale on purpose
/// ([`cpu_only_unguarded`]): for checks that compare copies with title
/// memory.
pub(crate) fn left_stale(block: usize) -> bool {
    cpu_only_unguarded() && !cpu_only_blocks(block, block + 1, 64 << 10).is_empty()
}

/// What [`cpu_only_unguarded`] left out, or would, and what refreshes took
/// of CPU-only memory, by address ([`LEFT`]).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) mod left {
    /// With the switch on: CPU-only blocks of askings left alone (neither
    /// made read-only nor told written; counted at each asking that gets
    /// past the blocks' bits), and bytes the kernel's write watch told
    /// written in them that were not noted.
    pub(crate) const BLOCKS: usize = 0;
    pub(crate) const KERNEL: usize = 1;
    /// With it off: CPU-only blocks askings told written (and guarded), and
    /// bytes the kernel told written in them.
    pub(crate) const WOULD_BLOCKS: usize = 2;
    pub(crate) const WOULD_KERNEL: usize = 3;
    /// Bytes of CPU-only memory refreshes took into copies, by address: of
    /// pages the copy took before, of pages never taken, and of ranges not
    /// watched (copied whole); of all of them, those into windows.
    pub(crate) const TAKEN: usize = 4;
    pub(crate) const TAKEN_NEW: usize = 5;
    pub(crate) const WHOLE: usize = 6;
    pub(crate) const IN_WINDOWS: usize = 7;
    /// CPU-only blocks made read-only as other views of a guarded page
    /// (`crate::watch`'s `protect_alias`, kept either way).
    pub(crate) const ALIAS_RO: usize = 8;
    pub(crate) const N: usize = 9;
}

/// [`left`]'s counts since the last [`cost_line`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
static LEFT: [AtomicU64; left::N] = [const { AtomicU64::new(0) }; left::N];

/// Counts `n` at `what` of [`left`] (with diagnostics).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[inline]
pub(crate) fn cpu_left(what: usize, n: u64) {
    if cfg!(feature = "diagnostics") && n != 0 {
        LEFT[what].fetch_add(n, Ordering::Relaxed);
    }
}

/// A refresh took title memory `[from, to)` into a copy (`what`: [`left::TAKEN`],
/// [`left::TAKEN_NEW`] or [`left::WHOLE`]; `window`: the copy is a window):
/// its CPU-only bytes counted (diagnostics only).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn cpu_only_taken(from: usize, to: usize, what: usize, window: bool) {
    if !cfg!(feature = "diagnostics") || ASKED[Class::CpuOnly as usize].load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut at = from as u64;
    let mut bytes = 0;
    while at < to as u64 {
        let (_, end, slot) = stretch_at(at);
        let next = end.clamp(at + 1, to as u64);
        if slot == Class::CpuOnly as u8 {
            bytes += next - at;
        }
        at = next;
    }
    cpu_left(what, bytes);
    if window {
        cpu_left(left::IN_WINDOWS, bytes);
    }
}

/// 64 KiB block at `at` was made read-only as another view of a guarded page:
/// counted if it is CPU-only memory.
#[cfg(feature = "diagnostics")]
pub(crate) fn alias_read_only(at: u64) {
    if slot_at(at) == Class::CpuOnly as u8 {
        cpu_left(left::ALIAS_RO, 1);
    }
}

/// [`cost_line`]'s part of [`LEFT`] (taken, as `n`) over `frames`: empty with
/// nothing counted.
#[cfg(any(test, feature = "diagnostics"))]
fn cpu_left_text(n: &[u64; left::N], frames: f64) -> String {
    if n.iter().all(|&v| v == 0) {
        return String::new();
    }
    let frames = frames.max(1.0);
    let per = |what: usize| n[what] as f64 / frames;
    let mb = |what: usize| per(what) / 1e6;
    let block_mb = |what: usize| per(what) * 65536.0 / 1e6;
    format!(
        "; CPU-only blocks left unguarded and not refreshed (VEXPORT_CPU_ONLY_UNGUARDED): while on {:.0} blocks of 64 KiB \
         a frame met by askings not guarded nor told written ({:.1} MB not refreshed at most), {:.2} MB the write watch \
         found written not refreshed; while off {:.0} blocks told written and guarded ({:.1} MB), {:.2} MB found written \
         by the write watch; {:.0} CPU-only blocks made read-only as other views of guarded pages (kept); refreshes took \
         {:.1} MB of CPU-only memory by address ({:.1} MB taken before, {:.1} MB never taken, {:.1} MB of ranges copied \
         whole; {:.1} MB into windows)",
        per(left::BLOCKS),
        block_mb(left::BLOCKS),
        mb(left::KERNEL),
        per(left::WOULD_BLOCKS),
        block_mb(left::WOULD_BLOCKS),
        mb(left::WOULD_KERNEL),
        per(left::ALIAS_RO),
        mb(left::TAKEN) + mb(left::TAKEN_NEW) + mb(left::WHOLE),
        mb(left::TAKEN),
        mb(left::TAKEN_NEW),
        mb(left::WHOLE),
        mb(left::IN_WINDOWS),
    )
}

/// For the frame-rate line: title memory by class, and what shaders were
/// declared to write in each a frame since the last line.
pub(crate) fn line(frames: f64) {
    let declared: Vec<f64> = DECLARED.iter().map(|d| d.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames.max(1.0)).collect();
    let asked: Vec<u64> = ASKED.iter().map(|a| a.load(Ordering::Relaxed) >> 20).collect();
    if asked.iter().all(|&a| a == 0) {
        return;
    }
    let by_class = Class::ALL
        .iter()
        .map(|&c| format!("{} {} MB, {:.1} MB a frame", c.name(), asked[c as usize], declared[c as usize]))
        .collect::<Vec<_>>()
        .join("; ");
    tracing::info!(
        "title memory by the console's class (memclass.rs), asked for since the start and declared written by shaders a frame: \
         {by_class}; in no class {:.1} MB a frame",
        declared[4]
    );
}

// What the bridge costs, by class.
//
// Measurement for the redesign that gives each class one home on the PC: per
// class, the host copies alive and what keeping them in sync took a frame
// (refreshes, the write watch and the guards, the copy-back), logged as one
// line a frame-rate window ([`cost_line`]). Counted with diagnostics only
// (the recorders are empty otherwise); atomics only, no lock on the hot
// paths beyond a cached look-up:
//
// - A host copy (`crate::shadow::Shadow`) looks its class up once, when it
//   is made, by the class at its start ([`slot_at`]), and keeps it: its
//   refreshes and copy-back count there. A copy that spans classes (a 4 MiB
//   window over two blocks) is all counted in the class at its start: not
//   split, as `parts_where` would take the regions' lock and allocate on
//   every refresh.
// - What is counted by address (a guard fault, blocks made read-only, a
//   write-watch asking) takes the class at the address it starts at, from a
//   per-thread cache of the last stretch looked up ([`slot_at`]), checked
//   against [`GENERATION`]: the regions' lock is taken only when the thread
//   looks outside its last stretch or the regions changed.
// - A class noted for memory after a copy of it was made is not seen by
//   that copy (the title asks for its blocks before its GPU uses them).

/// [`COST`]'s slot of memory in no class (not asked for through
/// `title_memory_class`, or let go).
pub(crate) const NO_CLASS: u8 = 4;

/// Changes of [`REGIONS`], for [`slot_at`]'s caches.
static GENERATION: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// The last stretch [`slot_at`] looked up on this thread: the
    /// [`GENERATION`] it was looked up in, `[from, to)`, its slot. Plain
    /// data (no destructor, `AGENTS.md`: runtime traps).
    static LAST: std::cell::Cell<(u64, u64, u64, u8)> = const { std::cell::Cell::new((0, 0, 0, NO_CLASS)) };
}

/// The slot in [`COST`] of the memory at `at`: its class (`Class as u8`), or
/// [`NO_CLASS`]. Cheap where it is asked again within the stretch it was
/// last asked in on the thread (see above); also in the guards' fault
/// handler, as the regions' lock is never held while title memory is
/// written.
pub(crate) fn slot_at(at: u64) -> u8 {
    stretch_at(at).2
}

/// The stretch `at` lies in, `[from, to)`, and its slot ([`slot_at`], from
/// the same per-thread cache): where a refresh cuts what it takes by class
/// (`crate::shadow`'s `VEXPORT_GPU_READ_ONLY_SEND_CHANGED`).
pub(crate) fn stretch_at(at: u64) -> (u64, u64, u8) {
    let generation = GENERATION.load(Ordering::Acquire);
    let cached = LAST.try_with(|last| {
        let (g, from, to, slot) = last.get();
        (g == generation && from <= at && at < to).then_some((from, to, slot))
    });
    if let Ok(Some(stretch)) = cached {
        return stretch;
    }
    let (from, to, slot) =
        REGIONS.read().unwrap_or_else(|e| e.into_inner()).as_ref().map_or((0, u64::MAX, NO_CLASS), |r| r.around(at));
    let _ = LAST.try_with(|last| last.set((generation, from, to, slot)));
    (from, to, slot)
}

/// The slot a host copy of `[start, ...)` keeps ([`slot_at`] with
/// diagnostics; [`NO_CLASS`] without, where nothing is counted).
pub(crate) fn copy_slot(start: u64) -> u8 {
    if cfg!(feature = "diagnostics") { slot_at(start) } else { NO_CLASS }
}

/// [`COST`]'s counts of a slot. The first two are now (host copies alive and
/// the title bytes they copy), the rest since the last [`cost_line`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod field {
    pub(super) const COPIES: usize = 0;
    pub(super) const COPY_BYTES: usize = 1;
    /// Bytes refreshes copied from title memory into copies, and their time.
    pub(super) const REFRESHED: usize = 2;
    pub(super) const REFRESH_NS: usize = 3;
    /// Writes of the title's that faulted on a guard and opened it.
    pub(super) const FAULTS: usize = 4;
    /// Bytes of blocks made read-only to guard them.
    pub(super) const READ_ONLY: usize = 5;
    /// Bytes the kernel's write watch was asked about.
    pub(super) const WATCH_ASKED: usize = 6;
    /// Bytes of what shaders wrote put into title memory; of pieces fetched
    /// from copies in the card's memory, and those pieces.
    pub(super) const LANDED: usize = 7;
    pub(super) const FETCHED: usize = 8;
    pub(super) const PIECES: usize = 9;
    /// Kernel askings of the write watch (their bytes are [`WATCH_ASKED`]),
    /// their nanoseconds, and of them those made by a submission's one
    /// asking (`crate::watch::ask_once`) and by a flush's asking ahead (the
    /// rest: a range's own, `crate::watch::writes`).
    pub(super) const WATCH_ASKINGS: usize = 10;
    pub(super) const WATCH_NS: usize = 11;
    pub(super) const BY_SUBMISSION: usize = 12;
    pub(super) const BY_FLUSH: usize = 13;
    /// Nanoseconds merging fetched pieces into title memory (all threads).
    pub(super) const BACK_NS: usize = 14;
    /// Why pieces are fetched from copies in the card's memory (merged by
    /// `crate::land`): the 4 KiB pages of them merged, those in which a byte
    /// differs from the copy's CPU side (what the card's compare would fetch
    /// if it flagged 4 KiB and not 64 KiB), pieces in which none does,
    /// pieces whose differing bytes title memory held already; and the bytes
    /// that came down (whole pieces with `VEXPORT_FETCH_CHECK`).
    pub(super) const LOOKED_PAGES: usize = 15;
    pub(super) const DIFFER_PAGES: usize = 16;
    pub(super) const NOTHING_NEW: usize = 17;
    pub(super) const HELD_ALREADY: usize = 18;
    pub(super) const CAME_DOWN: usize = 19;
    /// Nanoseconds of guard write faults that opened a block (their
    /// handler, waits for the guards' lock in it; [`FAULTS`]), and of
    /// making blocks read-only ([`READ_ONLY`]; the `VirtualProtect` calls).
    pub(super) const FAULT_NS: usize = 20;
    pub(super) const PROTECT_NS: usize = 21;
    /// With the card's compare at 4 KiB (`crate::policy::Strategy::CardCompare4K`): pages of declared ranges it
    /// compared, and the bytes the compare at 64 KiB would have fetched that it did not.
    pub(super) const FINE_PAGES: usize = 22;
    pub(super) const FINE_SAVED: usize = 23;
    pub(super) const N: usize = 24;
}

/// Who asks the kernel's write watch (`crate::watch`'s marker on the asking
/// thread), for [`watch_asked`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) mod asker {
    /// A range asked for itself (`crate::watch::writes`).
    pub(crate) const OWN: u8 = 0;
    /// A submission's one asking (`crate::watch::ask_once`).
    pub(crate) const SUBMISSION: u8 = 1;
    /// A flush's asking ahead (`crate::watch::ask_ahead` on its own).
    pub(crate) const FLUSH: u8 = 2;
}

/// One slot's counts, on cache lines of their own.
#[repr(align(128))]
struct Row([AtomicU64; field::N]);

/// The four classes' counts and those of memory in none ([`NO_CLASS`]).
static COST: [Row; 5] = [const { Row([const { AtomicU64::new(0) }; field::N]) }; 5];

#[inline]
fn count(slot: u8, what: usize, n: u64) {
    if cfg!(feature = "diagnostics") && n != 0 {
        COST[usize::from(slot.min(NO_CLASS))].0[what].fetch_add(n, Ordering::Relaxed);
    }
}

/// A host copy of `len` title bytes was made with `slot`.
pub(crate) fn copy_made(slot: u8, len: u64) {
    count(slot, field::COPIES, 1);
    count(slot, field::COPY_BYTES, len);
}

/// A host copy [`copy_made`] with the same `slot` and `len` is gone (or was
/// no copy after all).
pub(crate) fn copy_gone(slot: u8, len: u64) {
    if cfg!(feature = "diagnostics") {
        let row = &COST[usize::from(slot.min(NO_CLASS))].0;
        row[field::COPIES].fetch_sub(1, Ordering::Relaxed);
        row[field::COPY_BYTES].fetch_sub(len, Ordering::Relaxed);
    }
}

/// A refresh of a copy with `slot` copied `bytes` in `ns`.
pub(crate) fn refreshed(slot: u8, bytes: u64, ns: u64) {
    count(slot, field::REFRESHED, bytes);
    count(slot, field::REFRESH_NS, ns);
}

/// A write of the title's at `at` faulted on a guard and opened it, its
/// handler taking `ns`.
#[cfg(feature = "diagnostics")]
pub(crate) fn faulted(at: u64, ns: u64) {
    let slot = slot_at(at);
    count(slot, field::FAULTS, 1);
    count(slot, field::FAULT_NS, ns);
}

/// `[at, at + len)` was made read-only to guard it (by the class at `at`),
/// taking `ns`.
#[cfg(feature = "diagnostics")]
pub(crate) fn made_read_only(at: u64, len: u64, ns: u64) {
    let slot = slot_at(at);
    count(slot, field::READ_ONLY, len);
    count(slot, field::PROTECT_NS, ns);
}

/// The kernel's write watch was asked about `[at, at + len)` (by the class
/// at `at`), taking `ns`, by `who` ([`asker`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_asked(at: u64, len: u64, ns: u64, who: u8) {
    let slot = slot_at(at);
    count(slot, field::WATCH_ASKED, len);
    count(slot, field::WATCH_ASKINGS, 1);
    count(slot, field::WATCH_NS, ns);
    match who {
        asker::SUBMISSION => count(slot, field::BY_SUBMISSION, 1),
        asker::FLUSH => count(slot, field::BY_FLUSH, 1),
        _ => {}
    }
}

/// Now, for a merge timed by class ([`merged`]); `None` without diagnostics.
#[inline]
pub(crate) fn clock() -> Option<std::time::Instant> {
    cfg!(feature = "diagnostics").then(std::time::Instant::now)
}

/// The merge into title memory of a piece fetched from a copy with `slot`,
/// begun at `began` ([`clock`]), is done.
#[inline]
pub(crate) fn merged(slot: u8, began: Option<std::time::Instant>) {
    if let Some(began) = began {
        count(slot, field::BACK_NS, began.elapsed().as_nanos() as u64);
    }
}

/// Of the write-combined gaps between a submission's ranges
/// (`crate::watch`'s `VEXPORT_WC_ASK_TIGHT`), since the last [`cost_line`]:
/// bytes left out of the askings and the askings that took more with the
/// switch on; bytes and askings it would have with it off.
#[cfg(feature = "diagnostics")]
static WC_GAPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// An asking ahead with `VEXPORT_WC_ASK_TIGHT` `on` left out (or would
/// have) `bytes` of write-combined gaps, in `more` askings more.
#[cfg(feature = "diagnostics")]
pub(crate) fn wc_gaps(on: bool, bytes: u64, more: u64) {
    let at = if on { 0 } else { 2 };
    WC_GAPS[at].fetch_add(bytes, Ordering::Relaxed);
    WC_GAPS[at + 1].fetch_add(more, Ordering::Relaxed);
}

/// Of `crate::host`'s `VEXPORT_WC_ASK_RANGES` (write-combined copies asked
/// about and refreshed in the pieces their refreshes read, not their span),
/// since the last [`cost_line`]: copies a submission's asking took in pieces
/// and the bytes between their pieces left out of it, with the switch on;
/// the same it would have, with it off; bytes of refresh spans not
/// refreshed, being between pieces; ranges refreshed outside their copy's
/// pieces (none should be).
static WC_RANGES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission's asking with `VEXPORT_WC_ASK_RANGES` `on` took `copies`
/// write-combined copies in pieces and left out `bytes` between them (or
/// would have).
pub(crate) fn wc_ranges(on: bool, copies: u64, bytes: u64) {
    if cfg!(feature = "diagnostics") {
        let at = if on { 0 } else { 2 };
        WC_RANGES[at].fetch_add(copies, Ordering::Relaxed);
        WC_RANGES[at + 1].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// A refresh of a copy taken in pieces left `bytes` of its span alone.
pub(crate) fn wc_refresh_cut(bytes: u64) {
    if cfg!(feature = "diagnostics") && bytes != 0 {
        WC_RANGES[4].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// `n` ranges refreshed of copies taken in pieces lay outside the pieces.
pub(crate) fn wc_outside(n: u64) {
    if cfg!(feature = "diagnostics") {
        WC_RANGES[5].fetch_add(n, Ordering::Relaxed);
    }
}

/// [`cost_line`]'s part of [`WC_RANGES`] (taken, as `ranges`) over `frames`:
/// empty with nothing counted.
#[cfg(any(test, feature = "diagnostics"))]
fn wc_ranges_text(ranges: &[u64; 6], frames: f64) -> String {
    if ranges.iter().all(|&n| n == 0) {
        return String::new();
    }
    let n = |i: usize| ranges[i] as f64 / frames.max(1.0);
    format!(
        "; write-combined copies asked about and refreshed in the ranges they read, not their span (VEXPORT_WC_ASK_RANGES): \
         {:.0} copies a frame, {:.1} MB between their ranges left out of the askings while on, {:.0} copies {:.1} MB to leave \
         out while off; {:.1} MB of refresh spans not refreshed; {} ranges refreshed outside the pieces (must be 0)",
        n(0),
        n(1) / 1e6,
        n(2),
        n(3) / 1e6,
        n(4) / 1e6,
        ranges[5],
    )
}

/// A piece of `fetched` bytes of a copy with `slot` in the card's memory
/// was fetched and `landed` bytes of it put into title memory.
pub(crate) fn fetched(slot: u8, fetched: u64, landed: u64) {
    count(slot, field::PIECES, 1);
    count(slot, field::FETCHED, fetched);
    count(slot, field::LANDED, landed);
}

/// A piece fetched from a copy with `slot` in the card's memory was merged:
/// `looked` is what `crate::land::looked` says of it (pages, pages
/// differing from the CPU side, title memory held them already).
#[cfg(feature = "diagnostics")]
pub(crate) fn looked(slot: u8, looked: [u32; 3]) {
    let [pages, differing, held] = looked.map(u64::from);
    count(slot, field::LOOKED_PAGES, pages);
    count(slot, field::DIFFER_PAGES, differing);
    count(slot, field::NOTHING_NEW, u64::from(pages != 0 && differing == 0));
    count(slot, field::HELD_ALREADY, held);
}

/// `bytes` of a copy with `slot` in the card's memory came down to be merged.
#[cfg(feature = "diagnostics")]
pub(crate) fn came_down(slot: u8, bytes: u64) {
    count(slot, field::CAME_DOWN, bytes);
}

/// The card's compare at 4 KiB looked at `pages` of a declared range of a copy with `slot`, and left `saved`
/// bytes on the card that the compare at 64 KiB would have fetched (`crate::host`'s `fine_saving`).
pub(crate) fn fine_compared(slot: u8, pages: u64, saved: u64) {
    count(slot, field::FINE_PAGES, pages);
    count(slot, field::FINE_SAVED, saved);
}

/// Write-combined copies whose card side lies in card memory the CPU maps (`crate::policy::Strategy::WriteCombinedInBar`,
/// `crate::shadow`'s `Bar`): alive and their bytes (not taken by the cost line), then since the last line the bytes
/// and runs the refreshes wrote straight into them, the ranges `Host::card_before` did not copy on the card for that,
/// and the bytes that went up on the card all the same, being our own steps' ([`bar`] names the places).
static BAR: [AtomicU64; bar::N] = [const { AtomicU64::new(0) }; bar::N];

/// The places of [`BAR`].
pub(crate) mod bar {
    pub(crate) const COPIES: usize = 0;
    pub(crate) const BYTES: usize = 1;
    pub(crate) const WRITTEN: usize = 2;
    pub(crate) const RUNS: usize = 3;
    pub(crate) const UNSENT: usize = 4;
    pub(crate) const QUEUED: usize = 5;
    pub(crate) const N: usize = 6;
}

/// A write-combined copy's card side of `bytes` was made in card memory the CPU maps.
pub(crate) fn bar_made(bytes: u64) {
    BAR[bar::COPIES].fetch_add(1, Ordering::Relaxed);
    BAR[bar::BYTES].fetch_add(bytes, Ordering::Relaxed);
}

/// Such a card side of `bytes` is gone with its copy.
pub(crate) fn bar_gone(bytes: u64) {
    BAR[bar::COPIES].fetch_sub(1, Ordering::Relaxed);
    BAR[bar::BYTES].fetch_sub(bytes, Ordering::Relaxed);
}

/// A refresh wrote `bytes` in `runs` straight into such a card side.
pub(crate) fn bar_written(bytes: u64, runs: u64) {
    if cfg!(feature = "diagnostics") {
        BAR[bar::WRITTEN].fetch_add(bytes, Ordering::Relaxed);
        BAR[bar::RUNS].fetch_add(runs, Ordering::Relaxed);
    }
}

/// `Host::card_before` copied `ranges` fewer ranges on the card: written straight already.
pub(crate) fn bar_unsent(ranges: u64) {
    if cfg!(feature = "diagnostics") {
        BAR[bar::UNSENT].fetch_add(ranges, Ordering::Relaxed);
    }
}

/// A refresh sent `bytes` up on the card for such a copy, in pages our own steps wrote.
pub(crate) fn bar_queued(bytes: u64) {
    if cfg!(feature = "diagnostics") {
        BAR[bar::QUEUED].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// [`cost_line`]'s part of the copies in card memory the CPU maps ([`BAR`], `n` as counted, over `frames`); empty if
/// there are none and nothing was written.
#[cfg(any(test, feature = "diagnostics"))]
fn bar_text(n: &[u64; bar::N], frames: f64) -> String {
    if n.iter().all(|&v| v == 0) {
        return String::new();
    }
    let frames = frames.max(1.0);
    let per = |what: usize| n[what] as f64 / frames;
    format!(
        "; write-combined copies in card memory the CPU maps (VEXPORT_WC_IN_BAR): {} copies {:.0} MB, {:.1} MB a frame \
         written straight into them in {:.0} runs, {:.0} ranges a frame not sent on the card, {:.2} MB a frame sent on the \
         card all the same (our own steps' pages)",
        n[bar::COPIES] as i64,
        n[bar::BYTES] as i64 as f64 / 1e6,
        per(bar::WRITTEN) / 1e6,
        per(bar::RUNS),
        per(bar::UNSENT),
        per(bar::QUEUED) / 1e6,
    )
}

/// [`cost_line`]'s part of what the compare at 4 KiB saved, by class (`rows` as counted, over `frames`); empty if
/// it compared nothing.
#[cfg(any(test, feature = "diagnostics"))]
fn fine_text(rows: &[[u64; field::N]; 5], frames: f64) -> String {
    let frames = frames.max(1.0);
    let names = Class::ALL.iter().map(|&c| (c.name(), c as usize)).chain([("in no class", usize::from(NO_CLASS))]);
    let parts: Vec<String> = names
        .filter(|&(_, slot)| rows[slot][field::FINE_PAGES] != 0)
        .map(|(name, slot)| {
            let n = |what: usize| rows[slot][what] as f64 / frames;
            format!("{name} {:.0} pages compared, {:.1} MB not fetched", n(field::FINE_PAGES), n(field::FINE_SAVED) / 1e6)
        })
        .collect();
    if parts.is_empty() {
        return String::new();
    }
    format!(
        "; the card's compare at 4 KiB (VEXPORT_CARD_COMPARE_4K), by class: {} (not fetched: what the compare at 64 KiB would have)",
        parts.join(", ")
    )
}

/// [`cost_line`]'s why of what is fetched, of the classes with something
/// fetched and merged (`rows` as counted, over `frames`); empty if none.
#[cfg(any(test, feature = "diagnostics"))]
fn fetched_text(rows: &[[u64; field::N]; 5], frames: f64) -> String {
    const WHY: [usize; 5] = [field::LOOKED_PAGES, field::DIFFER_PAGES, field::NOTHING_NEW, field::HELD_ALREADY, field::CAME_DOWN];
    let frames = frames.max(1.0);
    let names = Class::ALL.iter().map(|&c| (c.name(), c as usize)).chain([("in no class", usize::from(NO_CLASS))]);
    let parts: Vec<String> = names
        .filter(|&(_, slot)| WHY.iter().any(|&what| rows[slot][what] != 0))
        .map(|(name, slot)| {
            let n = |what: usize| rows[slot][what] as f64 / frames;
            format!(
                "{name} {:.1} MB came down, {:.0} pages of 4 KiB merged, {:.0} with a byte that differs from the CPU's side \
                 ({:.1} MB), {:.1} pieces with none, {:.1} whose bytes title memory held already",
                n(field::CAME_DOWN) / 1e6,
                n(field::LOOKED_PAGES),
                n(field::DIFFER_PAGES),
                n(field::DIFFER_PAGES) * 4096.0 / 1e6,
                n(field::NOTHING_NEW),
                n(field::HELD_ALREADY),
            )
        })
        .collect();
    if parts.is_empty() {
        return String::new();
    }
    format!("; what is fetched from copies in the card's memory and why, by class (merged by land.rs): {}", parts.join(", "))
}

/// `bytes` of what shaders wrote to a copy with `slot` in the PC's memory
/// were put into title memory.
pub(crate) fn landed(slot: u8, bytes: u64) {
    count(slot, field::LANDED, bytes);
}

/// What refreshes took of GPU read-only title memory, by address (not by the
/// copy's class at its start), and what was fetched from copies that start
/// in it ([`RO_TAKEN`]): where the class's "up" goes, and what
/// `crate::shadow`'s `VEXPORT_GPU_READ_ONLY_SEND_CHANGED` leaves out.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) mod ro {
    /// Into copies with a card side, pages taken before, with the switch on:
    /// bytes compared with the CPU's side, of them those sent up (changed
    /// dwords, joined), the runs they went in, nanoseconds of it all.
    pub(crate) const COMPARED: usize = 0;
    pub(crate) const SENT: usize = 1;
    pub(crate) const RUNS: usize = 2;
    pub(crate) const COMPARE_NS: usize = 3;
    /// The same with the switch off: bytes taken as before (whole blocks
    /// copied and sent up), and their nanoseconds.
    pub(crate) const WHOLE: usize = 4;
    pub(crate) const WHOLE_NS: usize = 5;
    /// Into copies with a card side, pages never taken (whole either way).
    pub(crate) const NEVER: usize = 6;
    /// Into copies without a card side (the PC's memory, or card memory the
    /// CPU maps): nothing goes up after the copy.
    pub(crate) const NO_CARD: usize = 7;
    /// Of pieces fetched from copies that start in GPU read-only memory: the
    /// bytes that lie in it, and those in other memory.
    pub(crate) const BACK_IN: usize = 8;
    pub(crate) const BACK_OUT: usize = 9;
    /// Of all taken of it (the first four kinds above), the bytes taken into
    /// windows (copies of 4 MiB of memory outside title buffers), the rest
    /// into title buffers' copies.
    pub(crate) const IN_WINDOWS: usize = 10;
    pub(crate) const N: usize = 11;
}

/// GPU read-only blocks and "upload once" (`crate::watch::keep`, `crate::policy::Strategy::GpuReadOnlyUploadOnce`),
/// since the last [`cost_line`] ([`keep`] names the places).
static KEEP: [AtomicU64; keep::N] = [const { AtomicU64::new(0) }; keep::N];

/// The places of [`KEEP`]. The first ones are counted with diagnostics whether the strategy is on or not: where
/// the class's faults and its "up" come from.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) mod keep {
    /// Write faults that opened a block wholly in GPU read-only memory, by the frames since a fault last opened
    /// the same block: in the same frame or the next (the title rewrites it every frame), within the quiet frames
    /// (`crate::watch::keep::quiet`, every few frames), later (rarely), none known (the first: streaming).
    pub(crate) const FAULT_NEXT: usize = 0;
    pub(crate) const FAULT_FEW: usize = 1;
    pub(crate) const FAULT_LATER: usize = 2;
    pub(crate) const FAULT_FIRST: usize = 3;
    /// Such blocks told written at an asking and left open: resting as usual (`VEXPORT_GUARD_REST`,
    /// `VEXPORT_GUARD_HOT`), or kept.
    pub(crate) const LEFT_RESTING: usize = 4;
    pub(crate) const LEFT_KEPT: usize = 5;
    /// Bytes of GPU read-only blocks a copy took again that some copy had taken in the same frame already (what
    /// resting and kept blocks cost the refreshes, and copies that overlap).
    pub(crate) const RETAKEN: usize = 6;
    /// Blocks kept, and let go to the guards again.
    pub(crate) const PROMOTED: usize = 7;
    pub(crate) const DEMOTED: usize = 8;
    /// Kept blocks left open where they would have been made read-only again; of them, those a compare then found
    /// changed: a fault that did not happen (estimated).
    pub(crate) const REPROTECTS_AVOIDED: usize = 9;
    pub(crate) const FAULTS_AVOIDED: usize = 10;
    /// Refreshes' compares of kept blocks: bytes compared, their nanoseconds, bytes sent up, blocks compared, and
    /// of those, blocks found changed.
    pub(crate) const COMPARED: usize = 11;
    pub(crate) const COMPARE_NS: usize = 12;
    pub(crate) const SENT: usize = 13;
    pub(crate) const BLOCKS: usize = 14;
    pub(crate) const CHANGED: usize = 15;
    pub(crate) const N: usize = 16;
}

/// Counts `n` at `what` of [`keep`] (with diagnostics).
#[inline]
pub(crate) fn keep_count(what: usize, n: u64) {
    if cfg!(feature = "diagnostics") && n != 0 {
        KEEP[what].fetch_add(n, Ordering::Relaxed);
    }
}

/// [`cost_line`]'s part of [`KEEP`] (taken, as `n`), with `kept` blocks kept now and `quiet` the quiet frames,
/// over `frames`: empty with nothing counted.
#[cfg(any(test, feature = "diagnostics"))]
fn keep_text(n: &[u64; keep::N], kept: u64, quiet: u64, frames: f64) -> String {
    if kept == 0 && n.iter().all(|&v| v == 0) {
        return String::new();
    }
    let frames = frames.max(1.0);
    let per = |what: usize| n[what] as f64 / frames;
    format!(
        "; GPU read-only faults by frames since the block's last opening (VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE): {:.0} within \
         a frame, {:.0} within {quiet}, {:.0} later, {:.0} first; blocks left open at askings {:.0} resting, {:.0} kept; \
         {:.1} MB taken again of blocks taken earlier in the frame; kept now {kept}, {:.1} kept {:.1} let go a frame, \
         {:.1} re-protections and {:.1} faults avoided (estimated); kept blocks at refresh {:.1} MB compared in {:.2} ms \
         ({:.0} blocks, {:.0} changed), {:.2} MB sent",
        per(keep::FAULT_NEXT),
        per(keep::FAULT_FEW),
        per(keep::FAULT_LATER),
        per(keep::FAULT_FIRST),
        per(keep::LEFT_RESTING),
        per(keep::LEFT_KEPT),
        per(keep::RETAKEN) / 1e6,
        per(keep::PROMOTED),
        per(keep::DEMOTED),
        per(keep::REPROTECTS_AVOIDED),
        per(keep::FAULTS_AVOIDED),
        per(keep::COMPARED) / 1e6,
        per(keep::COMPARE_NS) / 1e6,
        per(keep::BLOCKS),
        per(keep::CHANGED),
        per(keep::SENT) / 1e6,
    )
}

/// [`ro`]'s counts since the last [`cost_line`].
static RO_TAKEN: [AtomicU64; ro::N] = [const { AtomicU64::new(0) }; ro::N];

/// Counts `n` at `what` of [`ro`] (with diagnostics).
#[inline]
pub(crate) fn ro_taken(what: usize, n: u64) {
    if cfg!(feature = "diagnostics") && n != 0 {
        RO_TAKEN[what].fetch_add(n, Ordering::Relaxed);
    }
}

/// A piece `[at, at + len)` of title memory came down from a copy with
/// `slot`: of a copy that starts in GPU read-only memory, counted by where
/// its bytes lie ([`ro::BACK_IN`]; takes the regions' lock, for the few
/// pieces such copies have).
#[cfg(feature = "diagnostics")]
pub(crate) fn came_down_at(slot: u8, at: u64, len: u64) {
    if slot != Class::GpuReadOnly as u8 || len == 0 {
        return;
    }
    let inside: u64 = parts_where(at, at + len, |c| c == Class::GpuReadOnly).iter().map(|&(from, to)| to - from).sum();
    ro_taken(ro::BACK_IN, inside);
    ro_taken(ro::BACK_OUT, len - inside);
}

/// [`cost_line`]'s part of [`RO_TAKEN`] (taken, as `n`) over `frames`: empty
/// with nothing counted.
#[cfg(any(test, feature = "diagnostics"))]
fn ro_taken_text(n: &[u64; ro::N], frames: f64) -> String {
    if n.iter().all(|&v| v == 0) {
        return String::new();
    }
    let frames = frames.max(1.0);
    // (Bytes in MB, nanoseconds in ms: both a million.)
    let per = |what: usize| n[what] as f64 / 1e6 / frames;
    format!(
        "; GPU read-only memory taken by refreshes, by address (VEXPORT_GPU_READ_ONLY_SEND_CHANGED): into copies with a card \
         side, pages taken before, while on {:.1} MB compared in {:.2} ms, {:.1} MB of it sent up in {:.0} runs ({:.1} MB not \
         sent), while off {:.1} MB taken and sent whole in {:.2} ms; pages never taken {:.1} MB; into copies without a card \
         side {:.1} MB; {:.1} MB of all that into windows, not buffers; of pieces fetched from copies that start in it \
         {:.2} MB lie in it, {:.2} MB in other memory",
        per(ro::COMPARED),
        per(ro::COMPARE_NS),
        per(ro::SENT),
        n[ro::RUNS] as f64 / frames,
        per(ro::COMPARED) - per(ro::SENT),
        per(ro::WHOLE),
        per(ro::WHOLE_NS),
        per(ro::NEVER),
        per(ro::NO_CARD),
        per(ro::IN_WINDOWS),
        per(ro::BACK_IN),
        per(ro::BACK_OUT),
    )
}

/// [`cost_line`]'s part of the guards' time by class (`rows` as counted, over
/// `frames`): empty with none.
#[cfg(any(test, feature = "diagnostics"))]
fn guard_time_text(rows: &[[u64; field::N]; 5], frames: f64) -> String {
    let frames = frames.max(1.0);
    let names = Class::ALL.iter().map(|&c| (c.name(), c as usize)).chain([("in no class", usize::from(NO_CLASS))]);
    let parts: Vec<String> = names
        .filter(|&(_, slot)| rows[slot][field::FAULT_NS] != 0 || rows[slot][field::PROTECT_NS] != 0)
        .map(|(name, slot)| {
            let row = &rows[slot];
            let each = |ns: usize, n: u64| if n == 0 { 0.0 } else { row[ns] as f64 / 1e3 / n as f64 };
            format!(
                "{name} {:.0} faults in {:.2} ms ({:.1} us each), {:.1} MB made read-only in {:.2} ms ({:.1} us a 64 KiB block)",
                row[field::FAULTS] as f64 / frames,
                row[field::FAULT_NS] as f64 / 1e6 / frames,
                each(field::FAULT_NS, row[field::FAULTS]),
                row[field::READ_ONLY] as f64 / 1e6 / frames,
                row[field::PROTECT_NS] as f64 / 1e6 / frames,
                each(field::PROTECT_NS, row[field::READ_ONLY] / 65536),
            )
        })
        .collect();
    if parts.is_empty() {
        return String::new();
    }
    format!(
        "; the guards' time by class, all threads (write faults that opened a block; making blocks read-only): {}",
        parts.join(", ")
    )
}

/// The window's line of the sync cost by class, `frames` the frames since
/// the last one (`crate::host`'s frame-rate line, every 5 s).
#[cfg(feature = "diagnostics")]
pub(crate) fn cost_line(frames: f64) {
    let rows: [[u64; field::N]; 5] = std::array::from_fn(|slot| {
        std::array::from_fn(|what| {
            let counter = &COST[slot].0[what];
            if matches!(what, field::COPIES | field::COPY_BYTES) { counter.load(Ordering::Relaxed) } else { counter.swap(0, Ordering::Relaxed) }
        })
    });
    let gaps: [u64; 4] = std::array::from_fn(|i| WC_GAPS[i].swap(0, Ordering::Relaxed));
    let ranges: [u64; 6] = std::array::from_fn(|i| WC_RANGES[i].swap(0, Ordering::Relaxed));
    let ro: [u64; ro::N] = std::array::from_fn(|i| RO_TAKEN[i].swap(0, Ordering::Relaxed));
    let left: [u64; left::N] = std::array::from_fn(|i| LEFT[i].swap(0, Ordering::Relaxed));
    let in_bar: [u64; bar::N] = std::array::from_fn(|i| {
        if matches!(i, bar::COPIES | bar::BYTES) { BAR[i].load(Ordering::Relaxed) } else { BAR[i].swap(0, Ordering::Relaxed) }
    });
    let kept: [u64; keep::N] = std::array::from_fn(|i| KEEP[i].swap(0, Ordering::Relaxed));
    if let Some(mut line) = cost_text(&rows, &gaps, frames) {
        // Appended after what the line says above.
        line.push_str(&wc_ranges_text(&ranges, frames));
        line.push_str(&fetched_text(&rows, frames));
        line.push_str(&guard_time_text(&rows, frames));
        line.push_str(&ro_taken_text(&ro, frames));
        line.push_str(&cpu_left_text(&left, frames));
        line.push_str(&fine_text(&rows, frames));
        line.push_str(&bar_text(&in_bar, frames));
        line.push_str(&keep_text(&kept, crate::watch::keep::kept_now(), crate::watch::keep::quiet(), frames));
        tracing::info!("{line}");
    }
}

/// [`cost_line`]'s text: `rows` as counted, the rates over `frames`; a
/// class with nothing counted is "none" (about 550 characters with all four
/// busy; the CPU-only class is mostly none). `None` with nothing counted.
///
/// Appended where counted (after the per-class parts, which stay as they
/// were): by class, the write watch's kernel askings and their time, by who
/// asked, and the time merging fetched pieces; and `gaps` ([`WC_GAPS`]),
/// what `VEXPORT_WC_ASK_TIGHT` left out of the askings, or would.
#[cfg(any(test, feature = "diagnostics"))]
fn cost_text(rows: &[[u64; field::N]; 5], gaps: &[u64; 4], frames: f64) -> Option<String> {
    if rows.iter().all(|row| row.iter().all(|&n| n == 0)) {
        return None;
    }
    let frames = frames.max(1.0);
    let one = |name: &str, row: &[u64; field::N]| {
        if row.iter().all(|&n| n == 0) {
            return format!("{name}: none");
        }
        let mb = |what: usize| row[what] as f64 / 1e6 / frames;
        format!(
            "{name}: {} copies {:.0} MB, up {:.1} MB {:.2} ms, {:.0} faults, ro {:.1} MB, ww {:.1} MB, back {:.1}/{:.1} MB {:.0} pieces",
            row[field::COPIES] as i64,
            row[field::COPY_BYTES] as i64 as f64 / 1e6,
            mb(field::REFRESHED),
            row[field::REFRESH_NS] as f64 / 1e6 / frames,
            row[field::FAULTS] as f64 / frames,
            mb(field::READ_ONLY),
            mb(field::WATCH_ASKED),
            mb(field::LANDED),
            mb(field::FETCHED),
            row[field::PIECES] as f64 / frames,
        )
    };
    let mut parts: Vec<String> = Class::ALL.iter().map(|&c| one(c.name(), &rows[c as usize])).collect();
    if rows[usize::from(NO_CLASS)].iter().any(|&n| n != 0) {
        parts.push(one("in no class", &rows[usize::from(NO_CLASS)]));
    }
    let mut text = format!(
        "sync cost by the console's class per frame (memclass.rs; up refreshed, ro made read-only, ww write-watch asked, \
         back landed/fetched): {}",
        parts.join("; ")
    );
    let names = Class::ALL.iter().map(|&c| (c.name(), c as usize)).chain([("in no class", usize::from(NO_CLASS))]);
    let asked: Vec<String> = names
        .filter(|&(_, slot)| rows[slot][field::WATCH_ASKINGS] != 0 || rows[slot][field::BACK_NS] != 0)
        .map(|(name, slot)| {
            let row = &rows[slot];
            let n = |what: usize| row[what] as f64 / frames;
            let own = row[field::WATCH_ASKINGS].saturating_sub(row[field::BY_SUBMISSION] + row[field::BY_FLUSH]);
            format!(
                "{name} {:.0} askings {:.2} ms ({:.0}/{:.0}/{:.0}), merging {:.2} ms",
                n(field::WATCH_ASKINGS),
                n(field::WATCH_NS) / 1e6,
                n(field::BY_SUBMISSION),
                n(field::BY_FLUSH),
                own as f64 / frames,
                n(field::BACK_NS) / 1e6,
            )
        })
        .collect();
    if !asked.is_empty() {
        text.push_str(&format!(
            "; by class, the write watch's kernel askings and their time (by a submission's one asking/a flush's/a range's own) \
             and merging fetched pieces, all threads: {}",
            asked.join(", ")
        ));
    }
    if gaps.iter().any(|&n| n != 0) {
        text.push_str(&format!(
            "; write-combined gaps between a submission's ranges left out of its askings (VEXPORT_WC_ASK_TIGHT): {:.1} MB in \
             {:.1} askings more while on, {:.1} MB in {:.1} more to leave out while off",
            gaps[0] as f64 / 1e6 / frames,
            gaps[1] as f64 / frames,
            gaps[2] as f64 / 1e6 / frames,
            gaps[3] as f64 / frames,
        ));
    }
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::{Class, Regions};

    /// Card first takes a title buffer copy only wholly GPU read-only, left out of the copy-back and compared by
    /// nothing; any other class, or a mixed or unknown range, stays the PC's.
    #[test]
    fn card_first_takes_only_copies_no_cpu_reads() {
        use super::unread_copy;
        assert!(unread_copy(Some(Class::GpuReadOnly), true, false));
        assert!(!unread_copy(Some(Class::GpuReadOnly), false, false));
        assert!(!unread_copy(Some(Class::GpuReadOnly), true, true));
        assert!(!unread_copy(Some(Class::WriteCombined), true, false));
        assert!(!unread_copy(Some(Class::CpuOnly), true, false));
        assert!(!unread_copy(None, true, false));
    }

    /// The protections the title asks for, by class (one session of
    /// 2026-11-29 lists them in the header).
    #[test]
    fn a_protection_and_flags_give_the_class() {
        assert_eq!(Class::of(0x4, 0x21), Class::CpuOnly);
        assert_eq!(Class::of(0x2004, 0x23), Class::Shared);
        assert_eq!(Class::of(0x2404, 0x23), Class::WriteCombined);
        assert_eq!(Class::of(0x2404, 0x283), Class::WriteCombined);
        assert_eq!(Class::of(0x22004, 0x183), Class::Shared);
        assert_eq!(Class::of(0x1004, 0x183), Class::GpuReadOnly);
        assert_eq!(Class::of(0x8004, 0x183), Class::GpuReadOnly);
        assert_eq!(Class::of(0x801, 0x3), Class::GpuReadOnly, "mapped for the GPU, no access");
        // No GPU access but GPU memory by its flags (the 32-bit heap's
        // reservation, 0x1 with flags 7): not CPU-only.
        assert_eq!(Class::of(0x1, 0x7), Class::Shared);
        // Write-combined with the GPU reading only: read-only first.
        assert_eq!(Class::of(0x1404, 0x183), Class::GpuReadOnly);
    }

    /// A block noted inside another takes its part; what reaches past it
    /// keeps its class on both sides, and a whole range has a class only in
    /// one class.
    #[test]
    fn an_inner_block_takes_its_part_of_the_outer() {
        let mut r = Regions::default();
        r.note(0x1000, 0x9000, Class::Shared);
        r.note(0x3000, 0x4000, Class::GpuReadOnly);
        assert_eq!(
            r.parts(0, 0x10000),
            [(0x1000, 0x3000, Class::Shared), (0x3000, 0x4000, Class::GpuReadOnly), (0x4000, 0x9000, Class::Shared)]
        );
        assert_eq!(r.whole(0x1000, 0x3000), Some(Class::Shared));
        assert_eq!(r.whole(0x2000, 0x3800), None, "two classes");
        assert_eq!(r.whole(0x8000, 0xa000), None, "past the end");
        assert_eq!(r.whole(0x500, 0x1500), None, "before the start");
        // The same class noted again over a part: still one class across.
        r.note(0x5000, 0x6000, Class::Shared);
        assert_eq!(r.whole(0x4000, 0x9000), Some(Class::Shared));
        // A part let go: the rest keeps its class.
        r.cut(0x7000, 0x8000);
        assert_eq!(r.whole(0x4000, 0x7000), Some(Class::Shared));
        assert_eq!(r.whole(0x6000, 0x9000), None);
        assert_eq!(r.parts(0x7000, 0x8000), []);
    }

    /// The stretch around an address: its region, or the gap between
    /// regions, before the first and past the last.
    #[test]
    fn around_gives_the_region_or_the_gap() {
        use super::NO_CLASS;
        let mut r = Regions::default();
        assert_eq!(r.around(0x5000), (0, u64::MAX, NO_CLASS), "nothing noted");
        r.note(0x1000, 0x3000, Class::Shared);
        r.note(0x5000, 0x6000, Class::GpuReadOnly);
        assert_eq!(r.around(0x800), (0, 0x1000, NO_CLASS));
        assert_eq!(r.around(0x1000), (0x1000, 0x3000, Class::Shared as u8));
        assert_eq!(r.around(0x2fff), (0x1000, 0x3000, Class::Shared as u8));
        assert_eq!(r.around(0x3000), (0x3000, 0x5000, NO_CLASS));
        assert_eq!(r.around(0x5800), (0x5000, 0x6000, Class::GpuReadOnly as u8));
        assert_eq!(r.around(0x6000), (0x6000, u64::MAX, NO_CLASS));
        assert_eq!(r.around(u64::MAX), (0x6000, u64::MAX, NO_CLASS));
    }

    /// [`super::slot_at`]'s cache follows the regions: a block noted, cut
    /// in two by a release, and let go (far from any memory the other tests
    /// note).
    #[test]
    fn slot_at_follows_changes() {
        use super::{NO_CLASS, freed, slot_at, title_memory_class};
        const AT: usize = 0x7ff1_2340_0000;
        assert_eq!(slot_at(AT as u64 + 0x10), NO_CLASS);
        title_memory_class(AT, 0x40_0000, 0x2404, 0x23, true);
        assert_eq!(slot_at(AT as u64 + 0x10), Class::WriteCombined as u8);
        assert_eq!(slot_at(AT as u64 + 0x3f_ffff), Class::WriteCombined as u8);
        assert_eq!(slot_at(AT as u64 + 0x40_0000), NO_CLASS);
        freed(AT, 0x10_0000);
        assert_eq!(slot_at(AT as u64 + 0x10), NO_CLASS, "let go: the cached stretch is not used");
        assert_eq!(slot_at(AT as u64 + 0x10_0000), Class::WriteCombined as u8);
        freed(AT + 0x10_0000, 0x30_0000);
        assert_eq!(slot_at(AT as u64 + 0x20_0000), NO_CLASS);
    }

    /// The cost line: per frame over the window's frames, copies alive as
    /// they are, memory in no class only when something is counted there,
    /// nothing with nothing counted; and short enough to read.
    #[test]
    fn the_cost_line_reads_per_frame() {
        use super::{cost_text, field};
        let mut rows = [[0u64; field::N]; 5];
        assert_eq!(cost_text(&rows, &[0; 4], 100.0), None);
        let shared = &mut rows[Class::Shared as usize];
        shared[field::COPIES] = 12;
        shared[field::COPY_BYTES] = 345_000_000;
        shared[field::REFRESHED] = 1_200_000_000;
        shared[field::REFRESH_NS] = 250_000_000;
        shared[field::FAULTS] = 4_000;
        shared[field::READ_ONLY] = 50_000_000;
        shared[field::WATCH_ASKED] = 19_000_000_000;
        shared[field::LANDED] = 30_000_000;
        shared[field::FETCHED] = 900_000_000;
        shared[field::PIECES] = 1_500;
        let line = cost_text(&rows, &[0; 4], 100.0).expect("counted");
        assert!(
            line.contains(
                "shared: 12 copies 345 MB, up 12.0 MB 2.50 ms, 40 faults, ro 0.5 MB, ww 190.0 MB, back 0.3/9.0 MB 15 pieces"
            ),
            "{line}"
        );
        assert!(line.contains("): CPU only: none; GPU read-only: none; write-combined: none; shared: 12 copies"), "{line}");
        assert!(!line.contains("in no class"), "{line}");
        rows[usize::from(super::NO_CLASS)][field::FAULTS] = 100;
        let line = cost_text(&rows, &[0; 4], 100.0).expect("counted");
        assert!(line.ends_with("; in no class: 0 copies 0 MB, up 0.0 MB 0.00 ms, 1 faults, ro 0.0 MB, ww 0.0 MB, back 0.0/0.0 MB 0 pieces"), "{line}");
        // Four classes of plausible size, without memory in no class.
        rows[usize::from(super::NO_CLASS)] = [0; field::N];
        for c in Class::ALL {
            rows[c as usize] = rows[Class::Shared as usize];
        }
        let line = cost_text(&rows, &[0; 4], 100.0).expect("counted");
        assert!(line.len() < 600, "{} chars: {line}", line.len());
    }

    /// The askings by class and who asked, the merging time and the gaps
    /// left out come after the per-class parts, which read as before, and
    /// only where something of them was counted.
    #[test]
    fn askings_merging_and_gaps_are_appended() {
        use super::{cost_text, field};
        let mut rows = [[0u64; field::N]; 5];
        let wc = &mut rows[Class::WriteCombined as usize];
        wc[field::WATCH_ASKED] = 170_000_000_000;
        wc[field::WATCH_ASKINGS] = 25_000;
        wc[field::WATCH_NS] = 230_000_000;
        wc[field::BY_SUBMISSION] = 20_000;
        wc[field::BY_FLUSH] = 1_000;
        wc[field::BACK_NS] = 410_000_000;
        let line = cost_text(&rows, &[0; 4], 100.0).expect("counted");
        assert!(
            line.contains("write-combined: 0 copies 0 MB, up 0.0 MB 0.00 ms, 0 faults, ro 0.0 MB, ww 1700.0 MB, back 0.0/0.0 MB 0 pieces;"),
            "{line}"
        );
        assert!(
            line.ends_with(
                "and merging fetched pieces, all threads: write-combined 250 askings 2.30 ms (200/10/40), merging 4.10 ms"
            ),
            "{line}"
        );
        assert!(!line.contains("VEXPORT_WC_ASK_TIGHT"), "{line}");
        let line = cost_text(&rows, &[600_000_000, 4_000, 0, 0], 100.0).expect("counted");
        assert!(
            line.ends_with(
                "(VEXPORT_WC_ASK_TIGHT): 6.0 MB in 40.0 askings more while on, 0.0 MB in 0.0 more to leave out while off"
            ),
            "{line}"
        );
    }

    /// `VEXPORT_WC_ASK_RANGES`'s part of the line: per frame, nothing with
    /// nothing counted.
    #[test]
    fn the_wc_ranges_part_reads_per_frame() {
        use super::wc_ranges_text;
        assert_eq!(wc_ranges_text(&[0; 6], 100.0), "");
        let text = wc_ranges_text(&[4_000, 45_000_000_000, 0, 0, 1_200_000_000, 0], 100.0);
        assert_eq!(
            text,
            "; write-combined copies asked about and refreshed in the ranges they read, not their span (VEXPORT_WC_ASK_RANGES): \
             40 copies a frame, 450.0 MB between their ranges left out of the askings while on, 0 copies 0.0 MB to leave out \
             while off; 12.0 MB of refresh spans not refreshed; 0 ranges refreshed outside the pieces (must be 0)"
        );
    }

    /// What the compare at 4 KiB saved: per frame, only the classes it
    /// compared in, nothing with nothing.
    #[test]
    fn the_fine_compare_part_reads_per_frame() {
        use super::{field, fine_text};
        let mut rows = [[0u64; field::N]; 5];
        assert_eq!(fine_text(&rows, 100.0), "");
        rows[Class::WriteCombined as usize][field::FINE_PAGES] = 160_000;
        rows[Class::WriteCombined as usize][field::FINE_SAVED] = 400_000_000;
        rows[Class::GpuReadOnly as usize][field::FINE_PAGES] = 2_500;
        assert_eq!(
            fine_text(&rows, 100.0),
            format!(
                "; the card's compare at 4 KiB (VEXPORT_CARD_COMPARE_4K), by class: {} 25 pages compared, 0.0 MB not fetched, \
                 {} 1600 pages compared, 4.0 MB not fetched (not fetched: what the compare at 64 KiB would have)",
                Class::GpuReadOnly.name(),
                Class::WriteCombined.name(),
            )
        );
    }

    /// The copies in card memory the CPU maps: alive as they are, the rest per frame; nothing with nothing.
    #[test]
    fn the_copies_in_card_memory_the_cpu_maps_read_per_frame() {
        use super::{bar, bar_text};
        let mut n = [0u64; bar::N];
        assert_eq!(bar_text(&n, 100.0), "");
        n[bar::COPIES] = 120;
        n[bar::BYTES] = 300_000_000;
        n[bar::WRITTEN] = 950_000_000;
        n[bar::RUNS] = 420_000;
        n[bar::UNSENT] = 51_000;
        n[bar::QUEUED] = 2_000_000;
        assert_eq!(
            bar_text(&n, 100.0),
            "; write-combined copies in card memory the CPU maps (VEXPORT_WC_IN_BAR): 120 copies 300 MB, 9.5 MB a frame \
             written straight into them in 4200 runs, 510 ranges a frame not sent on the card, 0.02 MB a frame sent on the \
             card all the same (our own steps' pages)"
        );
    }

    /// The why of what is fetched: per frame, only the classes with
    /// something fetched, nothing with nothing.
    #[test]
    fn the_why_of_the_fetches_reads_per_frame() {
        use super::{field, fetched_text};
        let mut rows = [[0u64; field::N]; 5];
        assert_eq!(fetched_text(&rows, 100.0), "");
        // Fetched pieces' sizes alone say nothing of why.
        rows[Class::Shared as usize][field::FETCHED] = 5;
        assert_eq!(fetched_text(&rows, 100.0), "");
        let wc = &mut rows[Class::WriteCombined as usize];
        wc[field::CAME_DOWN] = 900_000_000;
        wc[field::LOOKED_PAGES] = 200_000;
        wc[field::DIFFER_PAGES] = 25_000;
        wc[field::NOTHING_NEW] = 1_000;
        wc[field::HELD_ALREADY] = 50;
        assert_eq!(
            fetched_text(&rows, 100.0),
            "; what is fetched from copies in the card's memory and why, by class (merged by land.rs): write-combined 9.0 MB \
             came down, 2000 pages of 4 KiB merged, 250 with a byte that differs from the CPU's side (1.0 MB), 10.0 pieces with \
             none, 0.5 whose bytes title memory held already"
        );
    }

    /// The guards' time by class: per frame, the time of one fault and of one
    /// 64 KiB block made read-only; nothing with no time counted.
    #[test]
    fn the_guards_time_reads_per_frame() {
        use super::{field, guard_time_text};
        let mut rows = [[0u64; field::N]; 5];
        assert_eq!(guard_time_text(&rows, 100.0), "");
        // Faults counted without their time (no diagnostics on that path): nothing.
        rows[Class::Shared as usize][field::FAULTS] = 5;
        assert_eq!(guard_time_text(&rows, 100.0), "");
        let ro = &mut rows[Class::GpuReadOnly as usize];
        ro[field::FAULTS] = 10_000;
        ro[field::FAULT_NS] = 80_000_000;
        ro[field::READ_ONLY] = 13_000 * 65536;
        ro[field::PROTECT_NS] = 39_000_000;
        assert_eq!(
            guard_time_text(&rows, 100.0),
            "; the guards' time by class, all threads (write faults that opened a block; making blocks read-only): GPU \
             read-only 100 faults in 0.80 ms (8.0 us each), 8.5 MB made read-only in 0.39 ms (3.0 us a 64 KiB block)"
        );
    }

    /// Blocks wholly in one class, from the stretches: classes that meet are
    /// one, a block partly in another class (or in none) is not one, the
    /// range's ends cut it.
    #[test]
    fn whole_blocks_of_a_class_are_found_by_their_stretches() {
        use super::whole_blocks_of;
        const B: u64 = 0x1_0000;
        let mut r = Regions::default();
        let cpu = Class::CpuOnly as u8;
        // Blocks 2..5 CPU-only in two allocations that meet; 5 half CPU-only,
        // half shared; 8..10 CPU-only again; 12.5..14 CPU-only.
        r.note(2 * B, 4 * B, Class::CpuOnly);
        r.note(4 * B, 5 * B + B / 2, Class::CpuOnly);
        r.note(5 * B + B / 2, 8 * B, Class::Shared);
        r.note(8 * B, 10 * B, Class::CpuOnly);
        r.note(12 * B + B / 2, 14 * B, Class::CpuOnly);
        let of = |first: usize, last: usize| whole_blocks_of(first, last, B as usize, cpu, |at| r.around(at));
        assert_eq!(of(0, 16), [(2, 5), (8, 10), (13, 14)]);
        assert_eq!(of(3, 9), [(3, 5), (8, 9)], "cut to the range");
        assert_eq!(of(5, 8), [], "half a block is not one");
        assert_eq!(of(14, 16), [], "nothing noted there");
        assert_eq!(of(9, 9), [], "an empty range");
        // Another class's blocks the same way.
        let shared = whole_blocks_of(0, 16, B as usize, Class::Shared as u8, |at| r.around(at));
        assert_eq!(shared, [(6, 8)]);
        // Nothing noted at all: one stretch, no block.
        let none = Regions::default();
        assert_eq!(whole_blocks_of(0, 1 << 20, B as usize, cpu, |at| none.around(at)), []);
    }

    /// The part of what `VEXPORT_CPU_ONLY_UNGUARDED` left out: per frame,
    /// nothing with nothing counted.
    #[test]
    fn what_cpu_only_left_out_reads_per_frame() {
        use super::{cpu_left_text, left};
        let mut n = [0u64; left::N];
        assert_eq!(cpu_left_text(&n, 100.0), "");
        n[left::BLOCKS] = 7_000;
        n[left::KERNEL] = 40_960_000;
        n[left::ALIAS_RO] = 300;
        n[left::TAKEN] = 1_000_000;
        n[left::TAKEN_NEW] = 50_000_000;
        n[left::IN_WINDOWS] = 30_000_000;
        assert_eq!(
            cpu_left_text(&n, 100.0),
            "; CPU-only blocks left unguarded and not refreshed (VEXPORT_CPU_ONLY_UNGUARDED): while on 70 blocks of 64 KiB \
             a frame met by askings not guarded nor told written (4.6 MB not refreshed at most), 0.41 MB the write watch \
             found written not refreshed; while off 0 blocks told written and guarded (0.0 MB), 0.00 MB found written \
             by the write watch; 3 CPU-only blocks made read-only as other views of guarded pages (kept); refreshes took \
             0.5 MB of CPU-only memory by address (0.0 MB taken before, 0.5 MB never taken, 0.0 MB of ranges copied \
             whole; 0.3 MB into windows)"
        );
    }

    /// Where GPU read-only faults and re-takes come from, and what keeping blocks open did: per frame; nothing
    /// with nothing counted and none kept.
    #[test]
    fn the_upload_once_part_reads_per_frame() {
        use super::{keep, keep_text};
        let mut n = [0u64; keep::N];
        assert_eq!(keep_text(&n, 0, 8, 100.0), "");
        n[keep::FAULT_NEXT] = 6_000;
        n[keep::FAULT_FEW] = 3_000;
        n[keep::FAULT_LATER] = 1_000;
        n[keep::FAULT_FIRST] = 2_200;
        n[keep::LEFT_RESTING] = 40_000;
        n[keep::LEFT_KEPT] = 0;
        n[keep::RETAKEN] = 2_000_000_000;
        n[keep::COMPARED] = 655_360_000;
        n[keep::COMPARE_NS] = 80_000_000;
        n[keep::SENT] = 30_000_000;
        n[keep::BLOCKS] = 10_000;
        n[keep::CHANGED] = 4_000;
        n[keep::PROMOTED] = 150;
        n[keep::DEMOTED] = 50;
        n[keep::REPROTECTS_AVOIDED] = 5_000;
        n[keep::FAULTS_AVOIDED] = 4_000;
        assert_eq!(
            keep_text(&n, 120, 8, 100.0),
            "; GPU read-only faults by frames since the block's last opening (VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE): 60 within \
             a frame, 30 within 8, 10 later, 22 first; blocks left open at askings 400 resting, 0 kept; \
             20.0 MB taken again of blocks taken earlier in the frame; kept now 120, 1.5 kept 0.5 let go a frame, \
             50.0 re-protections and 40.0 faults avoided (estimated); kept blocks at refresh 6.6 MB compared in 0.80 ms \
             (100 blocks, 40 changed), 0.30 MB sent"
        );
    }

    /// What refreshes took of GPU read-only memory: per frame, with what was
    /// not sent; nothing with nothing counted.
    #[test]
    fn the_read_only_takes_read_per_frame() {
        use super::{ro, ro_taken_text};
        let mut n = [0u64; ro::N];
        assert_eq!(ro_taken_text(&n, 100.0), "");
        n[ro::COMPARED] = 4_000_000_000;
        n[ro::SENT] = 300_000_000;
        n[ro::RUNS] = 90_000;
        n[ro::COMPARE_NS] = 310_000_000;
        n[ro::NEVER] = 50_000_000;
        n[ro::NO_CARD] = 20_000_000;
        n[ro::BACK_IN] = 0;
        n[ro::BACK_OUT] = 310_000_000;
        n[ro::IN_WINDOWS] = 1_000_000_000;
        assert_eq!(
            ro_taken_text(&n, 100.0),
            "; GPU read-only memory taken by refreshes, by address (VEXPORT_GPU_READ_ONLY_SEND_CHANGED): into copies with a card \
             side, pages taken before, while on 40.0 MB compared in 3.10 ms, 3.0 MB of it sent up in 900 runs (37.0 MB not \
             sent), while off 0.0 MB taken and sent whole in 0.00 ms; pages never taken 0.5 MB; into copies without a card \
             side 0.2 MB; 10.0 MB of all that into windows, not buffers; of pieces fetched from copies that start in it \
             0.00 MB lie in it, 3.10 MB in other memory"
        );
    }
}
