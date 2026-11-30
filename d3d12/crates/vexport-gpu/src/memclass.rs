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
//! | [`Class::CpuOnly`] | the GPU does not map it | the PC's memory alone: no shader can reach it, so nothing of it is copied, watched for the card or landed ([`cpu_only_no_back`]) |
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
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VEXPORT_CPU_ONLY_NO_BACK"))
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

#[cfg(test)]
mod tests {
    use super::{Class, Regions};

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
}
