//! Where our own allocations come from (`VEXPORT_ALLOC_SITES=1`, off unless set; diagnostics builds, whose
//! allocator counts every block: `crate::copystat`'s `Counting`).
//!
//! The memory line counts our own blocks by size, not by owner. In play-1204-151812 (Series X, an RTX 5070 Ti, a
//! 32 GB PC at 450-850 MB free while driving) they grew from 1,044 to 1,700 MB once the world loaded: 138 MB more
//! under 4 KiB (~200,000 blocks), 133 MB more from 4 to 64 KiB, 51 MB to 1 MiB and 335 MB in 58 more blocks over
//! 1 MiB. This says whose they are: every block of [`WHOLE`] bytes or more, and one in [`SAMPLE`] of the others
//! (counted [`SAMPLE`] times), is noted with the return addresses of the code that asked for it; a block let go is
//! taken off again. The line ([`text`]) names the first frame of each that is none of the allocator's or the
//! standard library's own, by bytes alive.
//!
//! Inside the global allocator nothing here may allocate: the tables are fixed arrays of atomics, the addresses are
//! taken by `RtlCaptureStackBackTrace`, and the setting is read outside it ([`init`]). Blocks noted before the tables
//! filled are counted; those after are not (the line says how many were missed).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Blocks of this many bytes or more are all noted.
const WHOLE: usize = 1 << 20;
/// One in this many smaller blocks is noted, and counted this many times.
const SAMPLE: u64 = 64;
/// Return addresses kept for each site (after the allocator's own frames).
const FRAMES: usize = 12;
/// Return addresses a site is told apart by: enough to reach past the allocator's and the collections' own frames
/// to the code that asked. Keyed on all [`FRAMES`] in play-1204-154121, the sites filled the table at once (9.3
/// million blocks missed).
const KEY_FRAMES: usize = 6;
/// Sites kept apart.
const SITES: usize = 8192;
/// Noted blocks alive at once.
const BLOCKS: usize = 1 << 17;

static ON: AtomicBool = AtomicBool::new(false);

/// A place that asked for blocks: its return addresses (`key` a hash of them, 0: free) and what it holds now.
struct Site {
    key: AtomicU64,
    frames: [AtomicU64; FRAMES],
    bytes: AtomicU64,
    blocks: AtomicU64,
}

static SITE: [Site; SITES] = [const {
    Site {
        key: AtomicU64::new(0),
        frames: [const { AtomicU64::new(0) }; FRAMES],
        bytes: AtomicU64::new(0),
        blocks: AtomicU64::new(0),
    }
}; SITES];

/// Noted blocks: address (0 never used, [`GONE`] let go) and (site << 1 | sampled).
static BLOCK_AT: [AtomicUsize; BLOCKS] = [const { AtomicUsize::new(0) }; BLOCKS];
static BLOCK_SITE: [AtomicU64; BLOCKS] = [const { AtomicU64::new(0) }; BLOCKS];
const GONE: usize = 1;

/// Blocks asked for (to pick the sampled ones), and blocks that found no room in a table.
static ASKED: AtomicU64 = AtomicU64::new(0);
static MISSED: AtomicU64 = AtomicU64::new(0);
static MISSED_SITES: AtomicU64 = AtomicU64::new(0);

/// Reads the setting (outside the allocator: reading it allocates).
pub(crate) fn init() {
    static DONE: std::sync::Once = std::sync::Once::new();
    DONE.call_once(|| {
        if std::env::var_os("VEXPORT_ALLOC_SITES").is_some_and(|v| v == "1") {
            ON.store(true, Relaxed);
        }
    });
}

pub(crate) fn on() -> bool {
    ON.load(Relaxed)
}

/// How a function's address is named for the line (set by the program, which has the symbols).
static DESCRIBE: std::sync::OnceLock<fn(u64) -> String> = std::sync::OnceLock::new();

/// The program's namer of return addresses (`vexport_loader::symbols`). Called at the program's start, so the
/// setting is read then too ([`init`]): blocks made at the start (the 401 MB one of play-1204-154121) are noted.
pub fn set_describer(describe: fn(u64) -> String) {
    let _ = DESCRIBE.set(describe);
    init();
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x
}

/// A block of `size` bytes was made at `at` (from the global allocator).
#[inline]
pub(crate) fn made(at: *mut u8, size: usize) {
    if !ON.load(Relaxed) {
        return;
    }
    let sampled = size < WHOLE;
    if sampled && !ASKED.fetch_add(1, Relaxed).is_multiple_of(SAMPLE) {
        return;
    }
    note(at as usize, size as u64 * if sampled { SAMPLE } else { 1 }, sampled);
}

#[inline(never)]
fn note(at: usize, bytes: u64, sampled: bool) {
    let mut frames = [std::ptr::null_mut::<core::ffi::c_void>(); FRAMES];
    // SAFETY: room for `FRAMES` addresses; the call allocates nothing. (Skips this function and `made`.)
    let got = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(2, FRAMES as u32, frames.as_mut_ptr(), std::ptr::null_mut())
    } as usize;
    let key = frames[..got.min(KEY_FRAMES)].iter().fold(0x9e37_79b9_7f4a_7c15u64, |h, &f| mix(h ^ f as u64)) | 1;
    let Some(site) = site_of(key, &frames[..got]) else {
        MISSED_SITES.fetch_add(1, Relaxed);
        return;
    };
    let mut slot = mix(at as u64) as usize % BLOCKS;
    for _ in 0..64 {
        let there = BLOCK_AT[slot].load(Relaxed);
        if (there == 0 || there == GONE) && BLOCK_AT[slot].compare_exchange(there, at, Relaxed, Relaxed).is_ok() {
            BLOCK_SITE[slot].store(((site as u64) << 1 | sampled as u64) | (bytes << 16), Relaxed);
            SITE[site].bytes.fetch_add(bytes, Relaxed);
            SITE[site].blocks.fetch_add(if sampled { SAMPLE } else { 1 }, Relaxed);
            return;
        }
        slot = (slot + 1) % BLOCKS;
    }
    MISSED.fetch_add(1, Relaxed);
}

/// The site of `key` (made with `frames` if new); `None` with the table full.
fn site_of(key: u64, frames: &[*mut core::ffi::c_void]) -> Option<usize> {
    let mut i = key as usize % SITES;
    for _ in 0..SITES {
        let there = SITE[i].key.load(Relaxed);
        if there == key {
            return Some(i);
        }
        if there == 0 && SITE[i].key.compare_exchange(0, key, Relaxed, Relaxed).is_ok() {
            for (to, &from) in SITE[i].frames.iter().zip(frames) {
                to.store(from as u64, Relaxed);
            }
            return Some(i);
        }
        i = (i + 1) % SITES;
    }
    None
}

/// The block at `at` was let go (from the global allocator).
#[inline]
pub(crate) fn gone(at: *mut u8) {
    if !ON.load(Relaxed) {
        return;
    }
    let at = at as usize;
    let mut slot = mix(at as u64) as usize % BLOCKS;
    for _ in 0..64 {
        let there = BLOCK_AT[slot].load(Relaxed);
        if there == 0 {
            return;
        }
        if there == at && BLOCK_AT[slot].compare_exchange(at, GONE, Relaxed, Relaxed).is_ok() {
            let packed = BLOCK_SITE[slot].load(Relaxed);
            let site = ((packed & 0xffff) >> 1) as usize;
            let sampled = packed & 1 == 1;
            SITE[site].bytes.fetch_sub(packed >> 16, Relaxed);
            SITE[site].blocks.fetch_sub(if sampled { SAMPLE } else { 1 }, Relaxed);
            return;
        }
        slot = (slot + 1) % BLOCKS;
    }
}

/// Whether a frame's name is the allocator's or the standard library's, not the code that wanted the block.
fn plumbing(name: &str) -> bool {
    const OF: [&str; 12] = [
        "alloc::", "core::", "std::", "hashbrown::", "mimalloc", "vexport_gpu::copystat::", "vexport_gpu::allocsites::",
        "__rust", "<alloc::", "<core::", "<std::", "<hashbrown::",
    ];
    OF.iter().any(|p| name.starts_with(p) || name.contains(&format!("> as {p}")[..]))
}

/// The line: the `top` places holding the most, by the first frame that is none of [`plumbing`] (with the one that
/// called it), MB and blocks alive (sampled ones estimated).
pub(crate) fn text(top: usize) -> String {
    let describe = DESCRIBE.get().copied();
    let mut by: std::collections::HashMap<String, (u64, u64)> = std::collections::HashMap::new();
    for site in &SITE {
        if site.key.load(Relaxed) == 0 {
            continue;
        }
        let bytes = site.bytes.load(Relaxed);
        if bytes == 0 || bytes > 1 << 50 {
            continue;
        }
        let frames: Vec<u64> = site.frames.iter().map(|f| f.load(Relaxed)).take_while(|&f| f != 0).collect();
        let names: Vec<String> = match describe {
            Some(describe) => frames.iter().map(|&f| describe(f)).collect(),
            None => frames.iter().map(|f| format!("{f:#x}")).collect(),
        };
        let first = names.iter().position(|n| !plumbing(n)).unwrap_or(0);
        let place = names.get(first..(first + 2).min(names.len())).map(|n| n.join(" < ")).unwrap_or_default();
        let entry = by.entry(place).or_default();
        entry.0 += bytes;
        entry.1 += site.blocks.load(Relaxed);
    }
    let mut rows: Vec<(String, (u64, u64))> = by.into_iter().collect();
    rows.sort_unstable_by(|a, b| b.1.0.cmp(&a.1.0));
    let rows: Vec<String> =
        rows.iter().take(top).map(|(place, (bytes, blocks))| format!("{:.1} MB in {blocks}: {place}", *bytes as f64 / (1 << 20) as f64)).collect();
    format!(
        "our own allocations by where they were asked for (VEXPORT_ALLOC_SITES; blocks of 1 MiB and more all, one in {SAMPLE} \
         of the others; {} missed for want of room for sites, {} for blocks): {}",
        MISSED_SITES.load(Relaxed),
        MISSED.load(Relaxed),
        rows.join("; ")
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn plumbing_is_passed_over() {
        assert!(super::plumbing("alloc::raw_vec::RawVecInner<alloc::alloc::Global>::finish_grow+0x40"));
        assert!(super::plumbing("hashbrown::raw::RawTable<u64>::reserve_rehash+0x12"));
        assert!(!super::plumbing("vexport_gpu::shadow::loose+0x2c"));
    }

    /// Through the process's allocator (`crate::copystat`'s, in diagnostics builds): a block of 2 MiB is counted at
    /// a site while alive and taken off when let go.
    #[test]
    fn a_whole_block_is_counted_while_alive() {
        use std::sync::atomic::Ordering::Relaxed;
        super::ON.store(true, Relaxed);
        let held = || super::SITE.iter().map(|s| s.bytes.load(Relaxed)).filter(|&b| b >= 2 << 20).count();
        let before = held();
        let block = std::hint::black_box(vec![7u8; 2 << 20]);
        assert!(held() > before, "{}", super::text(4));
        assert!(super::text(4).contains("MB in"));
        drop(block);
        assert_eq!(held(), before);
    }
}
