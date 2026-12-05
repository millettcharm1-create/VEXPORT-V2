//! Re-guarding by runs (`crate::policy::Strategy::ReguardRuns`, `VEXPORT_REGUARD_RUNS=1`; off by default): the
//! refreshes of a flush that will ask the guards about view memory are joined, by the 64 KiB blocks they hold, into
//! runs of touching blocks (or with only blocks known by their bits between them, which the guards pass over), and
//! each run is asked about once (`crate::watch::reguard_run`) by the first of its
//! refreshes to come, before any of them copies; the others wait for it, and then find their ranges known by their
//! bits and take what the journal says (no guard, no change of protection, no note of their own).
//!
//! What it is for (gameplay, 2026-12-01, the preparing line): of the helper threads' 46-62 ms a frame in 16 flushes,
//! 22-37 ms were the ~1,150 refreshes that copy (~57 MB). A 2 KiB copy in guarded view memory is ~6.8 us against
//! ~0.45 us in write-watched memory; the rest is the asking that guards the range again: per refresh a hold of the
//! range, the guards' lock, a claim per block, a `VirtualProtect` per run of blocks (each one a TLB shootdown on
//! every core the process runs on), the other views of its pages, a note in the journal and the bits published.
//! Copies of the title's heaps lie side by side, a block or so each, so a flush's guarded refreshes make runs of
//! many blocks that were changed one refresh at a time, by threads that waited for each other's changes. Synthetic
//! measurements and the line that says where the time goes: `docs/unified_memory.md`.
//!
//! The order is the refresh's own (see `crate::watch::reguard_run`): every block a refresh copies is made
//! read-only, and its note numbered, before the refresh reads it.

use std::sync::OnceLock;

/// The most blocks of a run (4 MiB): one thread guards a run while its other refreshes wait.
const MOST: usize = 64;

/// The 64 KiB block.
const BLOCK: usize = crate::watch::PAGE;

/// A flush's runs of blocks to guard once, and which of them each refresh waits for.
pub(super) struct Runs {
    /// The runs, `[first, last)` blocks, in order and apart.
    runs: Vec<(usize, usize)>,
    /// Each run's asking, done once.
    done: Vec<OnceLock<()>>,
    /// Per refresh (by its place in the flush): the runs `[a, b)` it waits for (none: `a == b`).
    of: Vec<(u32, u32)>,
}

impl Runs {
    /// The runs of refreshes `ranges` (copy, from, to), in the flush's order; `None` if no run would hold two of
    /// them (nothing joined: each asks for itself, as without the strategy).
    pub(super) fn plan(ranges: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) -> Option<Runs> {
        Self::plan_of(
            ranges.len(),
            |i| {
                let (shadow, from, to) = &ranges[i];
                shadow.guarded_part(*from, *to).filter(|&(a, b)| crate::watch::reguard_candidate(a, b))
            },
            |first, last| crate::watch::reguard_gap(first * BLOCK, last * BLOCK),
        )
    }

    /// [`Runs::plan`] of `n` refreshes, `part` saying of each the bytes its asking would guard, if any, and `quiet`
    /// whether blocks `[first, last)` between two of them can be asked about with them for nothing (known view
    /// memory, known by its bits: the guards pass over it).
    fn plan_of(
        n: usize,
        part: impl Fn(usize) -> Option<(usize, usize)>,
        quiet: impl Fn(usize, usize) -> bool,
    ) -> Option<Runs> {
        // (first block, past the last, refresh)
        let mut wants: Vec<(usize, usize, u32)> =
            (0..n).filter_map(|i| part(i).map(|(a, b)| (a / BLOCK, b.div_ceil(BLOCK), i as u32))).collect();
        if wants.len() < 2 {
            return None;
        }
        wants.sort_unstable();
        // Touching or overlapping block ranges are one run, and so are those with only quiet blocks between them
        // (the title writes a few blocks here and there: one asking for them, by one thread, is one hold, one
        // look, one note and one publishing, and changes of protection that do not wait for each other); cut at
        // `MOST` blocks.
        let mut joined: Vec<(usize, usize)> = Vec::new();
        for &(a, b, _) in &wants {
            match joined.last_mut() {
                Some(run) if a <= run.1 || a - run.1 < MOST && quiet(run.1, a) => run.1 = run.1.max(b),
                _ => joined.push((a, b)),
            }
        }
        let runs: Vec<(usize, usize)> =
            joined.into_iter().flat_map(|(a, b)| (a..b).step_by(MOST).map(move |s| (s, (s + MOST).min(b)))).collect();
        // A run that only one refresh wants is left to that refresh's own asking.
        let mut wanted = vec![0u32; runs.len()];
        let mut of = vec![(0u32, 0u32); n];
        for &(a, b, i) in &wants {
            let first = runs.partition_point(|r| r.1 <= a);
            let past = runs.partition_point(|r| r.0 < b);
            wanted[first..past].iter_mut().for_each(|w| *w += 1);
            of[i as usize] = (first as u32, past as u32);
        }
        if wanted.iter().all(|&w| w < 2) {
            return None;
        }
        for span in &mut of {
            // (A refresh over runs of which one is joined waits for them all: they are in order.)
            let (a, b) = (span.0 as usize, span.1 as usize);
            if a < b && wanted[a..b].iter().all(|&w| w < 2) {
                *span = (0, 0);
            }
        }
        let done = runs.iter().map(|_| OnceLock::new()).collect();
        Some(Runs { runs, done, of })
    }

    /// Before refresh `i` asks and copies: its runs are asked about, by this thread or by the one that came first
    /// (waited for). Whether it waited for any.
    pub(super) fn before(&self, i: usize) -> bool {
        let Some(&(a, b)) = self.of.get(i) else {
            return false;
        };
        for k in a as usize..b as usize {
            let (first, last) = self.runs[k];
            // (If the asking panics the run is left as it is, and the next to come asks again.)
            self.done[k].get_or_init(|| {
                #[cfg(test)]
                tests::RUNS_ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::watch::reguard_run(first * BLOCK, last * BLOCK)
            });
        }
        a < b
    }

    /// The runs, and the refreshes joined into them.
    #[cfg(any(test, feature = "diagnostics"))]
    pub(super) fn counts(&self) -> (usize, usize) {
        let mut used = vec![false; self.runs.len()];
        self.of.iter().for_each(|&(a, b)| used[a as usize..b as usize].iter_mut().for_each(|u| *u = true));
        (used.iter().filter(|&&u| u).count(), self.of.iter().filter(|r| r.0 < r.1).count())
    }
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, MOST, Runs};
    use crate::shadow::Shadow;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    /// Runs asked about, since the start.
    pub(super) static RUNS_ASKED: AtomicU64 = AtomicU64::new(0);

    /// View memory of a section of `len` bytes, below 2^40 where the console's addresses are (the journal's region
    /// summary and the bits of view memory hold that space only), told to the runtime as the title's.
    fn view_low(len: usize) -> usize {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFileEx, PAGE_READWRITE};
        static NEXT: AtomicUsize = AtomicUsize::new(0x61_0000_0000);
        for _ in 0..4096 {
            let want = NEXT.fetch_add(len.next_multiple_of(1 << 28), Ordering::Relaxed);
            assert!(want + len <= 1 << 40, "no room below 2^40");
            // SAFETY: a section of our own, mapped at a free address or not at all.
            let at = unsafe {
                let section =
                    CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
                assert!(!section.is_null());
                let at = MapViewOfFileEx(section, FILE_MAP_WRITE, 0, 0, len, want as *const _).Value as usize;
                if at != 0 {
                    crate::title_memory_section(section as usize, len as u64, true);
                    crate::title_memory_remapped(at, len);
                    crate::title_memory_view(at, len, section as usize, 0);
                }
                at
            };
            if at != 0 {
                return at;
            }
        }
        panic!("no free address below 2^40");
    }

    /// A copy's CPU side (never given back, as the copies are not).
    fn memory(len: usize) -> *mut u8 {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a plain allocation.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        at.cast()
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// Prepares as a submission does: one asking for all the ranges (copy, from, len), the refreshes in `flushes`
    /// flushes (`super::super::Batch::flush`, which hands four or more to the helper threads), the asking's end.
    fn submission(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
        let _one = one_at_a_time();
        submission_held(ranges, flushes);
    }

    /// One submission at a time, the other tests' among them: its asking stands for all threads.
    fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
        super::super::refresh_tests::ONE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// [`submission`], [`one_at_a_time`] held by the caller.
    fn submission_held(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
        let asked: Vec<(usize, usize)> = ranges.iter().filter(|r| !r.0.unwatched()).map(|r| (r.1, r.1 + r.2)).collect();
        crate::watch::ask_once(&asked);
        let mut batch = super::super::Batch::default();
        for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
            for (shadow, at, len) in part {
                batch.add(shadow, *at, *len);
            }
            batch.flush();
        }
        crate::watch::ask_once_end();
    }

    /// Whether the copy whose CPU side is `data` holds what title memory holds, all of it.
    fn holds(shadow: &Shadow, data: *mut u8) -> bool {
        let (start, len) = shadow.span();
        // SAFETY: title memory and a copy of the test's own, the copy's length.
        unsafe { std::slice::from_raw_parts(start as *const u8, len as usize) == std::slice::from_raw_parts(data, len as usize) }
    }

    /// `crate::policy::Strategy::ReguardRuns` on, on real guarded view memory, with a thread of "the title's"
    /// writing all over it while the flushes run (each write faults and opens its block, or lands in an open one):
    /// once the writer has stopped, one more submission leaves every copy holding what title memory holds. A write
    /// taken by no refresh and seen by no guard (one between a run's guarding and a refresh's taking, say) would
    /// leave a copy behind, which that last submission would not see either: its blocks would be clean and known
    /// by their bits. Copies lie side by side (a block or so each, over one another in part, none on a block's
    /// line), so the flushes join them into runs; and the runs do form. Whatever `VEXPORT_PORT_GUARD` is (run it
    /// with `VEXPORT_PORT_GUARD=1` too: the helper threads then guard with the lock shared and claims).
    #[test]
    fn refreshes_by_runs_lose_no_write_of_a_concurrent_writer() {
        super::super::REGUARD_RUNS_IN_TEST.set(Some(true));
        const BLOCKS: usize = 48;
        let title = view_low(BLOCKS * BLOCK);
        let mut random = Random(0x9E61_A2D5_0F0F_1234);
        let copies: Vec<(Arc<Shadow>, *mut u8)> = (0..BLOCKS - 2)
            .map(|b| {
                let at = title + b * BLOCK + 1 + random.below(BLOCK / 2);
                let len = BLOCK / 2 + random.below(BLOCK + BLOCK / 2);
                let data = memory(len);
                (Shadow::unbacked(at as u64, data, len as u64, false), data)
            })
            .collect();
        let all: Vec<(Arc<Shadow>, usize, usize)> =
            copies.iter().map(|(s, _)| (s.clone(), s.span().0 as usize, s.span().1 as usize)).collect();
        // Taken once whole: the copies are watched by the guards from now on.
        submission(&all, 1);
        let before = RUNS_ASKED.load(Ordering::Relaxed);
        let stop = Arc::new(AtomicBool::new(false));
        let writes = Arc::new(AtomicU64::new(0));
        for round in 0..24 {
            // (Held for the round, the writer's life among it: the other tests' submissions do not run beside it.)
            let _one = one_at_a_time();
            stop.store(false, Ordering::SeqCst);
            let writer = {
                let (stop, writes) = (stop.clone(), writes.clone());
                let seed = 0xC0FF_EE00 + round as u64;
                std::thread::spawn(move || {
                    let mut random = Random(seed | 1);
                    while !stop.load(Ordering::Relaxed) {
                        // A run of bytes, now and then across a block's line.
                        let at = title + random.below(BLOCKS * BLOCK - 64);
                        for i in 0..1 + random.below(48) {
                            // SAFETY: the test's own title memory.
                            unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
                        }
                        writes.fetch_add(1, Ordering::Relaxed);
                    }
                })
            };
            // Submissions while it writes: all the copies, or most, in one to four flushes; and on until it has
            // written a while.
            let from = writes.load(Ordering::Relaxed);
            let mut made = 0;
            while made < 6 || writes.load(Ordering::Relaxed) < from + 300 {
                made += 1;
                let mut ranges: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
                for (s, at, len) in &all {
                    if random.below(5) == 0 {
                        continue;
                    }
                    // Often the whole copy, else a part of it.
                    let from = if random.below(2) == 0 { 0 } else { random.below(*len) };
                    let n = if random.below(2) == 0 { len - from } else { 1 + random.below(len - from) };
                    ranges.push((s.clone(), at + from, n));
                }
                submission_held(&ranges, 1 + random.below(4));
            }
            stop.store(true, Ordering::SeqCst);
            writer.join().expect("the writer");
            // Quiet: what is taken now is what title memory holds.
            submission_held(&all, 1 + random.below(3));
            for (i, (shadow, data)) in copies.iter().enumerate() {
                assert!(holds(shadow, *data), "round {round}: copy {i} at {:#x} is behind title memory", shadow.span().0);
            }
        }
        super::super::REGUARD_RUNS_IN_TEST.set(None);
        assert!(writes.load(Ordering::Relaxed) > 1000, "the writer hardly wrote");
        assert!(RUNS_ASKED.load(Ordering::Relaxed) > before, "no run was guarded for several refreshes");
    }

    /// View memory below 2^40 of `blocks` 64 KiB views of one section, one to a block, in a placeholder, told
    /// to the runtime as the title's: as the title streams its pages in. A change of protection cannot span two
    /// of them (it fails, and the guards go block by block).
    fn views_of_blocks(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        static NEXT: AtomicUsize = AtomicUsize::new(0x71_0000_0000);
        let len = blocks * BLOCK;
        for _ in 0..4096 {
            let want = NEXT.fetch_add(len.next_multiple_of(1 << 28), Ordering::Relaxed);
            assert!(want + len <= 1 << 40, "no room below 2^40");
            // SAFETY: a placeholder and a section of our own.
            unsafe {
                let at = VirtualAlloc2(
                    GetCurrentProcess(),
                    want as *const _,
                    len,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                ) as usize;
                if at == 0 {
                    continue;
                }
                let section =
                    CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
                assert!(!section.is_null());
                for block in 0..blocks {
                    let to = at + block * BLOCK;
                    if block + 1 < blocks {
                        // (The last block is what is left of the placeholder.)
                        VirtualFree(to as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                    }
                    let view = MapViewOfFile3(
                        section,
                        GetCurrentProcess(),
                        to as *const _,
                        (block * BLOCK) as u64,
                        BLOCK,
                        MEM_REPLACE_PLACEHOLDER,
                        PAGE_READWRITE,
                        std::ptr::null_mut(),
                        0,
                    );
                    assert_eq!(view.Value as usize, to);
                    crate::title_memory_remapped(to, BLOCK);
                }
                return at;
            }
        }
        panic!("no free address below 2^40");
    }

    /// How the title memory of [`a_frame_of_copying_refreshes_by_runs_and_not`] lies.
    #[derive(Clone, Copy, Debug)]
    enum Layout {
        /// One view; a copy a block, side by side, and every one written each frame (a ring of dynamic buffers).
        Ring,
        /// One view three times as long, a copy a block over all of it, a third of the blocks written each frame,
        /// at random: as many copy, twice as many find nothing new, and runs join only blocks that happen to touch.
        Islands,
        /// As `Ring`, but a view to a block ([`views_of_blocks`]).
        BlockViews,
    }

    /// A frame's refreshes that copy as the gameplay of 2026-12-01 had them: ~1,150 in 16 flushes, ~57 MB, all in
    /// guarded view memory (each written block written once by "the title" before the frame, so its refresh copies
    /// and guards again), with `crate::policy::Strategy::ReguardRuns` off and on by turns of a frame, in the three
    /// [`Layout`]s. The PC is otherwise idle here: the address space's lock and the TLB shootdowns of each change of
    /// protection cost less than among the title's threads. Release, by name: `cargo test --release -p vexport-gpu
    /// --lib frame_of_copying_refreshes -- --ignored --nocapture` (with `--features diagnostics`, also where the
    /// time went; with `VEXPORT_PORT_GUARD=1` as the launcher has it).
    #[test]
    #[ignore = "synthetic release benchmark; run with --release --ignored --nocapture"]
    fn a_frame_of_copying_refreshes_by_runs_and_not() {
        const WRITTEN: usize = 1150;
        const FLUSHES: usize = 16;
        const FRAMES: usize = 24;
        for layout in [Layout::Ring, Layout::Islands, Layout::BlockViews] {
            let blocks = if matches!(layout, Layout::Islands) { 3 * WRITTEN } else { WRITTEN };
            let title = match layout {
                Layout::BlockViews => views_of_blocks(blocks + 1),
                _ => view_low((blocks + 1) * BLOCK),
            };
            let mut random = Random(0x1150_0016_0057_0001);
            let copies: Vec<(Arc<Shadow>, usize, usize)> = (0..blocks)
                .map(|i| {
                    // ~50 KB each, inside its block (57 MB for the written ones).
                    let at = title + i * BLOCK + 64 + random.below(8 << 10);
                    let len = (44 << 10) + random.below(12 << 10);
                    (Shadow::unbacked(at as u64, memory(len), len as u64, false), at, len)
                })
                .collect();
            submission(&copies, FLUSHES);
            let mut took = [Vec::new(), Vec::new()];
            let mut order: Vec<usize> = (0..blocks).collect();
            for frame in 0..FRAMES {
                let on = frame % 2 == 1;
                super::super::REGUARD_RUNS_IN_TEST.set(Some(on));
                // Which are written: all, or a third at random.
                for i in (1..order.len()).rev() {
                    order.swap(i, random.below(i + 1));
                }
                for &i in order.iter().take(WRITTEN) {
                    // SAFETY: the test's own title memory (faults, and opens the block).
                    unsafe { ((copies[i].1 + 16) as *mut u8).write_volatile(frame as u8) };
                }
                #[cfg(feature = "diagnostics")]
                {
                    let _ = super::super::wide_parts_line(1.0, 0.0);
                    for n in &super::super::WIDE_FLUSH {
                        n.store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                let started = std::time::Instant::now();
                submission(&copies, FLUSHES);
                let ms = started.elapsed().as_secs_f64() * 1e3;
                #[cfg(feature = "diagnostics")]
                if frame >= FRAMES - 2 {
                    use std::sync::atomic::Ordering::Relaxed;
                    let copying = super::super::WIDE_FLUSH[5].load(Relaxed) as f64;
                    let threads = super::super::WIDE_FLUSH[2].load(Relaxed) as f64 / 1e6;
                    println!(
                        "{layout:?}, runs {on}: {ms:.2} ms; threads' time {threads:.2} ms, copying {:.2} ms; {}",
                        copying / 1e6,
                        super::super::wide_parts_line(1.0, copying)
                    );
                }
                if frame >= 2 {
                    took[usize::from(on)].push(ms);
                }
            }
            super::super::REGUARD_RUNS_IN_TEST.set(None);
            let median = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let (off, on) = (median(&mut took[0]), median(&mut took[1]));
            println!(
                "{layout:?}: a frame's {} refreshes, {WRITTEN} of them copying, in {FLUSHES} flushes: \
                 VEXPORT_REGUARD_RUNS off {off:.2} ms, on {on:.2} ms (medians of {} frames each)",
                copies.len(),
                took[0].len()
            );
        }
    }

    /// Touching block ranges are one run, cut at `MOST`; a run only one refresh wants is left out, and each refresh
    /// waits for the runs that hold its blocks.
    #[test]
    fn runs_join_touching_blocks() {
        let at = 0x40_0000_0000usize;
        let parts: Vec<Option<(usize, usize)>> = vec![
            Some((at + 100, at + 2 * BLOCK)),                 // blocks 0..2
            Some((at + 2 * BLOCK + 5, at + 3 * BLOCK)),       // 2..3: touches
            None,                                             // not guarded
            Some((at + 10 * BLOCK, at + 10 * BLOCK + 8)),     // 10..11 alone
            Some((at + BLOCK, at + BLOCK + 1)),               // 1..2: inside the first
            Some((at + 20 * BLOCK, at + (21 + MOST) * BLOCK)), // 20..85: cut
            Some((at + 84 * BLOCK, at + 85 * BLOCK)),         // in the second piece
        ];
        let runs = Runs::plan_of(parts.len(), |i| parts[i], |_, _| false).expect("runs");
        let b = at / BLOCK;
        assert_eq!(runs.runs, vec![(b, b + 3), (b + 10, b + 11), (b + 20, b + 20 + MOST), (b + 20 + MOST, b + 21 + MOST)]);
        assert_eq!(runs.of, vec![(0, 1), (0, 1), (0, 0), (0, 0), (0, 1), (2, 4), (3, 4)]);
        assert_eq!(runs.counts(), (3, 5));
        // Nothing joined: none.
        let alone = [Some((at, at + 8)), Some((at + 5 * BLOCK, at + 5 * BLOCK + 8)), None];
        assert!(Runs::plan_of(alone.len(), |i| alone[i], |_, _| false).is_none());
        // With quiet blocks between them they are one run; with others between them not.
        let runs = Runs::plan_of(alone.len(), |i| alone[i], |first, last| (first, last) == (b + 1, b + 5)).expect("joined");
        assert_eq!((runs.runs.clone(), runs.of.clone()), (vec![(b, b + 6)], vec![(0, 1), (0, 1), (0, 0)]));
        assert!(Runs::plan_of(alone.len(), |i| alone[i], |first, _| first != b + 1).is_none());
    }
}
