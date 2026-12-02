//! A submission's one asking of the write watch made beside its refreshes (`crate::policy::Strategy::AskBeside`,
//! `VEXPORT_ASK_BESIDE`; off by default, not measured yet).
//!
//! A submission asks the kernel once, before its first refresh, which pages of everything its lists refresh were
//! written ([`super::ask_once`]). Measured in gameplay (Series X profile, RTX 5070 Ti, 2026-12-01) that was 3.6 to
//! 3.8 ms a frame of the submitting thread, which bounds the frame: ~0.7 ms finding what to ask (`crate::host`,
//! the spans of the copies its lists refresh), the rest in [`super::ask_once`], most of that in the kernel
//! (~270-330 kernel askings a frame over 1.0-1.9 GB, 2.2-3.4 ms of all threads, fitted at ~1.9 us an asking,
//! ~0.94 us a MB asked about and ~0.24 us a 4 KiB page found written). The frame line of title memory now says
//! where its time goes, part by part ([`super::once_text`]).
//!
//! What does not cut it, measured on this machine (a 16-thread desktop, release, write-watched memory of 1 GiB
//! asked in 256 askings): the kernel's askings split over threads. They are made one at a time all the same, and
//! with pages to reset (each needs the other processors' translations flushed) two to eight threads took about
//! twice as long as one (0.84 ms with 3,000 pages found; 1.7 to 2.2 ms on several threads). Asking without the reset
//! costs the same walk (0.64 against 0.68 ms with nothing found). Asking early, between submissions, was tried
//! before (`VEXPORT_ASK_EARLY`, off): the submissions' own askings were no cheaper, as the cost is the bytes asked
//! about, which each submission still asks.
//!
//! What can be cut is the time the submitting thread waits for the kernel. The asking is needed by the refreshes,
//! each for its own range, and they run on the helper threads ([`crate::shadow::wide_each`]) after it. With the
//! strategy the submitting thread finds what to ask as before, holds every range it will ask about
//! ([`super::AskingMany`], so no other thread asks about any of them meanwhile), lets the asking stand with none of
//! it answered yet, and hands the kernel askings to a thread of its own ([`ask`]) in [`pieces`] pieces, in address
//! order. Each piece is asked and noted in the journal under a number of its own, its ranges added to those the
//! asking stands for, and then let go. The submitting thread goes on meanwhile to the stale check and its
//! refreshes; a refresh whose range is in a piece not answered yet waits for that piece, not for all of them, and
//! the others copy meanwhile.
//!
//! Why nothing is missed, piece by piece:
//!
//! - Every page the title wrote before the submission is found: the kernel is asked about every range after the
//!   submission began, as before (only on another thread), and the ranges are held from before any of their kernel
//!   askings until their answers are noted.
//! - Nothing answers from a piece before it is noted: the journal answers a range from the standing asking only
//!   where one of its asked ranges holds it ([`super::Ahead`]), and a piece's ranges are added with its notes, under
//!   the journal held alone. Until then [`super::writes`] waits at the range's hold and then answers from the
//!   journal; [`super::asked`] waits for the piece ([`wait_for`]) rather than say "would have to ask" (which the
//!   stale check took as stale); [`super::nothing_new`] says it does not know, and the refresh asks in full.
//! - Each piece's number is taken after its kernel askings, its ranges held since before them, so no other
//!   thread's taking of those pages comes between the answer and the number (what [`super::ask_rest`]'s number of
//!   its own is for). The standing number only goes up (the largest of the pieces').
//! - What ends the standing asking or adds to it waits for all of it ([`wait_all`]): [`super::ask_once_end`] (a
//!   piece noted after it would make an asking stand again), [`super::wrote`], and the next [`super::ask_once`].
//!   The submission's lists go to the card after its last flush and [`super::ask_once_end`], so after every piece.
//!
//! A flush hands its refreshes to the threads in the order of their addresses while pieces are pending
//! (`crate::host`'s `refresh_spans`), as the pieces are answered: in the order the lists named them, the threads
//! each waited for a piece answered late while copies of pieces answered early waited behind them (in the
//! benchmark below that left 50 us of 1,200 saved, in address order 190).
//!
//! What it costs: the same kernel askings, on another thread, a little slower with the refreshing threads running
//! beside them (each page reset flushes their processors' translations too: 0.60 against 0.49 ms in the benchmark);
//! the pieces' journal takings (one each); a thread that waits for work. Where it pays: the asking runs beside the
//! refreshes' copying rather than before it, so it pays as much as the refreshes copy, up to the asking's time. The
//! benchmark (`ask_beside_benchmark`, below; release, a 16-thread desktop, 5 refreshing threads) measures a
//! synthetic submission both ways: with ~3,100 pages found and ~2.4 MB copied, 1.10-1.26 ms asked before the
//! refreshes against 0.90-1.09 ms beside them (14-18% less); with ~700 pages found and little to copy, no change
//! (-50 to +40 us).

use super::{AskingMany, groups_of, once, once_add, once_clock, once_count, pieces_of};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// Whether the strategy is on now (asked at each asking: `VEXPORT_AB` switches it by turns).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = ON_IN_TEST.get() {
        return on;
    }
    crate::policy::on(crate::policy::Strategy::AskBeside)
}

#[cfg(test)]
thread_local! {
    /// [`on`], for the askings this thread makes (`None`: the policy's).
    pub(crate) static ON_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Into how many pieces an asking is cut (`VEXPORT_ASK_BESIDE_PIECES`, 8 unless given, 1 to 64): more let the
/// refreshes begin sooner, each costs a taking of the journal alone.
fn pieces() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VEXPORT_ASK_BESIDE_PIECES").ok().and_then(|v| v.trim().parse().ok()).map_or(8, |n: usize| n.clamp(1, 64))
    })
}

/// The page ranges of the pieces not answered yet, and the word that one was.
static PENDING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());
/// How many [`PENDING`] holds: a load, where nothing is pending.
static PENDING_N: AtomicUsize = AtomicUsize::new(0);
/// One asking is set up at a time, after the one before is answered.
static SETUP: Mutex<()> = Mutex::new(());

/// A piece of an asking: its groups (`[from, to)` of the asking's groups) and the ranges held for it.
struct Piece {
    groups: std::ops::Range<usize>,
    held: AskingMany,
}

/// An asking handed over: its pieces of memory (page ranges, in order), their groups ([`super::runs_of`]), the
/// pieces, and the way its answers are noted (renderer port #7, as on the thread that asked).
struct Job {
    pieces: Vec<(usize, usize)>,
    groups: Vec<[usize; 4]>,
    parts: Vec<Piece>,
    port7: bool,
}

/// The asking handed to the thread beside, if it has not taken it yet.
static JOB: (Mutex<Option<Job>>, Condvar) = (Mutex::new(None), Condvar::new());

/// [`super::ask_once`]'s asking of `ranges`, made beside: held, standing, and handed over; `false` (nothing done)
/// if there are too few pieces to ask together, which [`super::ask_once`] then asks as before.
pub(crate) fn ask(ranges: &[(usize, usize)]) -> bool {
    let planning = once_clock();
    let pieces = pieces_of(ranges);
    if pieces.len() < 2 {
        once_add(once::PLAN, planning);
        once_count(once::B_HERE, 1);
        return false;
    }
    let groups = groups_of(&pieces);
    let clusters = clusters(&groups);
    let cuts = cut(&clusters, self::pieces());
    once_add(once::PLAN, planning);
    let _one = SETUP.lock().unwrap_or_else(|e| e.into_inner());
    // (Another thread's asking beside, in tests: answered first.)
    wait_all();
    let holding = once_clock();
    let mut held = AskingMany::hold(groups.iter().map(|g| (g[2], g[3])).collect());
    once_add(once::HOLD, holding);
    // Held as the clusters are (joined as `AskingMany` joins); cut into the pieces' holds.
    let all = std::mem::take(&mut held.0);
    drop(held);
    let parts: Vec<Piece> = if all.len() == clusters.len() {
        cuts.iter()
            .map(|c| Piece {
                groups: clusters[c.start].0.start..clusters[c.end - 1].0.end,
                held: AskingMany(all[c.clone()].to_vec()),
            })
            .collect()
    } else {
        // (Not as expected: one piece, held whole.)
        vec![Piece { groups: 0..groups.len(), held: AskingMany(all) }]
    };
    {
        let mut pending = PENDING.0.lock().unwrap_or_else(|e| e.into_inner());
        pending.extend(parts.iter().flat_map(|p| p.held.0.iter().copied()));
        PENDING_N.store(pending.len(), Ordering::Release);
    }
    {
        // It stands from now on, answering nothing until its pieces are noted.
        let mut j = super::journal_mut();
        j.kept = true;
        j.ahead = super::Ahead::of(Vec::new());
    }
    once_count(once::B_ASKINGS, 1);
    once_count(once::B_PIECES, parts.len() as u64);
    let job = Job { pieces, groups, parts, port7: super::port_journal() };
    let mut slot = JOB.0.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_some() || !started() {
        // (No thread beside: answered here.)
        drop(slot);
        run(job);
        return true;
    }
    *slot = Some(job);
    drop(slot);
    JOB.1.notify_one();
    true
}

/// The thread beside, started once; whether it runs.
fn started() -> bool {
    static STARTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STARTED.get_or_init(|| {
        std::thread::Builder::new()
            .name("vexport-ask-beside".into())
            .spawn(|| {
                crate::cores::keep_helper_on_fast_cores("vexport-ask-beside");
                // (`VEXPORT_HELPER_PRIORITY`: the submitting thread waits for its answers.)
                let mut priority = crate::cores::Priority::new();
                loop {
                    let job = {
                        let mut slot = JOB.0.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = slot.take() {
                                break job;
                            }
                            slot = JOB.1.wait(slot).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    priority.keep();
                    run(job);
                }
            })
            .is_ok()
    })
}

/// Asks the kernel about `job`'s pieces one after the other, each noted and let go when answered.
fn run(job: Job) {
    let _span = crate::timeline::span("asking the write watch beside the submission");
    #[cfg(feature = "diagnostics")]
    let (_who, _beside, busy) = (
        super::Asker::set(crate::memclass::asker::SUBMISSION),
        Beside::set(),
        std::time::Instant::now(),
    );
    let final_part = job.parts.len().saturating_sub(1);
    for (n, part) in job.parts.into_iter().enumerate() {
        // Taken from those pending when this ends, however it ends.
        let done = Done(part.held.0.clone());
        let (mut asked, mut written): (Vec<(usize, usize)>, Vec<(usize, u16)>) = (Vec::new(), Vec::new());
        for g in &job.groups[part.groups.clone()] {
            super::ask_run(&job.pieces[g[0]..g[1]], &mut asked, &mut written);
        }
        // What the runs left (a piece alone, or one of a run the kernel refused whole): asked alone, as
        // [`super::ask_rest`] does; what is not write-watched is left to `writes`.
        for g in &job.groups[part.groups.clone()] {
            for &(first, last) in &job.pieces[g[0]..g[1]] {
                if !asked.iter().any(|&(a, b)| a <= first && last <= b)
                    && let Some(pages) = super::kernel_written(first, last)
                {
                    written.extend(pages);
                    asked.push((first, last));
                }
            }
        }
        super::note_hot(&written);
        // Noted, and its ranges added to those the asking stands for, before its ranges are let go.
        let note = |j: &mut super::Journal, now: u64| {
            for &(first, last) in &asked {
                j.ahead.add(first, last);
            }
            j.ahead_asked = j.ahead_asked.max(now);
            if n == final_part && j.ahead.is_empty() {
                // Nothing of it could be asked: none stands (as `ask_rest` leaves it).
                j.kept = false;
            }
        };
        if job.port7 {
            let now = super::note_shared(&written);
            note(&mut *super::journal_mut(), now);
        } else {
            let mut j = super::journal_mut();
            let now = super::next_asking();
            for &(page, parts) in &written {
                j.notes.note(page, parts, now);
            }
            note(&mut *j, now);
        }
        drop(part.held);
        drop(done);
    }
    #[cfg(feature = "diagnostics")]
    once_count(once::B_BUSY, busy.elapsed().as_nanos() as u64);
}

/// The ranges of a piece, taken from [`PENDING`] when dropped.
struct Done(Vec<(usize, usize)>);

impl Drop for Done {
    fn drop(&mut self) {
        let mut pending = PENDING.0.lock().unwrap_or_else(|e| e.into_inner());
        for r in &self.0 {
            if let Some(i) = pending.iter().position(|p| p == r) {
                pending.swap_remove(i);
            }
        }
        PENDING_N.store(pending.len(), Ordering::Release);
        drop(pending);
        PENDING.1.notify_all();
    }
}

/// [`super::BESIDE_THREAD`] set while it lives.
#[cfg(feature = "diagnostics")]
struct Beside;

#[cfg(feature = "diagnostics")]
impl Beside {
    fn set() -> Beside {
        let _ = super::BESIDE_THREAD.try_with(|b| b.set(true));
        Beside
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Beside {
    fn drop(&mut self) {
        let _ = super::BESIDE_THREAD.try_with(|b| b.set(false));
    }
}

/// Whether some piece handed over is not answered yet (a load).
pub(crate) fn pending() -> bool {
    PENDING_N.load(Ordering::Acquire) != 0
}

/// Waits until no piece not answered yet meets pages `[first, last)`.
pub(crate) fn wait_for(first: usize, last: usize) {
    wait_while(|pending| pending.iter().any(|&(a, b)| a < last && first < b), false);
}

/// Waits until every piece handed over is answered.
pub(crate) fn wait_all() {
    wait_while(|pending| !pending.is_empty(), true);
}

fn wait_while(mut waiting: impl FnMut(&[(usize, usize)]) -> bool, all: bool) {
    if PENDING_N.load(Ordering::Acquire) == 0 {
        return;
    }
    let began = std::time::Instant::now();
    let mut pending = PENDING.0.lock().unwrap_or_else(|e| e.into_inner());
    if !waiting(pending.as_slice()) {
        return;
    }
    while waiting(pending.as_slice()) {
        pending = PENDING.1.wait(pending).unwrap_or_else(|e| e.into_inner());
    }
    drop(pending);
    let ns = began.elapsed().as_nanos() as u64;
    once_count(once::B_WAITS, 1);
    once_count(once::B_WAITED, ns);
    if all {
        once_count(once::B_WAITED_ALL, ns);
    }
}

/// The groups of an asking (in order, apart) as the ranges [`AskingMany`] holds them: those that meet or touch
/// are one. Each: its groups `[from, to)` and pages `[first, last)`. ([`super::runs_of`] makes groups that neither
/// meet nor touch unless one reached its most pages.)
fn clusters(groups: &[[usize; 4]]) -> Vec<(std::ops::Range<usize>, (usize, usize))> {
    let mut clusters: Vec<(std::ops::Range<usize>, (usize, usize))> = Vec::new();
    for (i, g) in groups.iter().enumerate() {
        match clusters.last_mut() {
            Some((at, pages)) if g[2] <= pages.1 => {
                at.end = i + 1;
                pages.1 = pages.1.max(g[3]);
            }
            _ => clusters.push((i..i + 1, (g[2], g[3]))),
        }
    }
    clusters
}

/// `clusters` cut into at most `parts` pieces of about as many pages each, in order: the clusters `[from, to)` of
/// each, none empty.
fn cut(clusters: &[(std::ops::Range<usize>, (usize, usize))], parts: usize) -> Vec<std::ops::Range<usize>> {
    let total: usize = clusters.iter().map(|c| c.1.1 - c.1.0).sum();
    let parts = parts.clamp(1, clusters.len().max(1));
    let mut cuts = Vec::with_capacity(parts);
    let (mut from, mut so_far) = (0, 0);
    for (i, c) in clusters.iter().enumerate() {
        let size = c.1.1 - c.1.0;
        // A cluster whose middle lies past the share of the pieces so far begins the next.
        if i > from && (2 * so_far + size) * parts >= 2 * total * (cuts.len() + 1) && cuts.len() + 1 < parts {
            cuts.push(from..i);
            from = i;
        }
        so_far += size;
    }
    if from < clusters.len() {
        cuts.push(from..clusters.len());
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::super::{PAGE, ask_once, ask_once_end, asked, writes, wrote};
    use super::*;
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Bytes of the pages `[first, last)`.
    fn bytes(first: usize, last: usize) -> usize {
        (last - first) * PAGE
    }

    fn rng(seed: &mut u64, n: usize) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize % n.max(1)
    }

    /// Write-watched memory of our own, freed when dropped.
    struct Watched(usize, usize);

    impl Watched {
        fn new(len: usize) -> Watched {
            // SAFETY: a fresh reservation, freed in `drop`.
            let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
            assert!(at != 0 && at.is_multiple_of(PAGE));
            Watched(at, len)
        }
    }

    impl Drop for Watched {
        fn drop(&mut self) {
            // SAFETY: the reservation made in `new`.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// Clusters join the groups that meet or touch, and the pieces cut them in order, each cluster in one piece,
    /// none empty, about as many pages each.
    #[test]
    fn an_asking_is_cut_into_pieces_of_about_as_many_pages() {
        let groups = [[0, 1, 0, 4], [1, 3, 10, 20], [3, 4, 20, 24], [4, 5, 30, 31], [5, 6, 40, 80]];
        let c = clusters(&groups);
        assert_eq!(c, vec![(0..1, (0, 4)), (1..3, (10, 24)), (3..4, (30, 31)), (4..5, (40, 80))]);
        assert_eq!(cut(&c, 1), vec![0..4]);
        // (At most a piece a cluster.)
        assert_eq!(cut(&c, 64), vec![0..2, 2..3, 3..4]);
        // 4 + 14 + 1 + 40 pages: the last cluster is more than half, a piece of its own.
        assert_eq!(cut(&c, 2), vec![0..3, 3..4]);
        assert_eq!(cut(&c, 3), vec![0..3, 3..4]);
        assert!(cut(&[], 8).is_empty());
        let mut seed = 5;
        for _ in 0..300 {
            let mut at = 0;
            let groups: Vec<[usize; 4]> = (0..1 + rng(&mut seed, 40))
                .map(|i| {
                    at += rng(&mut seed, 3);
                    let g = [i, i + 1, at, at + 1 + rng(&mut seed, 50)];
                    at = g[3];
                    g
                })
                .collect();
            let c = clusters(&groups);
            let parts = 1 + rng(&mut seed, 12);
            let cuts = cut(&c, parts);
            assert!(!cuts.is_empty() && cuts.len() <= parts);
            assert_eq!(cuts.first().unwrap().start, 0);
            assert_eq!(cuts.last().unwrap().end, c.len());
            assert!(cuts.windows(2).all(|w| w[0].end == w[1].start));
            assert!(cuts.iter().all(|r| r.start < r.end));
            // The clusters hold every group, apart and not touching.
            assert_eq!(c.iter().map(|c| c.0.len()).sum::<usize>(), groups.len());
            assert!(c.windows(2).all(|w| w[0].1.1 < w[1].1.0));
            let total: usize = c.iter().map(|c| bytes(c.1.0, c.1.1)).sum();
            let biggest = c.iter().map(|c| bytes(c.1.0, c.1.1)).max().unwrap();
            for r in &cuts {
                // No piece holds much more than its share and one cluster.
                let piece: usize = c[r.clone()].iter().map(|c| bytes(c.1.0, c.1.1)).sum();
                assert!(piece <= total / cuts.len() + biggest + PAGE, "{piece} of {total} in {}", cuts.len());
            }
        }
    }

    /// Pages written before a submission's asking made beside are found by every look at their ranges after it,
    /// at once or waiting for their piece, with numbers after the last taking; ours told meanwhile are too; it
    /// stands no more once ended; other threads asking about the same pages meanwhile lose nothing either.
    #[test]
    fn no_write_is_lost_with_the_asking_beside() {
        const COPIES: usize = 24;
        const COPY: usize = 6;
        const PAGES: usize = COPIES * (COPY + 2);
        let memory = Watched::new(PAGES * PAGE);
        let at = memory.0;
        // Each copy: `COPY` pages, a gap of two pages after it.
        let copy = |c: usize| (at + c * (COPY + 2) * PAGE, at + (c * (COPY + 2) + COPY) * PAGE);
        let ranges: Vec<(usize, usize)> = (0..COPIES).map(copy).collect();
        std::thread::scope(|s| {
            // Others asking about the same memory meanwhile, and writing it.
            for t in 0..3 {
                s.spawn(move || {
                    let mut seed = 77 + t as u64;
                    let mut last = vec![0u64; PAGES];
                    for _ in 0..1500 {
                        let page = rng(&mut seed, PAGES);
                        let to = (page + 1 + rng(&mut seed, 6)).min(PAGES);
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + page * PAGE + 64 + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + page * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        last[page..to].iter_mut().for_each(|l| *l = now);
                    }
                });
            }
            // The submission, with the strategy on.
            s.spawn(|| {
                ON_IN_TEST.set(Some(true));
                let mut seed = 3;
                let mut last = vec![0u64; PAGES];
                for round in 0..300u64 {
                    let _one = super::super::ONE_SUBMISSION.lock().unwrap_or_else(|e| e.into_inner());
                    let before: Vec<usize> = (0..1 + rng(&mut seed, 6)).map(|_| rng(&mut seed, PAGES)).collect();
                    for &p in &before {
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + p * PAGE + 8 * rng(&mut seed, 500)) as *mut u64).write_volatile(round) };
                    }
                    ask_once(&ranges);
                    // Some of it read at once, from other threads, in any order.
                    let looked: Vec<(usize, u64)> = std::thread::scope(|r| {
                        let all: Vec<_> = (0..3)
                            .map(|k| {
                                let ranges = &ranges;
                                let before = &before;
                                r.spawn(move || {
                                    let mut seen = Vec::new();
                                    for c in (k..COPIES).step_by(3).rev() {
                                        let (from, to) = ranges[c];
                                        let (now, written) = writes(from, to, false).expect("write-watched");
                                        for &p in before.iter().filter(|&&p| (from..to).contains(&(at + p * PAGE))) {
                                            let number = written.iter().find(|w| w.0 == at / PAGE + p).map_or(0, |w| w.1);
                                            seen.push((p, number));
                                            assert!(number <= now);
                                        }
                                    }
                                    seen
                                })
                            })
                            .collect();
                        all.into_iter().flat_map(|h| h.join().unwrap()).collect()
                    });
                    for (p, number) in looked {
                        assert!(number > last[p], "round {round}, page {p}: {number} is not after {}", last[p]);
                    }
                    // Ours, told while it stands.
                    let told = rng(&mut seed, COPIES);
                    let (from, _) = copy(told);
                    // SAFETY: committed memory of ours.
                    unsafe { ((from + 128) as *mut u64).write_volatile(round) };
                    wrote(from + 128, 8);
                    let (now, written) = writes(from, from + PAGE, false).expect("write-watched");
                    let number = written.iter().find(|w| w.0 == from / PAGE).map_or(0, |w| w.1);
                    assert!(number > last[(from - at) / PAGE], "round {round}: our own write is not after the copy");
                    for &(from, to) in &ranges {
                        let (now, _) = writes(from, to, false).expect("write-watched");
                        last[(from - at) / PAGE..(to - at) / PAGE].iter_mut().for_each(|l| *l = now);
                    }
                    let _ = now;
                    ask_once_end();
                    // (Other tests' askings may stand meanwhile: none of them holds these ranges.)
                    assert!(asked(ranges[0].0, ranges[0].1).is_none(), "round {round}: the asking stands after its end");
                }
            });
        });
    }

    /// An asking made beside and ended at once stands no more, then or later: no piece answered after the end
    /// makes it stand again.
    #[test]
    fn an_asking_ended_at_once_does_not_stand_again() {
        let memory = Watched::new(64 * PAGE);
        let ranges: Vec<(usize, usize)> = (0..16).map(|c| (memory.0 + 4 * c * PAGE, memory.0 + (4 * c + 2) * PAGE)).collect();
        ON_IN_TEST.set(Some(true));
        for _ in 0..50 {
            let _one = super::super::ONE_SUBMISSION.lock().unwrap_or_else(|e| e.into_inner());
            ask_once(&ranges);
            ask_once_end();
            for _ in 0..3 {
                for &(from, to) in &ranges {
                    assert!(asked(from, to).is_none(), "the asking stands again after its end");
                }
                std::thread::yield_now();
            }
        }
        ON_IN_TEST.set(None);
    }

    /// A look at a range waits for the piece that holds some of it, and only for that; a wait for all of it, for
    /// every piece.
    #[test]
    fn a_look_waits_for_its_piece_only() {
        // Pages far above any memory of ours: no other test's pieces meet them.
        let (a, b) = ((1usize << 46) / PAGE, (1usize << 46) / PAGE + 100);
        {
            let mut pending = PENDING.0.lock().unwrap();
            pending.extend([(a, a + 10), (b, b + 10)]);
            PENDING_N.store(pending.len(), Ordering::Release);
        }
        let first = Done(vec![(a, a + 10)]);
        let second = Done(vec![(b, b + 10)]);
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            // Meets neither: at once.
            wait_for(a + 10, b);
            tx.send(0).unwrap();
            wait_for(a + 5, a + 6);
            tx.send(1).unwrap();
            wait_all();
            tx.send(2).unwrap();
        });
        let timeout = std::time::Duration::from_millis(200);
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(10)), Ok(0));
        assert!(rx.recv_timeout(timeout).is_err(), "it did not wait for its piece");
        drop(first);
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(10)), Ok(1));
        assert!(rx.recv_timeout(timeout).is_err(), "it did not wait for all of it");
        drop(second);
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(10)), Ok(2));
        waiter.join().unwrap();
    }

    /// What a synthetic submission does, for the test and the benchmark: copies of `COPY_PAGES` pages over
    /// write-watched memory, host copies of them, and the pages each copy took last.
    struct Rig {
        memory: Watched,
        copies: Vec<(usize, usize)>,
        host: Vec<Mutex<(Vec<u8>, Vec<u64>)>>,
    }

    impl Rig {
        /// `copies` copies of `pages` pages each, a gap of `gap` pages after each.
        fn new(copies: usize, pages: usize, gap: usize) -> Arc<Rig> {
            let memory = Watched::new(copies * (pages + gap) * PAGE);
            let at = memory.0;
            let copies: Vec<(usize, usize)> =
                (0..copies).map(|c| (at + c * (pages + gap) * PAGE, at + (c * (pages + gap) + pages) * PAGE)).collect();
            let host = copies.iter().map(|&(from, to)| Mutex::new((vec![0u8; to - from], vec![0u64; (to - from) / PAGE]))).collect();
            let rig = Arc::new(Rig { memory, copies, host });
            // Taken whole once: every page as of an asking.
            for c in 0..rig.copies.len() {
                rig.refresh(c, true);
            }
            rig
        }

        /// A refresh of copy `c`: what the journal says was written since its pages were taken, copied in by
        /// their 4 KiB parts (all of it if `whole`).
        fn refresh(&self, c: usize, whole: bool) -> usize {
            let (from, to) = self.copies[c];
            let (now, written) = writes(from, to, false).expect("write-watched");
            let mut host = self.host[c].lock().unwrap();
            let (bytes, taken) = &mut *host;
            let mut copied = 0;
            let stale: Vec<(usize, u64)> = if whole {
                (from / PAGE..to / PAGE).map(|p| (p, 0)).collect()
            } else {
                written.iter().filter(|&&(p, w)| w > taken[p - from / PAGE]).map(|&(p, _)| (p, taken[p - from / PAGE])).collect()
            };
            let parts = super::super::parts_written(&stale);
            for (&(page, last), &parts) in stale.iter().zip(&parts) {
                let parts = if last == 0 { u16::MAX } else { parts };
                for part in (0..16).filter(|i| parts & 1 << i != 0) {
                    let at = page * PAGE + part * 4096;
                    // SAFETY: committed memory of ours, 4 KiB of it.
                    let title = unsafe { std::slice::from_raw_parts(at as *const u8, 4096) };
                    bytes[at - from..at - from + 4096].copy_from_slice(title);
                    copied += 4096;
                }
                taken[page - from / PAGE] = now;
            }
            copied
        }

        /// Whether every host copy holds what title memory holds.
        fn same(&self) -> bool {
            self.copies.iter().zip(&self.host).all(|(&(from, to), host)| {
                // SAFETY: committed memory of ours.
                let title = unsafe { std::slice::from_raw_parts(from as *const u8, to - from) };
                host.lock().unwrap().0 == title
            })
        }

        /// The title writes `n` random 8-byte words.
        fn write(&self, seed: &mut u64, n: usize) {
            let len = self.memory.1 / 8;
            for _ in 0..n {
                // SAFETY: committed memory of ours.
                unsafe { ((self.memory.0 + 8 * rng(seed, len)) as *mut u64).write_volatile(*seed) };
            }
        }

        /// One submission of the copies `which`: its one asking, its refreshes on the helper threads, its end;
        /// with the strategy `beside` or not. Its time until its asking returned, and in all.
        fn submit(self: &Arc<Rig>, which: &Arc<Vec<usize>>, beside: bool) -> [std::time::Duration; 2] {
            let _one = super::super::ONE_SUBMISSION.lock().unwrap_or_else(|e| e.into_inner());
            ON_IN_TEST.set(Some(beside));
            let began = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = which.iter().map(|&c| self.copies[c]).collect();
            ask_once(&ranges);
            let asked = began.elapsed();
            let (rig, which) = (self.clone(), which.clone());
            crate::shadow::wide_each(which.len(), move |i| {
                rig.refresh(which[i], false);
            });
            ask_once_end();
            let took = began.elapsed();
            ON_IN_TEST.set(None);
            [asked, took]
        }
    }

    /// With the asking beside and without, the host copies hold what title memory holds after each submission
    /// (nothing drawn would change).
    #[test]
    fn copies_are_the_same_both_ways() {
        let rig = Rig::new(48, 8, 3);
        let mut seed = 11;
        for round in 0..60 {
            rig.write(&mut seed, 200);
            let which: Arc<Vec<usize>> = Arc::new((0..rig.copies.len()).collect());
            rig.submit(&which, round % 2 == 0);
            assert!(rig.same(), "round {round}: a host copy differs from title memory");
        }
    }

    /// Synthetic submissions over write-watched memory, by turns with the asking beside and without: per
    /// submission, its one asking, its refreshes on the helper threads, its end; the title writing meanwhile on
    /// other threads. A benchmark, run by name, optimized:
    /// `cargo test --release -p vexport-gpu --lib ask_beside_benchmark -- --ignored --nocapture`.
    ///
    /// ~1 GiB of write-watched memory in 256 copies of 3 MiB (a gap of 1 MiB after each); a submission refreshes 48
    /// of them (~150 MB asked, as a gameplay submission asks about 55 to 100 MB); the title writes words at random
    /// before each submission (300: a few hundred KB to copy; 3,000: ~2.4 MB, about what a gameplay submission's
    /// refreshes copy) and on 4 threads meanwhile.
    #[test]
    #[ignore = "a benchmark: cargo test --release -p vexport-gpu --lib ask_beside_benchmark -- --ignored --nocapture"]
    fn ask_beside_benchmark() {
        let rig = Rig::new(256, 48, 16);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let writers: Vec<_> = (0..4)
            .map(|t| {
                let (rig, stop) = (rig.clone(), stop.clone());
                std::thread::spawn(move || {
                    let mut seed = 1000 + t;
                    while !stop.load(Ordering::Relaxed) {
                        rig.write(&mut seed, 1);
                        for _ in 0..2000 {
                            std::hint::spin_loop();
                        }
                    }
                })
            })
            .collect();
        let mut seed = 7;
        for words in [300, 3000] {
            #[cfg(feature = "diagnostics")]
            let _ = super::super::once_text(1.0);
            // Per way: (until the asking returned, in all), microseconds.
            let (mut on, mut off): (Vec<[f64; 2]>, Vec<[f64; 2]>) = (Vec::new(), Vec::new());
            for round in 0..600 {
                rig.write(&mut seed, words);
                let mut which: Vec<usize> = (0..rig.copies.len()).collect();
                for i in 0..48 {
                    let k = i + rng(&mut seed, which.len() - i);
                    which.swap(i, k);
                }
                which.truncate(48);
                // In the order of their addresses, as the pieces are answered.
                which.sort_unstable();
                let which = Arc::new(which);
                let beside = round % 2 == 0;
                let took = rig.submit(&which, beside).map(|t| t.as_secs_f64() * 1e6);
                if round >= 40 {
                    (if beside { &mut on } else { &mut off }).push(took);
                }
            }
            // The median and quartiles of part `i`.
            let q = |v: &[[f64; 2]], i: usize| {
                let mut v: Vec<f64> = v.iter().map(|t| t[i]).collect();
                v.sort_by(|a, b| a.total_cmp(b));
                [v[v.len() / 4], v[v.len() / 2], v[3 * v.len() / 4]]
            };
            let (off_all, on_all, off_ask, on_ask) = (q(&off, 1), q(&on, 1), q(&off, 0), q(&on, 0));
            println!(
                "a synthetic submission ({words} words written before it; {} threads refresh): asked before the \
                 refreshes, median {:.0} us ({:.0}-{:.0}), {:.0} of it until the asking returned; asked beside them, \
                 median {:.0} us ({:.0}-{:.0}), {:.0} of it until the asking returned: {:+.0} us",
                crate::shadow::wide_each_threads(usize::MAX),
                off_all[1],
                off_all[0],
                off_all[2],
                off_ask[1],
                on_all[1],
                on_all[0],
                on_all[2],
                on_ask[1],
                on_all[1] - off_all[1],
            );
            // (With diagnostics: where the time of each way's askings went, per submission of that way.)
            #[cfg(feature = "diagnostics")]
            println!("  per submission{}", super::super::once_text(300.0));
        }
        stop.store(true, Ordering::Relaxed);
        writers.into_iter().for_each(|w| w.join().unwrap());
    }
}
