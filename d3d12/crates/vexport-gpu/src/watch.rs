//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`vexport-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `VEXPORT_VIEW_GUARD=0`: each address for itself, as
//! before.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Bound, RangeBounds};
use std::sync::{Condvar, Mutex, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};

/// "Upload once" for GPU read-only blocks the title rewrites often: kept open, compared at refresh
/// (`VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE`).
pub(crate) mod keep;

/// A submission's one asking made on a thread of its own, beside the refreshes (`VEXPORT_ASK_BESIDE`).
pub(crate) mod beside;

/// Guards left open by what the askings found, not by time (`VEXPORT_GUARD_STAY_OPEN`).
pub(crate) mod stay;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`VEXPORT_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_PAGE_PARTS").is_none_or(|v| v != "0"))
}

impl Shard {
    const fn new() -> Shard {
        Shard {
            written: BTreeMap::new(),
            max_written: 0,
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
        }
    }

    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    ///
    /// A page's notes only go up: with the journal held alone `now` is the
    /// newest number there is, as it always was; noted under the shared lock
    /// (renderer port #7) another asking with a higher number may have
    /// noted it first.
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let before = self.written.get(&page).copied().unwrap_or(0);
        let latest = before.max(now);
        // The region's number before the note (see `REGION_MAX`).
        region_note(&REGION_MAX, page, latest);
        self.written.insert(page, latest);
        self.max_written = self.max_written.max(latest);
        if parts == WHOLE || !parts_on() {
            if now >= before {
                self.parts.remove(&page);
            } else if let Some(all) = self.parts.get_mut(&page) {
                all.iter_mut().for_each(|at| *at = (*at).max(now));
            }
            return before;
        }
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        for (k, at) in all.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = (*at).max(now);
            }
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

/// Vexport: the newest note of each region of [`REGION_PAGES`] pages (2 MiB) of the console's 40-bit address space,
/// beside the notes themselves (`VEXPORT_REGION_SUMMARY`, on unless `0`).
///
/// A refresh asks whether anything of its copy's range was written since the copy took it
/// ([`nothing_new`] → [`Notes::all_newer`]), and the answer walked every note of the range: in a gameplay
/// frame (session play-1130-183035) some 9,700 refreshes, 8,500 of them finding nothing to copy, over 9.7 GB of
/// ranges with 0.1 GB changed, 13 to 30 ms a frame of the submitting thread's refreshes; the only short way was a
/// part's newest note ([`Shard::max_written`]), and a part is every 64th piece of 64 MiB of the whole space, so a
/// write anywhere in it spoilt it. With this, a region whose newest note is not newer than the copy's floor is
/// passed over without a look at the notes, and only a region written since is walked, its own 32 pages: a copy
/// nothing wrote over is answered in a few loads, and the title's 174 MB graphics heap walks the regions written
/// this frame instead of all 2,784 of its pages.
///
/// A region's number is raised before the note goes in ([`Shard::note`]), so a look at it never finds a region
/// clean while a newer note of it is in the journal: at worst it answers as a walk a moment earlier would, which a
/// walk under the parts' locks could do as well. Notes are never taken out, so a region's number only goes up.
const REGION_SHIFT: u32 = 5;
const REGION_PAGES: usize = 1 << REGION_SHIFT;
/// Regions of the 40-bit space (pages of 64 KiB): 2^40 / 2 MiB.
const REGIONS: usize = 1 << (40 - 16 - REGION_SHIFT);
/// The most regions a range is looked at by region; a longer range is walked as before.
const REGIONS_MOST: usize = 1 << 14;

static REGION_MAX: [AtomicU64; REGIONS] = [const { AtomicU64::new(0) }; REGIONS];

/// Calls of [`Notes::all_newer`] answered by the regions alone, and those that walked some region.
pub(crate) static REGION_ANSWERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn region_summary() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_REGION_SUMMARY").is_none_or(|v| v != "0"))
}

/// Raises the newest note of `page`'s region in `regions` to `latest`.
fn region_note(regions: &[AtomicU64], page: usize, latest: u64) {
    if let Some(r) = regions.get(page >> REGION_SHIFT) {
        r.fetch_max(latest, Ordering::Release);
    }
}

/// The regions of pages `[first, last)` in `regions`, each with the pages of it that lie in the range, if the range
/// lies in them and is not too long to look at by region.
fn regions_of(regions: &[AtomicU64], first: usize, last: usize) -> Option<impl Iterator<Item = (u64, usize, usize)> + '_> {
    if first >= last {
        return None;
    }
    let (a, b) = (first >> REGION_SHIFT, ((last - 1) >> REGION_SHIFT) + 1);
    if b > regions.len() || b - a > REGIONS_MOST {
        return None;
    }
    Some((a..b).map(move |r| {
        let start = (r << REGION_SHIFT).max(first);
        let end = ((r + 1) << REGION_SHIFT).min(last);
        (regions[r].load(Ordering::Acquire), start, end)
    }))
}

/// Whether `walk` holds for each region of `[first, last)` whose newest note is newer than `floor` (given its pages);
/// `None`: not answerable by region (the summary off, or the range out of it). The regions' part of
/// [`Notes::all_newer`], apart for the tests.
fn by_regions(
    regions: &[AtomicU64],
    first: usize,
    last: usize,
    floor: u64,
    mut walk: impl FnMut(usize, usize) -> bool,
) -> Option<bool> {
    let mut walked = false;
    let all = regions_of(regions, first, last)?.all(|(newest, from, to)| {
        if newest <= floor {
            return true;
        }
        walked = true;
        walk(from, to)
    });
    REGION_ANSWERS[usize::from(walked)].fetch_add(1, Ordering::Relaxed);
    Some(all)
}

#[cfg(test)]
mod region_tests {
    use super::{AtomicU64, REGION_PAGES, by_regions, region_note};

    fn regions(n: usize) -> Vec<AtomicU64> {
        (0..n).map(|_| AtomicU64::new(0)).collect()
    }

    /// A range nothing wrote over since the floor is answered without a walk; only regions written since are
    /// walked, each for its own pages within the range.
    #[test]
    fn only_regions_written_since_the_floor_are_walked() {
        let r = regions(8);
        // Page 5 written by asking 10, a page of region 3 by asking 40.
        region_note(&r, 5, 10);
        region_note(&r, 3 * REGION_PAGES + 1, 40);
        let mut walked = Vec::new();
        // Copied after asking 20: region 0 (asking 10) is passed over; region 3 is walked for its part of the range.
        let all = by_regions(&r, 2, 3 * REGION_PAGES + 4, 20, |from, to| {
            walked.push((from, to));
            true
        });
        assert_eq!(all, Some(true));
        assert_eq!(walked, [(3 * REGION_PAGES, 3 * REGION_PAGES + 4)]);
        // Copied after asking 50: nothing is newer, nothing is walked.
        let mut any = false;
        assert_eq!(by_regions(&r, 0, 8 * REGION_PAGES, 50, |_, _| { any = true; true }), Some(true));
        assert!(!any);
        // A walk that finds a newer write says so.
        assert_eq!(by_regions(&r, 0, 8 * REGION_PAGES, 20, |_, _| false), Some(false));
    }

    /// The regions' answer is the full walk's, for random notes, ranges, floors and page tests.
    #[test]
    fn by_regions_answers_as_the_full_walk_does() {
        use std::collections::BTreeMap;
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let pages = 16 * REGION_PAGES;
        for _ in 0..300 {
            let r = regions(16);
            let mut written: BTreeMap<usize, u64> = BTreeMap::new();
            for _ in 0..next(40) {
                let (page, now) = (next(pages as u64) as usize, 1 + next(100));
                let latest = written.get(&page).copied().unwrap_or(0).max(now);
                region_note(&r, page, latest);
                written.insert(page, latest);
            }
            for _ in 0..20 {
                let first = next(pages as u64) as usize;
                let last = first + 1 + next((pages - first) as u64) as usize;
                let floor = next(110);
                // A page test as `nothing_new` has: a note is fine if not past this page's own taking.
                let cut = next(110);
                let pred = |p: usize, w: u64| w <= cut + (p as u64 % 7);
                let walk = written.range(first..last).all(|(&p, &w)| w <= floor || pred(p, w));
                let regional = by_regions(&r, first, last, floor, |from, to| {
                    written.range(from..to).all(|(&p, &w)| w <= floor || pred(p, w))
                });
                assert_eq!(regional, Some(walk), "range {first}..{last}, floor {floor}");
            }
        }
    }

    /// A region's number only goes up, whatever order notes come in.
    #[test]
    fn a_region_keeps_its_newest_note() {
        let r = regions(2);
        region_note(&r, 1, 30);
        region_note(&r, 2, 10);
        assert_eq!(r[0].load(std::sync::atomic::Ordering::Relaxed), 30);
        // Past the regions: nothing noted, nothing answered by them.
        region_note(&r, 5 * REGION_PAGES, 99);
        assert_eq!(by_regions(&r, 0, 5 * REGION_PAGES, 0, |_, _| true), None);
        assert_eq!(by_regions(&r, 4, 4, 0, |_, _| true), None);
    }
}

/// The pages of a part of the journal ([`Notes`]): pieces of
/// `1 << SHARD_SHIFT` pages (64 MiB), every [`SHARDS`]th piece in one part.
const SHARD_SHIFT: u32 = 10;
/// The parts: a bit each in a `u64` ([`shards_of`]).
const SHARDS: usize = 64;

fn shard_of(page: usize) -> usize {
    (page >> SHARD_SHIFT) % SHARDS
}

/// The parts that hold pages `[first, last)`, a bit each.
fn shards_of(first: usize, last: usize) -> u64 {
    if first >= last {
        return 0;
    }
    let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
    if b - a + 1 >= SHARDS {
        return u64::MAX;
    }
    (a..=b).fold(0, |m, piece| m | 1 << (piece % SHARDS))
}

/// The parts that hold `pages`, a bit each.
fn shards_of_pages(pages: impl IntoIterator<Item = usize>) -> u64 {
    pages.into_iter().fold(0, |m, page| m | 1 << shard_of(page))
}

/// The pages' notes, in parts of their own, each under a lock of its own
/// (renderer port #7). Only reached through [`JOURNAL`]: held alone, its
/// holder changes them with no part's lock; held shared, a reader reads a
/// part at a time, and who notes or needs a number that counts holds the
/// parts it touches ([`Notes::hold`]).
struct Notes([RwLock<Shard>; SHARDS]);

/// A part of [`Notes`].
struct Shard {
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// The largest asking in `written` (notes only go up, so it never falls):
    /// a part whose largest is not past a floor holds nothing newer than it.
    /// Ported from maren-halv/VIctory-DXR 79a92c7 (GPL-3.0).
    max_written: u64,
    /// The same for each of a page's sixteen parts ([`KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    parts: std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
}

impl Notes {
    const fn new() -> Notes {
        Notes([const { RwLock::new(Shard::new()) }; SHARDS])
    }

    /// The part of `page`, with the journal held alone.
    fn shard_mut(&mut self, page: usize) -> &mut Shard {
        self.0[shard_of(page)].get_mut().unwrap_or_else(|e| e.into_inner())
    }

    /// A part to read, the journal held shared or alone.
    fn read(&self, shard: usize) -> std::sync::RwLockReadGuard<'_, Shard> {
        if let Ok(s) = self.0[shard].try_read() {
            return s;
        }
        let began = std::time::Instant::now();
        let s = self.0[shard].read().unwrap_or_else(|e| e.into_inner());
        port7_waited(P7_PART_WAITS, began);
        s
    }

    /// See [`Shard::note`]; the journal held alone.
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        self.shard_mut(page).note(page, parts, now)
    }

    /// See [`Shard::parts_since`].
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        self.read(shard_of(page)).parts_since(page, taken)
    }

    /// The notes of pages `[first, last)` in page order, `each` of them
    /// until it says no: whether it never did. A part at a time.
    fn each(&self, first: usize, last: usize, mut each: impl FnMut(usize, u64) -> bool) -> bool {
        match pieces(first, last) {
            Some(mut pieces) => pieces.all(|(from, to)| {
                let s = self.read(shard_of(from));
                s.written.range(from..to).all(|(&p, &w)| each(p, w))
            }),
            // Ranges of many pieces: each part once, in the parts' order, not
            // the pages' (`range` sorts what it collects).
            None => (0..SHARDS).all(|shard| self.read(shard).written.range(first..last).all(|(&p, &w)| each(p, w))),
        }
    }

    /// Whether `pred` holds for every note of pages `[first, last)` newer than
    /// `floor`, in no order: a part whose largest note is not newer is passed
    /// over without a look. (maren-halv/VIctory-DXR 79a92c7, GPL-3.0.)
    fn all_newer(&self, first: usize, last: usize, floor: u64, mut pred: impl FnMut(usize, u64) -> bool) -> bool {
        // Vexport: region by region, the regions nothing newer wrote over passed by (`REGION_MAX`).
        if region_summary()
            && let Some(all) = by_regions(&REGION_MAX, first, last, floor, |from, to| {
                let s = self.read(shard_of(from));
                s.written.range(from..to).all(|(&p, &w)| w <= floor || pred(p, w))
            })
        {
            return all;
        }
        match pieces(first, last) {
            Some(mut pieces) => pieces.all(|(from, to)| {
                let s = self.read(shard_of(from));
                s.max_written <= floor || s.written.range(from..to).all(|(&p, &w)| w <= floor || pred(p, w))
            }),
            None => (0..SHARDS).all(|shard| {
                let s = self.read(shard);
                s.max_written <= floor || s.written.range(first..last).all(|(&p, &w)| w <= floor || pred(p, w))
            }),
        }
    }

    /// The notes of pages `[first, last)` in page order. A part at a time.
    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        self.each(first, last, |p, w| {
            out.push((p, w));
            true
        });
        if pieces(first, last).is_none() {
            out.sort_unstable();
        }
        out
    }

    /// The parts `shards` (a bit each), held until dropped: for writing
    /// (`write`) or reading. Taken in order: whoever waits for a part holds
    /// only lower ones, so no two holders wait for each other.
    fn hold(&self, shards: u64, write: bool) -> Held<'_> {
        let mut held = Held { shards, read: Vec::new(), write: Vec::new() };
        let mut m = shards;
        while m != 0 {
            let shard = m.trailing_zeros() as usize;
            m &= m - 1;
            let lock = &self.0[shard];
            if write {
                let guard = match lock.try_write() {
                    Ok(g) => g,
                    Err(_) => {
                        let began = std::time::Instant::now();
                        let g = lock.write().unwrap_or_else(|e| e.into_inner());
                        port7_waited(P7_PART_WAITS, began);
                        g
                    }
                };
                held.write.push(guard);
            } else {
                held.read.push(self.read(shard));
            }
        }
        held
    }
}

/// The pieces of pages `[first, last)` in page order, each in one part;
/// `None` for a range of more pieces than is worth walking (then each part
/// is looked at once). Ported from TaynanGT/Vice-Tay 2205ada (GPL-3.0): an
/// iterator, no list allocated per call.
fn pieces(first: usize, last: usize) -> Option<impl Iterator<Item = (usize, usize)>> {
    let (a, end) = if first < last { (first >> SHARD_SHIFT, ((last - 1) >> SHARD_SHIFT) + 1) } else { (0, 0) };
    if end - a > 4 * SHARDS {
        return None;
    }
    Some((a..end).map(move |piece| {
        let step = 1 << SHARD_SHIFT;
        (first.max(piece * step), last.min((piece + 1).saturating_mul(step)))
    }))
}

/// Parts of [`Notes`] held ([`Notes::hold`]).
struct Held<'a> {
    shards: u64,
    read: Vec<std::sync::RwLockReadGuard<'a, Shard>>,
    write: Vec<std::sync::RwLockWriteGuard<'a, Shard>>,
}

impl Held<'_> {
    /// The place among those held of the part of `page`.
    fn place(&self, page: usize) -> usize {
        let shard = shard_of(page);
        assert!(self.shards >> shard & 1 != 0, "page {page:#x}: its part is not held");
        (self.shards & ((1u64 << shard) - 1)).count_ones() as usize
    }

    fn shard(&self, page: usize) -> &Shard {
        let at = self.place(page);
        if self.write.is_empty() { &self.read[at] } else { &self.write[at] }
    }

    /// See [`Shard::note`]; held for writing.
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let at = self.place(page);
        self.write[at].note(page, parts, now)
    }

    /// The notes of pages `[first, last)` in page order; their parts held.
    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        match pieces(first, last) {
            Some(pieces) => pieces
                .flat_map(|(from, to)| self.shard(from).written.range(from..to).map(|(&p, &w)| (p, w)))
                .collect(),
            None => {
                let all = if self.write.is_empty() {
                    self.read.iter().flat_map(|s| s.written.range(first..last)).map(|(&p, &w)| (p, w)).collect::<Vec<_>>()
                } else {
                    self.write.iter().flat_map(|s| s.written.range(first..last)).map(|(&p, &w)| (p, w)).collect::<Vec<_>>()
                };
                let mut all = all;
                all.sort_unstable();
                all
            }
        }
    }
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    let j = journal();
    pages.iter().map(|&(page, taken)| j.notes.parts_since(page, taken)).collect()
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

struct Journal {
    /// Per page, the asking that last found it written, and its parts'
    /// ([`Shard`]).
    notes: Notes,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Ahead,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    notes: Notes::new(),
    ahead: Ahead::new(),
    ahead_asked: 0,
    kept: false,
});

/// Whether the page ranges asked ahead ([`Journal::ahead`]) are kept in
/// order, so that the one that holds a range is found in a few steps
/// (`VEXPORT_AHEAD_INDEX=0`: a list looked through from its start, as
/// before). Each refresh asks two or three times whether one of them holds
/// its range ([`asked`], [`writes`], [`nothing_new`]), under the journal's
/// lock, and the submission's asking once for each of its ranges
/// ([`ask_rest`]): some 8,500 refreshes a frame, a few hundred ranges. The
/// answers are the same either way. (After TaynanGT/Vice-Tay 755dc92.)
fn ahead_index() -> bool {
    crate::toggled!("VEXPORT_AHEAD_INDEX")
}

/// Whether an asking for a submission holds the page ranges it asks the
/// kernel about and no others (`VEXPORT_ASK_RANGES=0`: all of memory, as
/// before).
///
/// [`ask_ahead`] and [`ask_rest`] held everything ([`Asking::hold_all`])
/// while they asked, twice a submission and once more at every flush whose
/// asking does not stand: every other thread's [`writes`] of whatever
/// range (the heaps' records, the textures' pass, the early asking) stood
/// until the answers were noted. What must not happen is two askings of
/// the same pages with the first answer not yet in the journal
/// ([`ASKING`]); the ranges the kernel is asked about are held as before,
/// all of them at once ([`AskingMany`]), until they are noted.
///
/// What changes for the others: a range that does not meet those is asked
/// about while a submission's asking is under way, and its answer noted
/// under a number of its own, as it was before and after such an asking.
/// (After maren-halv/VIctory-DXR 965e092.)
fn ask_ranges() -> bool {
    crate::toggled!("VEXPORT_ASK_RANGES")
}

/// The page ranges of [`Journal::ahead`]. In order ([`ahead_index`]) it
/// holds those that lie in no other of them, by their starts: their ends
/// rise with their starts, so of those that start at a page or before it
/// the last one reaches furthest.
#[derive(Default)]
struct Ahead {
    ranges: Vec<(usize, usize)>,
    /// Whether `ranges` is in that order (as the switch was when it was
    /// made: it may change while the title runs).
    ordered: bool,
}

impl Ahead {
    const fn new() -> Ahead {
        Ahead { ranges: Vec::new(), ordered: false }
    }

    fn of(ranges: Vec<(usize, usize)>) -> Ahead {
        Ahead::made(ranges, ahead_index())
    }

    fn made(mut ranges: Vec<(usize, usize)>, ordered: bool) -> Ahead {
        if ordered {
            // By start, of those with one start the longest first; then
            // only those that reach further than all before them.
            ranges.sort_unstable_by_key(|&(first, last)| (first, std::cmp::Reverse(last)));
            let mut furthest = None;
            ranges.retain(|&(_, last)| {
                if furthest.is_some_and(|f| last <= f) {
                    return false;
                }
                furthest = Some(last);
                true
            });
        }
        Ahead { ranges, ordered }
    }

    fn clear(&mut self) {
        self.ranges.clear();
    }

    fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Whether one of the ranges holds pages `[first, last)`.
    fn holds(&self, first: usize, last: usize) -> bool {
        if !self.ordered {
            return self.ranges.iter().any(|&(a, b)| a <= first && last <= b);
        }
        let past = self.ranges.partition_point(|&(a, _)| a <= first);
        past != 0 && self.ranges[past - 1].1 >= last
    }

    /// Adds `[first, last)` unless one of the ranges holds it; whether it
    /// was added. (In order, those it holds go.)
    fn add(&mut self, first: usize, last: usize) -> bool {
        if self.holds(first, last) {
            return false;
        }
        if self.ranges.is_empty() {
            self.ordered = ahead_index();
        }
        if !self.ordered {
            self.ranges.push((first, last));
            return true;
        }
        // Those that start before `first` stay (none holds it, so they end
        // before `last`); one that starts at `first` is shorter, and goes
        // with those after it that end at `last` or before.
        let at = self.ranges.partition_point(|&(a, _)| a < first);
        let past = at + self.ranges[at..].partition_point(|&(_, b)| b <= last);
        drop(self.ranges.splice(at..past, [(first, last)]));
        true
    }
}

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        return j;
    }
    let began = std::time::Instant::now();
    let j = waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner()));
    port7_waited(P7_READ_WAITS, began);
    j
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    port7_count(P7_ALONE, 1);
    if let Ok(j) = JOURNAL.try_write() {
        return j;
    }
    let began = std::time::Instant::now();
    let j = waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner()));
    port7_waited(P7_ALONE_WAITS, began);
    j
}

/// Renderer port #7 (`VEXPORT_PORT_JOURNAL=1`, off by default; read here,
/// and A/B-able in one run with `VEXPORT_AB=<s>,VEXPORT_PORT_JOURNAL`): the
/// journal's lock no longer makes the threads that read it wait for those
/// that note in it, nor those for each other, unless the standing asking
/// changes. (The switch also covers `crate::port_journal`'s heaps' records.)
///
/// What it was (runs guard-4, merge-4; ports 1, 2, 5, 6 on): every note in
/// the journal ([`JOURNAL`]) took it alone: the answers of askings found
/// written (`writes`, a submission's one asking, what shaders put in beside a
/// guard), and also what has nothing to change: each title buffer copy told
/// ([`wrote`]) with no asking standing, every flush's [`ask_ahead_done`] and
/// [`ask_once_end`]. 200 such takings a frame waited, 3-3.6 ms; the readers
/// (a refresh's every look, ~10,000 a frame on seven threads) waited 480
/// times, 5.4-5.9 ms; ~2.8 ms of it was the submitting thread's.
///
/// What it is with the switch: the pages' notes are in [`SHARDS`] parts of
/// their own ([`Notes`]), each with a lock of its own. What changes the
/// standing asking (its ranges, its number, whether it stands) still takes
/// the journal alone, and so does what our steps write while it stands
/// ([`wrote`], which moves its number). Noting an answer takes the journal
/// shared and the parts of its pages for writing ([`Notes::hold`]): an
/// asking about a range (`writes`), what shaders put in beside a guard
/// ([`landed_beside`]), and the pages a submission's asking found (noted
/// before its ranges and number are set, alone and briefly). What has
/// nothing to change looks first under the shared lock.
///
/// Why nothing is lost: an answer `(number, pages)` must hold every note of
/// a lower number of those pages. A number is taken only holding the parts
/// of the pages it notes or answers for (who takes a fresh number to answer
/// with holds the parts of its range for reading, switch or not), so a note
/// of a lower number is in, or its number is higher. The standing asking's
/// number is set with the journal held alone, after every shared holder that
/// took a lower one let go. A page's note only goes up ([`Shard::note`]).
/// Parts are taken in order, the journal's lock before them and never while
/// holding them, and no holder of a part waits for anything else: no two
/// wait for each other. Tests: `port7_tests`.
pub(crate) fn port_journal() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VEXPORT_PORT_JOURNAL") {
        return on;
    }
    #[cfg(test)]
    if PORT_JOURNAL_IN_TEST.get() {
        return true;
    }
    // Read here: the switch of renderer port #7.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VEXPORT_PORT_JOURNAL").is_ok_and(|v| v.trim() == "1"))
}

/// In tests: one submission's asking ([`ask_once`] to [`ask_once_end`]) at a time, as the runtime makes them
/// (under the host's submission lock). The journal's standing asking is one for the process: two tests' submissions
/// at once would end and stand each other's (`ask_rest` takes the ranges asked ahead and puts them back).
#[cfg(test)]
pub(crate) static ONE_SUBMISSION: Mutex<()> = Mutex::new(());

#[cfg(test)]
thread_local! {
    /// [`port_journal`], for what this thread does.
    pub(crate) static PORT_JOURNAL_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests: the same lock as [`ONE_SUBMISSION`], by the name `reguard`'s tests use (both were added for the same
/// hazard; one lock, so a test of one never runs beside a test of the other).
#[cfg(test)]
pub(crate) use self::ONE_SUBMISSION as SUBMISSION_IN_TEST;

thread_local! {
    /// Whether this thread is the submitting lane ("vexport-submit").
    static ON_LANE: bool = std::thread::current().name() == Some("vexport-submit");
}

/// Renderer port #7's counts since the last line: takings of the journal
/// alone; of them, those that waited and nanoseconds; waits for it shared
/// and nanoseconds; the lane's waits for it (both kinds) and nanoseconds;
/// takings alone found needless and left out; notings done shared; waits for
/// a part and nanoseconds.
static PORT7: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
const P7_ALONE: usize = 0;
/// (A count and its nanoseconds next to it, as the others below.)
const P7_ALONE_WAITS: usize = 1;
const P7_READ_WAITS: usize = 3;
const P7_LANE_WAITS: usize = 5;
const P7_SKIPPED: usize = 7;
const P7_SHARED_NOTES: usize = 8;
const P7_PART_WAITS: usize = 9;

fn port7_count(what: usize, n: u64) {
    PORT7[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// A wait of kind `what` (a count, its nanoseconds next) that began then.
fn port7_waited(what: usize, began: std::time::Instant) {
    let ns = began.elapsed().as_nanos() as u64;
    port7_count(what, 1);
    port7_count(what + 1, ns);
    if what != P7_PART_WAITS && ON_LANE.with(|l| *l) {
        port7_count(P7_LANE_WAITS, 1);
        port7_count(P7_LANE_WAITS + 1, ns);
    }
}

/// Renderer port #7's journal counts, taken ([`crate::port_journal::line`]).
pub(crate) struct Port7Counts([u64; 12]);

pub(crate) fn port_journal_counts() -> Port7Counts {
    Port7Counts(std::array::from_fn(|i| PORT7[i].swap(0, std::sync::atomic::Ordering::Relaxed)))
}

impl Port7Counts {
    /// For the line, per frame.
    pub(crate) fn per_frame(&self, frames: f64) -> String {
        let n = |i: usize| self.0[i] as f64 / frames;
        let ms = |i: usize| self.0[i] as f64 / 1e6 / frames;
        format!(
            "the lane waited for its lock {:.1} times, {:.2} ms; all threads waited to take it alone {:.1} times ({:.2} ms) of {:.1} \
             takings alone, shared {:.1} times ({:.2} ms); {:.1} takings alone found needless, {:.1} notings done shared, {:.1} waits \
             for a part ({:.2} ms)",
            n(P7_LANE_WAITS),
            ms(P7_LANE_WAITS + 1),
            n(P7_ALONE_WAITS),
            ms(P7_ALONE_WAITS + 1),
            n(P7_ALONE),
            n(P7_READ_WAITS),
            ms(P7_READ_WAITS + 1),
            n(P7_SKIPPED),
            n(P7_SHARED_NOTES),
            n(P7_PART_WAITS),
            ms(P7_PART_WAITS + 1),
        )
    }
}

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

#[cfg(feature = "diagnostics")]
fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    got
}

#[cfg(not(feature = "diagnostics"))]
fn waited<T>(_: usize, f: impl FnOnce() -> T) -> T {
    f()
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!("{:.0} {:.2} ms", n as f64 / frames, ns as f64 / 1e6 / frames)
    };
    format!("ranges held {}, journal read {}, journal noted in {}, guards {}", of(0), of(1), of(2), of(3))
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
static ASKING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// Pages `[first, last)` held in [`ASKING`] until dropped.
struct Asking(usize, usize);

impl Asking {
    fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.iter().any(|&(a, b)| a < last && first < b) {
            held = waited(0, || {
                let mut held = held;
                while held.iter().any(|&(a, b)| a < last && first < b) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.push((first, last));
        Asking(first, last)
    }

    /// Everything: an asking for a whole submission.
    fn hold_all() -> Asking {
        Asking::hold(0, usize::MAX)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = held.iter().position(|&r| r == (self.0, self.1)) {
            held.swap_remove(i);
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

/// Several page ranges held in [`ASKING`] until dropped, taken together
/// once none of them meets a range another thread holds: what a submission's
/// asking asks the kernel about ([`ask_ranges`]). They may meet each other.
///
/// Held as ranges in order that neither meet nor touch (those that do are
/// one): whether another thread's range meets one of them is a search, and
/// no range of another thread's can be the same as one of these.
struct AskingMany(Vec<(usize, usize)>);

impl AskingMany {
    fn hold(mut ranges: Vec<(usize, usize)>) -> AskingMany {
        ranges.retain(|r| r.0 < r.1);
        ranges.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for (first, last) in ranges {
            match joined.last_mut() {
                Some(before) if first <= before.1 => before.1 = before.1.max(last),
                _ => joined.push((first, last)),
            }
        }
        if joined.is_empty() {
            return AskingMany(joined);
        }
        // (Of ours, the first that ends behind where theirs begins.)
        let free = |held: &[(usize, usize)]| {
            !held.iter().any(|&(a, b)| joined.get(joined.partition_point(|r| r.1 <= a)).is_some_and(|r| r.0 < b))
        };
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if !free(&held) {
            held = waited(0, || {
                let mut held = held;
                while !free(&held) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.extend_from_slice(&joined);
        AskingMany(joined)
    }
}

impl Drop for AskingMany {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        held.retain(|r| self.0.binary_search(r).is_err());
        drop(held);
        ASKING.1.notify_all();
    }
}

thread_local! {
    /// Room for the kernel's answer.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The most entries [`kernel_written`] offers `GetWriteWatch` in one call; a range with more written pages is asked
/// in several. The kernel's work grows with the array it is offered, not only with what it finds: measured on the
/// RTX 5070 Ti / Windows 11 26200 PC (`XBOX_UNIFIED_MEMORY_RESEARCH.md` 4.3), a 1 GiB range with 40,000 pages written
/// took 2.2 ms offered an entry for every page and 1.25 ms asked with 8,192 entries a call, every page still found
/// and reset; a 64 KiB query took 18.7 µs offered 262,144 entries and 0.28 µs offered 64.
/// `VEXPORT_WATCH_ANSWER_MOST=<entries>` (default 8192; 0: one call offered the whole range, as before).
fn answer_most() -> usize {
    #[cfg(test)]
    if let Some(most) = ANSWER_MOST_IN_TEST.get() {
        return most;
    }
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        match std::env::var("VEXPORT_WATCH_ANSWER_MOST").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
            Some(0) => usize::MAX,
            Some(n) => n.max(1),
            None => 8192,
        }
    })
}

#[cfg(test)]
thread_local! {
    /// A test's own [`answer_most`] on its thread.
    static ANSWER_MOST_IN_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Who is asking the kernel on this thread (`crate::memclass::asker`),
    /// for the sync cost by class. Plain data (no destructor, `AGENTS.md`:
    /// runtime traps).
    static ASKER: std::cell::Cell<u8> = const { std::cell::Cell::new(crate::memclass::asker::OWN) };
}

/// [`ASKER`] set to `who` for as long as it lives, unless an outer asking
/// set it first (a submission's one asking asks ahead too).
#[cfg(feature = "diagnostics")]
struct Asker(u8);

#[cfg(feature = "diagnostics")]
impl Asker {
    fn set(who: u8) -> Asker {
        let was = ASKER
            .try_with(|a| {
                let was = a.get();
                if was == crate::memclass::asker::OWN {
                    a.set(who);
                }
                was
            })
            .unwrap_or(crate::memclass::asker::OWN);
        Asker(was)
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Asker {
    fn drop(&mut self) {
        let _ = ASKER.try_with(|a| a.set(self.0));
    }
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let total = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < total {
            found.resize(total, 0);
        }
        let most = answer_most();
        let end = last * PAGE;
        let mut count = 0;
        let mut from = first * PAGE;
        let mut failed = false;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // The kernel is offered at most `most` entries a call (`answer_most`); a full answer means there may be more,
        // asked for from the page after the last one reported. Only the first call can find the range unwatched: the
        // later ones ask a part of a range it accepted, which the caller holds.
        loop {
            let offered = (total - count).min(most);
            let mut got = offered;
            let mut granularity = 0;
            // SAFETY: `found[count..]` holds at least `offered` entries.
            let refused = unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    from as *const _,
                    end - from,
                    found[count..].as_mut_ptr().cast(),
                    &mut got,
                    &mut granularity,
                )
            } != 0;
            if refused {
                if count == 0 && from == first * PAGE {
                    failed = true;
                } else {
                    // Not expected (see above). What was found is reset already, so it is kept; the rest, not
                    // asked, is taken as written, which costs a copy and loses nothing.
                    tracing::warn!(from, end, "write watch: a later part of an accepted range refused; taken as written");
                    let mut at = from;
                    while at < end && count < total {
                        found[count] = at;
                        count += 1;
                        at += KERNEL_PAGE;
                    }
                }
                break;
            }
            count += got;
            if got < offered || count == total {
                break;
            }
            from = found[count - 1] + KERNEL_PAGE;
            if from >= end {
                break;
            }
        }
        #[cfg(feature = "diagnostics")]
        let (kernel_ns, booking) = (started.elapsed().as_nanos() as u64, std::time::Instant::now());
        #[cfg(feature = "diagnostics")]
        {
            tally(10, u64::from(failed));
            tally(11, kernel_ns);
        }
        if failed {
            #[cfg(feature = "diagnostics")]
            once_kernel(kernel_ns, 0, 0, None);
            return None;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(12, count as u64);
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
            tally(0, 1);
            tally(1, ((last - first) * (PAGE >> 10)) as u64);
            // By the class at the range's start (`crate::memclass`), with
            // its time and who asked.
            let who = ASKER.try_with(std::cell::Cell::get).unwrap_or(crate::memclass::asker::OWN);
            crate::memclass::watch_asked(
                (first * PAGE) as u64,
                ((last - first) * PAGE) as u64,
                started.elapsed().as_nanos() as u64,
                who,
            );
        }
        // (The bookkeeping above is of diagnostics only; reading the answer
        // begins here.)
        #[cfg(feature = "diagnostics")]
        let (booked_ns, reading) = (booking.elapsed().as_nanos() as u64, std::time::Instant::now());
        let mut pages: Vec<(usize, u16)> = Vec::new();
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match pages.last_mut() {
                Some((last, parts)) if *last == page => *parts |= part,
                _ => pages.push((page, part)),
            }
        }
        // Written blocks wholly in CPU-only memory are not noted: no copy
        // takes them again (`VEXPORT_CPU_ONLY_UNGUARDED`, [`cpu_only`]).
        if !pages.is_empty() {
            let (cpu, on) = cpu_only(first, last);
            if !cpu.is_empty() {
                #[cfg(feature = "diagnostics")]
                {
                    use crate::memclass::left;
                    crate::memclass::cpu_left(if on { left::KERNEL } else { left::WOULD_KERNEL }, bytes_in_runs(&pages, &cpu));
                }
                if on {
                    pages.retain(|p| !in_runs(&cpu, p.0));
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        once_kernel(kernel_ns, ((last - first) * (PAGE >> 10)) as u64, count as u64, Some((booked_ns, reading.elapsed().as_nanos() as u64)));
        Some(pages)
    })
}

/// Ranges of one submission closer than this, in pages, are asked about
/// together: walking the pages between them costs less than another kernel
/// call (a call that resets written pages costs 30-70 microseconds whatever
/// the range). `VEXPORT_ASK_GAP_KB=<KiB>`, 8192 by default.
///
/// But the reset makes every written page between them clean again, the
/// title's own pages among them, and the title's next write to each takes a
/// fault to mark it written once more: two other ports join across far less
/// for that (elaboratecl/VIctory-AMD-4K c825a48, 256 KiB, against fault
/// storms on the title's threads; PlayGreg6Web 4a503204, 1 MiB, with the
/// kernel's cost by the range: about 0.5 us a MiB). Named in `VEXPORT_AB`, the
/// gap asked for against `VEXPORT_ASK_GAP_KB_AB` (256 when not set).
fn ahead_gap() -> usize {
    let kib = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let asked = *GAP.get_or_init(|| kib("VEXPORT_ASK_GAP_KB").unwrap_or(8 << 10));
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VEXPORT_ASK_GAP_KB") {
        static OTHER: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let other = *OTHER.get_or_init(|| kib("VEXPORT_ASK_GAP_KB_AB").unwrap_or(256));
        return (if on { asked } else { other }).saturating_mul(1024) / PAGE;
    }
    asked.saturating_mul(1024) / PAGE
}
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Whether the ranges of an asking ahead ([`ask_ahead`], so a submission's
/// one asking, [`ask_once`]) are joined across gaps in write-combined title
/// memory (`crate::memclass`) of at most [`wc_gap`] pages, not of
/// [`ahead_gap`]'s (`VEXPORT_WC_ASK_TIGHT`, on unless `0`;
/// `VEXPORT_AB=<s>,VEXPORT_WC_ASK_TIGHT` switches it while the title runs).
///
/// In a 5-minute gameplay run (2026-12-01, Series X profile, RTX 5070 Ti,
/// frames of ~30 ms, ~18.5 submissions a frame) the write watch was asked
/// about 1,550 to 1,800 MB a frame of write-combined memory (of 1,720 to
/// 1,940 MB in all, in 270 to 315 kernel askings taking 2.3 to 3.4 ms; the
/// submitting thread's "asking the write watch" 3.0 ms a frame), while the
/// write-combined copies alive held 946 MB. Fitted over that run's 150
/// frame-rate lines, a kernel asking cost ~1.9 us, ~0.94 us per MB asked
/// about and ~0.24 us per 4 KiB page found written: most of it is the
/// bytes, and a gap of more than ~2 MiB costs more to ask about than an
/// asking of its own. The 8 MiB of [`ahead_gap`] was chosen when a call was
/// taken to cost 30 to 70 us. The cost line (`crate::memclass`) says what
/// was left out and how many askings more it took, or would with it off.
///
/// Why nothing is lost: the pieces, every range the submission's lists
/// refresh, are asked about as before; only pages between them that no
/// refresh of this asking names are not. Such a page keeps the kernel's mark
/// until an asking that covers it takes it, and the journal holds only what
/// askings noted, so a write there is found by the asking of the range that
/// reads it (a later submission's, or [`writes`] of a range the ranges asked
/// ahead do not hold, which then asks for itself as any range outside them
/// did). How runs are cut changes what is asked, never what is answered:
/// tests `runs_of_tests`.
fn wc_ask_tight() -> bool {
    // The policy table decides it (crate::policy, one row per strategy).
    crate::policy::on(crate::policy::Strategy::WriteCombinedAskTight)
}

/// The widest gap of write-combined memory joined into a run with
/// [`wc_ask_tight`], in pages: `VEXPORT_WC_ASK_GAP_KB`, 2048 (the cost of an
/// asking in bytes asked about, by the fit above) unless set; never more
/// than [`ahead_gap`].
fn wc_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        let kib = std::env::var("VEXPORT_WC_ASK_GAP_KB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(2048);
        kib.saturating_mul(1024) / PAGE
    })
}

/// The widest gap, in pages, between the ranges of a write-combined copy that
/// `crate::host`'s `VEXPORT_WC_ASK_RANGES` joins into one piece: [`gap_after`]'s
/// in write-combined memory, so that a piece's pages lie in one run of an
/// asking ahead or are asked alone.
pub(crate) fn wc_join_pages() -> usize {
    wc_gap().min(ahead_gap())
}

/// The gap [`ask_ahead`] joins across from page `end` on (where a run ends):
/// [`wc_gap`] if that page is write-combined memory, else `gap`.
fn gap_after(end: usize, gap: usize) -> usize {
    let wc = crate::memclass::slot_at((end * PAGE) as u64) == crate::memclass::Class::WriteCombined as u8;
    if wc { wc_gap().min(gap) } else { gap }
}

/// The groups of `pieces` (page ranges, in order) that [`ask_ahead`] asks
/// about together: pieces `[i, k)` and pages `[first, last)`, a piece alone
/// among them. A piece joins the group before it if it begins at most
/// `gap(last)` pages past where the group ends so far, and the group stays
/// within [`AHEAD_MAX`] pages. The groups neither meet nor touch, and hold
/// every piece.
fn runs_of(pieces: &[(usize, usize)], gap: impl Fn(usize) -> usize) -> Vec<[usize; 4]> {
    let mut runs: Vec<[usize; 4]> = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last.saturating_add(gap(last))
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        runs.push([i, k, first, last]);
        i = k;
    }
    runs
}

#[cfg(test)]
mod runs_of_tests {
    use super::{AHEAD_MAX, runs_of};

    /// With one gap everywhere, runs are as `ask_ahead` always cut them;
    /// pieces that overlap or touch are one run whatever the gap.
    #[test]
    fn one_gap_cuts_as_before() {
        let pieces = [(0, 2), (1, 3), (3, 4), (10, 12), (140, 141), (141, 150)];
        assert_eq!(runs_of(&pieces, |_| 128), [[0, 6, 0, 150]]);
        assert_eq!(runs_of(&pieces, |_| 0), [[0, 3, 0, 4], [3, 4, 10, 12], [4, 6, 140, 150]]);
        assert_eq!(runs_of(&[], |_| 128), Vec::<[usize; 4]>::new());
    }

    /// A smaller gap where a run ends in write-combined memory cuts there
    /// and nowhere else; the groups hold every piece, apart and in order.
    #[test]
    fn a_tighter_gap_cuts_only_where_it_applies() {
        // Pages from 100 on are "write-combined": a gap of 2 there, 128 elsewhere.
        let gap = |end: usize| if end >= 100 { 2 } else { 128 };
        let pieces = [(0, 4), (50, 60), (100, 104), (105, 106), (120, 130), (131, 132)];
        // (104 to 105 is a gap of one page: joined; 106 to 120 is not.)
        assert_eq!(runs_of(&pieces, gap), [[0, 4, 0, 106], [4, 6, 120, 132]]);
        assert_eq!(runs_of(&pieces, |_| 128), [[0, 6, 0, 132]]);
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = move |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for _ in 0..500 {
            let mut pieces: Vec<(usize, usize)> = (0..next(30))
                .map(|_| {
                    let a = next(4000) as usize;
                    (a, a + 1 + next(40) as usize)
                })
                .collect();
            pieces.sort_unstable();
            let wide = runs_of(&pieces, |_| 128);
            let narrow = runs_of(&pieces, |end| if end % 1000 >= 500 { 2 } else { 128 });
            for runs in [&wide, &narrow] {
                // Every piece once, in order, inside its group; groups apart.
                assert_eq!(runs.iter().map(|r| r[1] - r[0]).sum::<usize>(), pieces.len());
                for (n, r) in runs.iter().enumerate() {
                    assert!(r[0] < r[1] && r[3] - r[2] <= AHEAD_MAX);
                    assert!(pieces[r[0]..r[1]].iter().all(|p| r[2] <= p.0 && p.1 <= r[3]));
                    assert_eq!(r[2], pieces[r[0]].0);
                    if let Some(after) = runs.get(n + 1) {
                        assert!(r[1] == after[0] && r[3] < after[2]);
                    }
                }
            }
            // The tighter way asks about no page the wider does not, and
            // its groups lie each inside one of the wider's.
            let pages = |g: &[[usize; 4]]| g.iter().map(|r| r[3] - r[2]).sum::<usize>();
            assert!(pages(&narrow) <= pages(&wide));
            assert!(narrow.iter().all(|n| wide.iter().any(|w| w[2] <= n[2] && n[3] <= w[3])));
        }
    }
}

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let own = ask_ranges();
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`. (Looked at before the ranges are put in
    // order, which each of a submission's flushes did to find this out.)
    if own && journal().kept {
        return;
    }
    let planning = once_clock();
    let pieces = pieces_of(ranges);
    if pieces.len() < 2 {
        once_add(once::PLAN, planning);
        return;
    }
    if !own && journal().kept {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let _who = Asker::set(crate::memclass::asker::FLUSH);
    // The runs asked about together: their pieces (from, to) and pages
    // (first, last). A piece alone is left to `writes` ([`ask_run`]).
    let groups = groups_of(&pieces);
    let runs: Vec<[usize; 4]> = groups.into_iter().filter(|r| r[1] - r[0] >= 2).collect();
    once_add(once::PLAN, planning);
    // Held until the answers are noted: everything, or what is asked about.
    let holding = once_clock();
    let _held = if own { Ok(AskingMany::hold(runs.iter().map(|r| (r[2], r[3])).collect())) } else { Err(Asking::hold_all()) };
    once_add(once::HOLD, holding);
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    for &[i, k, ..] in &runs {
        ask_run(&pieces[i..k], &mut asked, &mut written);
    }
    let noting = once_clock();
    note_hot(&written);
    let asked = Ahead::of(asked);
    if port_journal() {
        // Renderer port #7: the pages noted shared, under their parts; then
        // the number and the ranges, alone (no shared holder with a lower
        // number is left by then).
        let now = note_shared(&written);
        let mut j = journal_mut();
        j.ahead_asked = now;
        j.ahead = asked;
        drop(j);
        once_add(once::NOTE, noting);
        return;
    }
    let mut j = journal_mut();
    j.ahead_asked = next_asking();
    j.ahead = asked;
    let now = j.ahead_asked;
    for (page, parts) in written {
        j.notes.note(page, parts, now);
    }
    drop(j);
    once_add(once::NOTE, noting);
}

/// The page ranges of `ranges` that an asking ahead asks the kernel about, in order: not view memory known by its
/// bits, which the kernel would refuse (and, asked together with others, their asking too).
fn pieces_of(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1) && !refused_as_view(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    pieces.sort_unstable();
    pieces
}

/// The groups of `pieces` (in order) asked about together ([`runs_of`]), joined across gaps as
/// [`wc_ask_tight`] says now. With diagnostics, what the other way would ask is counted for the cost line
/// (`crate::memclass`), its time apart ([`once::OTHER_WAY`]: diagnostics only).
fn groups_of(pieces: &[(usize, usize)]) -> Vec<[usize; 4]> {
    let gap = ahead_gap();
    let tight = wc_ask_tight();
    let groups = if tight { runs_of(pieces, |end| gap_after(end, gap)) } else { runs_of(pieces, |_| gap) };
    #[cfg(feature = "diagnostics")]
    {
        let other_way = once_clock();
        // What the other way would ask, for the cost line (`crate::memclass`).
        let other = if tight { runs_of(pieces, |_| gap) } else { runs_of(pieces, |end| gap_after(end, gap)) };
        let (wide, narrow) = if tight { (&other, &groups) } else { (&groups, &other) };
        let pages = |g: &[[usize; 4]]| g.iter().map(|r| r[3] - r[2]).sum::<usize>();
        let left_out = pages(wide).saturating_sub(pages(narrow));
        if left_out != 0 {
            crate::memclass::wc_gaps(tight, (left_out * PAGE) as u64, narrow.len().saturating_sub(wide.len()) as u64);
        }
        once_add(once::OTHER_WAY, other_way);
    }
    groups
}

/// Renderer port #7: notes `written` (pages and their parts) as found by an
/// asking with a number taken now, holding the journal shared and their
/// parts for writing; the number.
fn note_shared(written: &[(usize, u16)]) -> u64 {
    let j = journal();
    let mut held = j.notes.hold(shards_of_pages(written.iter().map(|w| w.0)), true);
    let now = next_asking();
    for &(page, parts) in written {
        held.note(page, parts, now);
    }
    port7_count(P7_SHARED_NOTES, 1);
    now
}

/// Whether the kernel would refuse to ask about `[start, end)` for its view
/// memory (renderer port #6): read-only by our hand, or known a view
/// ([`VIEWS`]). Such a range is left to [`writes`], which goes to the guards
/// at once; asked with others it failed their asking too, which was then
/// asked again by halves.
fn refused_as_view(start: usize, end: usize) -> bool {
    if !port_guard() || !light() {
        return false;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let refused = PROTECTED.any(first, last) || VIEWS.any(first, last);
    if refused {
        port6_count(P6_NOT_ASKED, 1);
    }
    refused
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`VEXPORT_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
fn early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = match std::env::var("VEXPORT_ASK_EARLY") {
            Ok(v) => v.trim().parse::<f64>().unwrap_or(2.0),
            Err(_) => 0.0,
        };
        std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
    })
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("vexport-ask-early".into()).spawn(move || ask_early(every));
    });
}

fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round % 64 == 0 {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    // Renderer port #7: nothing to change is seen shared.
    if port_journal() {
        let j = journal();
        if j.kept || j.ahead.ranges.is_empty() {
            port7_count(P7_SKIPPED, 1);
            return;
        }
    }
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VEXPORT_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VEXPORT_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VEXPORT_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let _who = Asker::set(crate::memclass::asker::SUBMISSION);
    let began = once_clock();
    once_count(once::CALLS, 1);
    // One made beside the last submission and not answered yet is waited
    // for first ([`beside`]; counted there).
    beside::wait_all();
    let ending = once_clock();
    ask_once_end();
    once_add(once::END, ending);
    // `VEXPORT_ASK_BESIDE`: on a thread of its own, the submitting thread
    // going on meanwhile (not with every asking holding all of memory,
    // `VEXPORT_ASK_RANGES=0`; nor with too little to ask to be worth it).
    if !(ask_ranges() && beside::on() && beside::ask(ranges)) {
        ask_ahead(ranges);
        ask_rest(ranges);
    }
    once_add(once::WALL, began);
}

/// [`ask_once`] after its [`ask_ahead`]: what that left to `writes`, and the
/// asking stands.
fn ask_rest(ranges: &[(usize, usize)]) {
    let own = ask_ranges();
    let holding = once_clock();
    let _all = (!own).then(Asking::hold_all);
    once_add(once::HOLD, holding);
    let planning = once_clock();
    let mut ahead = {
        let mut j = journal_mut();
        std::mem::take(&mut j.ahead)
    };
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    let alone: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1) && !refused_as_view(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| !ahead.holds(first, last))
        .collect();
    once_add(once::PLAN, planning);
    // Those are held, and no others ([`ask_ranges`]): a range the asking
    // ahead holds is not asked about here. (Until this asking stands such a
    // range is another thread's to ask about, as before the submission; what
    // it finds it notes under a number of its own.)
    let holding = once_clock();
    let _held = own.then(|| AskingMany::hold(alone.clone()));
    once_add(once::HOLD, holding);
    let mut written = Vec::new();
    for (first, last) in alone {
        // (One of those before it may hold it by now.)
        if !ahead.holds(first, last)
            && let Some(pages) = kernel_written(first, last)
        {
            written.extend(pages);
            ahead.add(first, last);
        }
    }
    let noting = once_clock();
    note_hot(&written);
    // A number of its own, and the one this asking stands under: between
    // the two parts another thread may have asked about a range of the
    // second, copied it, and the title written it since. Under the first
    // part's number that write was older than the copy, and never copied.
    if port_journal() {
        // Renderer port #7: noted shared first (see `ask_ahead_held`).
        let now = note_shared(&written);
        let mut j = journal_mut();
        j.ahead_asked = now;
        j.kept = !ahead.is_empty();
        j.ahead = ahead;
        drop(j);
        once_add(once::NOTE, noting);
        return;
    }
    let mut j = journal_mut();
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.notes.note(page, parts, now);
    }
    j.kept = !ahead.is_empty();
    j.ahead = ahead;
    drop(j);
    once_add(once::NOTE, noting);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    // One made beside ([`beside`]) is answered first: its pieces still to
    // come would add to an asking that no longer stands.
    beside::wait_all();
    // Renderer port #7: none standing is seen shared.
    if port_journal() && !journal().kept {
        port7_count(P7_SKIPPED, 1);
        return;
    }
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    // One made beside ([`beside`]) is answered first: what follows is as
    // with an asking made here.
    beside::wait_all();
    // Renderer port #7: with no asking standing there is nothing to note,
    // which is seen shared. (Standing, its number moves: alone, as before.)
    if port_journal() && (len == 0 || !journal().kept) {
        port7_count(P7_SKIPPED, 1);
        return;
    }
    let mut j = journal_mut();
    if !j.kept || len == 0 {
        return;
    }
    let now = next_asking();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.notes.note(page, WHOLE, now);
    }
    for (_, others) in elsewhere(at, len) {
        for other in others {
            j.notes.note(other / PAGE, WHOLE, now);
        }
    }
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`]. Adds what was
/// asked to `asked` and the pages found written to `written`.
fn ask_run(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // A piece of an asking made beside that holds some of the range is
    // answered first ([`beside`]): not yet asked is not "would have to ask".
    beside::wait_for(first, last);
    let j = journal();
    j.ahead.holds(first, last).then(|| (j.ahead_asked, j.notes.range(first, last)))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Asked ahead with the submission's other ranges: the journal has it.
    // (The standing number changes only with the journal held alone, so its
    // notes are all in: a part at a time will do.) `[from, to)`: the part
    // asked about.
    let ahead_of =
        |j: &Journal, from: usize, to: usize| j.ahead.holds(from, to).then(|| (j.ahead_asked, j.notes.range(first, last)));
    let ahead = |j: &Journal| ahead_of(j, first, last);
    // A fresh number and the notes of the range, its parts held meanwhile
    // (renderer port #7, switch or not: who notes shared takes its number
    // holding the parts it notes in).
    let fresh = || {
        let j = journal();
        let held = j.notes.hold(shards_of(first, last), false);
        (next_asking(), held.range(first, last))
    };
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        return Some(fresh());
    }
    // Renderer port #6: view memory, which the kernel would refuse, and the
    // caller does not ask the guards (textures, which then guard by a way of
    // their own): no kernel call, ~300 a frame (run guard-2).
    if !guarded && refused_as_view(start, end) {
        return None;
    }
    // Blocks wholly in CPU-only memory at the range's ends are not asked
    // about: neither the kernel nor the guards (`VEXPORT_CPU_ONLY_UNGUARDED`,
    // [`cpu_only`]; those between are left out by [`kernel_written`] and
    // [`guard`]). A copy that reaches from a GPU block into CPU-only memory
    // next to it is asked about its GPU part alone; one all of whose range is
    // CPU-only memory hears that nothing was written. What the journal holds
    // of the whole range is the answer, as always.
    let (cpu, cpu_on) = cpu_only(first, last);
    let (ask_first, ask_last) = if cpu_on { trimmed(first, last, &cpu) } else { (first, last) };
    #[cfg(feature = "diagnostics")]
    if cpu_on {
        crate::memclass::cpu_left(crate::memclass::left::BLOCKS, cpu.iter().map(|&(a, b)| (b - a) as u64).sum());
    }
    drop(cpu);
    if ask_first >= ask_last {
        return Some(fresh());
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    #[cfg(feature = "diagnostics")]
    let holding = std::time::Instant::now();
    let _range = Asking::hold(ask_first, ask_last);
    #[cfg(feature = "diagnostics")]
    part_since(rp::HOLD_NS, holding);
    if let Some(known) = ahead_of(&journal(), ask_first, ask_last) {
        return Some(known);
    }
    let mut guards_asked = false;
    // (View memory read-only by our hand: the kernel would refuse. With
    // renderer port #6 also view memory known as such, [`VIEWS`].)
    let protected = guarded && light() && PROTECTED.any(ask_first, ask_last);
    let viewed = guarded && !protected && known_views(ask_first, ask_last);
    if viewed {
        port6_count(P6_NOT_ASKED, 1);
    }
    let refused = protected || viewed;
    let pages = match if refused { None } else { kernel_written(ask_first, ask_last) } {
        Some(pages) => pages,
        None => {
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let mut written =
                guard(ask_first * PAGE, ask_last * PAGE).map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            if written.is_none() && viewed {
                // Not a view after all (other memory there now): forgotten as
                // one, and the kernel asked as before.
                (ask_first..ask_last).for_each(|block| VIEWS.clear(block));
                if let Some(pages) = kernel_written(ask_first, ask_last) {
                    guards_asked = false;
                    written = Some(pages);
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                part_since(rp::GUARD_NS, guarding);
                part(rp::GUARDED, 1);
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading.
        return Some(fresh());
    }
    #[cfg(feature = "diagnostics")]
    let noting = std::time::Instant::now();
    let answer = if port_journal() {
        // Renderer port #7: shared, the range's parts held for writing (the
        // range is held too: no other asking notes any of it meanwhile).
        let j = journal();
        let mut held = j.notes.hold(shards_of(first, last) | shards_of_pages(pages.iter().map(|p| p.0)), true);
        let now = next_asking();
        for &(page, parts) in &pages {
            held.note(page, parts, now);
        }
        port7_count(P7_SHARED_NOTES, 1);
        (now, held.range(first, last))
    } else {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.notes.note(page, parts, now);
        }
        (now, j.notes.range(first, last))
    };
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    #[cfg(feature = "diagnostics")]
    if guards_asked {
        part_since(rp::NOTE_NS, noting);
    }
    Some(answer)
}

/// `crate::policy::Strategy::ReguardRuns`: whether a refresh of `[start, end)`
/// (of a copy the guards watched when last asked) is one a flush joins with
/// others into runs of blocks guarded once ([`reguard_run`]): every block of
/// it known view memory ([`VIEWS`], set by the guards), and not all of it known
/// by its bits ([`published`]: then its asking needs no guard). A few loads of
/// bits; only a hint, as what a refresh asks is decided by its own asking.
pub(crate) fn reguard_candidate(start: usize, end: usize) -> bool {
    start < end && light() && VIEWS.all(start / BLOCK, end.div_ceil(BLOCK)) && !published(start, end)
}

/// `crate::policy::Strategy::ReguardRuns`: whether the blocks `[start, end)`
/// between two refreshes' ranges may be asked about with them in one run for
/// nothing: known view memory, all of it known by its bits ([`published`]:
/// clean, read-only, every write before in the journal), which the guards'
/// look passes over (no change of protection, nothing noted). One that the
/// title opens meanwhile is told written and guarded again by the run's
/// asking, as by any asking of it.
pub(crate) fn reguard_gap(start: usize, end: usize) -> bool {
    start < end && VIEWS.all(start / BLOCK, end.div_ceil(BLOCK)) && published(start, end)
}

/// `crate::policy::Strategy::ReguardRuns`: asks about `[start, end)`, whole
/// blocks of view memory that refreshes of one flush hold between them, as a
/// refresh's own asking does ([`writes`] with the guards): the run's written
/// blocks are made read-only by as few changes of protection as they make
/// runs ([`protect_here`], [`protect_claimed`]), noted in the journal under one
/// number, and known by their bits ([`publish`]). The refreshes of the run, all
/// after this returns, then find their ranges known by their bits and take
/// what the journal says was written, with no guard of their own.
///
/// Why no write of the title's is lost (the same order as a refresh's own
/// asking, only for more bytes at once): a block is made read-only and clean
/// here before its note gets its number, and before any of the run's
/// refreshes reads it. A write that came before the change of protection is in
/// the bytes the refresh reads after it; one that comes after it faults (the
/// block is read-only), and the fault takes the block's bit and its being
/// clean ([`open`]) before the write goes on, so the next asking tells it
/// written under a higher number, and the copy takes it again then. A write
/// between this and a refresh's look at the bits is no different from one just
/// after it (the refresh's asking then guards that block itself). Where the run
/// cannot be guarded whole (a block's claim held by a fault, a block left open
/// to rest, bytes put in beside a guard) its range is not known by its bits,
/// and each refresh asks for itself, as without the strategy.
pub(crate) fn reguard_run(start: usize, end: usize) {
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let _ = writes(start, end, true);
    #[cfg(feature = "diagnostics")]
    {
        part(rp::RUNS, 1);
        part_since(rp::RUNS_NS, began);
    }
}

/// Whether nothing of `[start, end)` was written that a copy with the notes
/// `copied` (the asking after which each page from page `base` on was taken)
/// and `ranged` (the asking after which a range that holds this one was
/// taken whole, or 0) does not hold, as [`writes`] would answer with nothing
/// asked: the submission's asking covers the range, or its blocks are known
/// by their bits. `false` if something would have to be asked.
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // The bits first, then the journal, as in `writes`.
    let known = published(start, end);
    #[cfg(feature = "diagnostics")]
    if known {
        crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
    }
    let j = journal();
    if !known && !j.ahead.holds(first, last) {
        return false;
    }
    let Some(floor) = taken_floor(first, last, base, copied, ranged) else {
        return false;
    };
    let taken = &copied[first - base..last - base];
    j.notes.all_newer(first, last, floor, |page, write| write <= taken[page - first].max(ranged))
}

/// [`nothing_new`] by a quick look (`crate::policy::Strategy::RefreshEarly`): the same bits, standing asking and
/// copy's notes, and of the journal's notes first the region summary ([`REGION_MAX`]): no region of the range
/// with a note newer than the oldest taking of its pages (or the whole range's) is `true` at once. With no region
/// newer than that floor, every note of the range is at or under it and so under each page's own taking, which is
/// what [`nothing_new`]'s walk asks. Where a region was written since, a range of [`QUICK_WALK_MOST`] pages or
/// fewer is answered by [`nothing_new`] itself (a walk of at most that many pages' notes); a longer one is `false`
/// here and left to it. So `true` here only where [`nothing_new`] says `true` too, and the cost of a look does not
/// grow with the range's notes. View memory known by its bits is answered without the journal's lock.
pub(crate) fn nothing_new_quick(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if !region_summary() {
        return false;
    }
    if !published(start, end) && !journal().ahead.holds(first, last) {
        return false;
    }
    let Some(floor) = taken_floor(first, last, base, copied, ranged) else {
        return false;
    };
    regions_not_newer(first, last, floor) || last - first <= QUICK_WALK_MOST && nothing_new(start, end, base, copied, ranged)
}

/// The most pages whose notes [`nothing_new_quick`] walks: a region's.
const QUICK_WALK_MOST: usize = REGION_PAGES;

/// Of a copy's notes `copied` (from page `base`) and `ranged`: the asking under which every page of `[first,
/// last)` was in it, if each was taken ([`nothing_new`]'s floor). `None` if a page was never taken or the range
/// is not the copy's.
fn taken_floor(first: usize, last: usize, base: usize, copied: &[u64], ranged: u64) -> Option<u64> {
    let taken = first.checked_sub(base).and_then(|from| copied.get(from..last.checked_sub(base)?))?;
    // A note at or under the oldest taking (or the whole range's) is covered
    // by every page's own, so a part with nothing newer is not looked at.
    if ranged != 0 {
        return Some(ranged);
    }
    let mut oldest = u64::MAX;
    for &at in taken {
        if at == 0 {
            return None;
        }
        oldest = oldest.min(at);
    }
    Some(oldest)
}

/// Whether no region of pages `[first, last)` has a note newer than `floor` ([`REGION_MAX`]); `false` if the
/// range is too long to look at by region.
fn regions_not_newer(first: usize, last: usize, floor: u64) -> bool {
    regions_of(&REGION_MAX, first, last).is_some_and(|mut regions| regions.all(|(newest, ..)| newest <= floor))
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<(usize, u64)> = Vec::new();
        for (page, write) in pages {
            let last = seen.get(&page).copied();
            if last.is_some_and(|last| last >= write) || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            new.push((page, last.unwrap_or(0)));
        }
        // Of a page taken before, the parts written since, where they are
        // known (`VEXPORT_TAKE_PARTS=0`: the page).
        let parts = if crate::toggled!("VEXPORT_TAKE_PARTS") { parts_written(&new) } else { vec![WHOLE; new.len()] };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (&(page, last), &parts) in new.iter().zip(&parts) {
            let mut parts = if last == 0 { WHOLE } else { parts };
            while parts != 0 {
                let first = parts.trailing_zeros() as usize;
                let past = first + (!(parts >> first)).trailing_zeros() as usize;
                parts &= if past >= PARTS { 0 } else { u16::MAX << past };
                let (start, end) = ((page * PAGE + first * KERNEL_PAGE).max(from), (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to));
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some((_, last)) if *last == start => *last = end,
                    _ => ranges.push((start, end)),
                }
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the refreshes of host copies go the light way
/// (`VEXPORT_LIGHT_REFRESH=0`: as before): view memory nothing wrote since
/// it was last asked about is known by its bits ([`PUBLISHED`]), a copy
/// nothing of whose range changed is told so before any thread is woken
/// for it (`crate::host`, `Shadow::nothing_new`), and the ends of a range,
/// pages the range holds in part, are not copied again at every refresh
/// (`Shadow::copy_stale`).
///
/// A frame asked about view memory some 1,500 times, for nearly all of it
/// to hear that nothing was written, on up to seven threads at once, each
/// asking under the guards' one lock and behind [`ASKING`]'s: 94 ms a frame
/// of all threads' time (run record-1), most of it waiting.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// Renderer port #6 (`VEXPORT_PORT_GUARD=1`, off by default; read here, and
/// A/B-able in one run with `VEXPORT_AB=<s>,VEXPORT_PORT_GUARD`): the guards'
/// one lock no longer makes the title's write faults, and the refreshes'
/// looks at view memory, wait for one another.
///
/// What it was (run best-1, Series S, ports 1, 2 and 5 on): some 350 write
/// faults a frame, each taking [`GUARDS`] alone to give one block its write
/// access back, and some 220 refreshes a frame guarding view memory block by
/// block under the same lock (every `VirtualProtect` of theirs under it):
/// 450 waits for the lock, 58-62 ms a frame of all threads' time, 20 of it the
/// refreshes' (2.5-4.5 ms of the submitting thread's), the rest the title's
/// threads, mostly queued behind one another.
///
/// What it is with the switch: [`GUARDS`] is a lock for readers and one
/// writer. The sets of blocks in it are of atomic words, so what changes a
/// block's state needs no lock of all of them: a block's own claim does
/// ([`BUSY`]). A fault, a refresh guarding its range and a block made known
/// by its bits ([`publish`]) take the lock shared and the claims of the
/// blocks they change, so they wait only for those who change the same
/// block (a `VirtualProtect` of it) and for the few things that still take
/// the lock alone (a mapping changed, a kernel read, memory freed, the holes
/// looked at, ...), which take no claims: holding the lock alone, nobody
/// holds one. Who waits for a claim holds no other claim, or only claims of
/// lower blocks (faults take theirs in order); who holds claims and wants
/// more only tries for them (a refresh: what it cannot claim it leaves as it
/// is, written, told so at the next asking), so no two wait for each other.
///
/// Also with the switch:
/// - a block the title writes again soon after each time it was taken rests
///   longer ([`hot_rest`]; `VEXPORT_GUARD_HOT=0`: 3 ms as before);
/// - view memory is not asked of the kernel, which refuses it
///   ([`VIEWS`]; ~300 refused askings a frame).
pub(crate) fn port_guard() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VEXPORT_PORT_GUARD") {
        return on;
    }
    #[cfg(test)]
    if PORT_GUARD_IN_TEST.get() {
        return true;
    }
    // Read here: the switch of renderer port #6.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VEXPORT_PORT_GUARD").is_ok_and(|v| v.trim() == "1"))
}

/// With renderer port #6: whether a submission's look at which refreshes
/// copy nothing (`Shadow::nothing_new`, before the threads are woken for the
/// others) is made on the threads beside the submitting one, as it already
/// was for more than 256 refreshes (`VEXPORT_PORT_GUARD_PLAN=0`: on the
/// submitting thread, as before; A/B-able by that name).
///
/// A look walks the journal's every page ever written in the range; one
/// submission a frame spent up to 6 ms in it alone, the six threads beside it
/// idle (runs lane-1, guard-3).
pub(crate) fn port_guard_plan() -> bool {
    if !port_guard() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VEXPORT_PORT_GUARD_PLAN") {
        return on;
    }
    // Read here: renderer port #6's planning beside the submitting thread.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_PORT_GUARD_PLAN").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    /// [`hot_rest`] in milliseconds, for what this thread does (0: as set).
    pub(crate) static HOT_IN_TEST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// [`port_guard`], for what this thread does.
    pub(crate) static PORT_GUARD_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// How long this thread's refreshes wait between their look at a run and
    /// their claims of it ([`protect_claimed`]): a race made wide.
    static CLAIM_PAUSE_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// Spins for `pause`.
#[cfg(test)]
fn spin_for(pause: std::time::Duration) {
    let began = std::time::Instant::now();
    while began.elapsed() < pause {
        std::hint::spin_loop();
    }
}

/// The blocks a thread holding [`GUARDS`] shared is changing the state of
/// (renderer port #6, [`port_guard`]): a bit each, set by who changes it
/// ([`Claims`]).
static BUSY: Bits = Bits::new();

/// Claims of blocks ([`BUSY`]), let go when dropped.
struct Claims(Vec<usize>);

impl Claims {
    /// The claims of `blocks` (in order, each once), waited for one after
    /// the other: who waits holds only claims of lower blocks.
    fn wait_for(blocks: &[usize]) -> Claims {
        debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
        let mut spun = 0u64;
        // (Timed only once a claim was found taken: the clock costs more than an untaken claim.)
        #[cfg(feature = "diagnostics")]
        let mut waiting: Option<std::time::Instant> = None;
        for &block in blocks {
            let mut tries = 0u32;
            while !BUSY.try_set(block) {
                #[cfg(feature = "diagnostics")]
                waiting.get_or_insert_with(std::time::Instant::now);
                tries += 1;
                spun += 1;
                if tries < 64 {
                    std::hint::spin_loop();
                } else {
                    // Another thread's `VirtualProtect` of the block.
                    std::thread::yield_now();
                }
            }
        }
        if spun != 0 {
            port6_count(P6_CLAIM_SPINS, spun);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(began) = waiting {
            part_since(rp::CLAIM_NS, began);
        }
        Claims(blocks.to_vec())
    }

    /// The claim of `block` if it is free; nothing waited for.
    fn try_one(&mut self, block: usize) -> bool {
        let got = BUSY.try_set(block);
        if got {
            self.0.push(block);
        } else {
            port6_count(P6_CLAIMS_MISSED, 1);
        }
        got
    }

    fn none() -> Claims {
        Claims(Vec::new())
    }

    fn holds(&self, block: usize) -> bool {
        self.0.contains(&block)
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        for &block in &self.0 {
            BUSY.clear(block);
        }
    }
}

/// Renderer port #6's counts since the last line: faults opened under the
/// shared lock; nanoseconds they waited for the lock; refreshes' guards
/// done shared; blocks a refresh could not claim (left written); spins for
/// claims; blocks rested longer for being hot; kernel askings left out for
/// view memory; blocks found hot; file reads' openings ([`writing`],
/// [`kernel_writing`]) made with the guards shared and with them alone
/// ([`kernel_quick`]).
static PORT6: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
const P6_FAULTS: usize = 0;
const P6_FAULT_WAIT_NS: usize = 1;
const P6_GUARDS: usize = 2;
const P6_CLAIMS_MISSED: usize = 3;
const P6_CLAIM_SPINS: usize = 4;
const P6_RESTED_HOT: usize = 5;
const P6_NOT_ASKED: usize = 6;
const P6_HOT: usize = 7;
const P6_FILE_QUICK: usize = 8;
const P6_FILE_ALONE: usize = 9;

fn port6_count(what: usize, n: u64) {
    PORT6[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Renderer port #6's line of the frame lines, per frame.
pub(crate) fn port_guard_line(frames: f64) {
    stay::line(frames);
    churn_line(frames);
    let n: Vec<f64> = PORT6.iter().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames).collect();
    if !port_guard() && n.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "renderer port 6 (VEXPORT_PORT_GUARD=1) per frame: faults opened under the shared lock {:.1} ({:.2} ms waiting for it), \
         refreshes' guards done shared {:.1}, blocks left written for want of their claim {:.1}, spins for claims {:.0}; \
         blocks found hot {:.1}, rests longer for it {:.1} (VEXPORT_GUARD_HOT); kernel askings left out for view memory {:.1}; \
         file reads opened with the lock shared {:.1}, held alone {:.1} (VEXPORT_KERNEL_QUICK)",
        n[P6_FAULTS],
        n[P6_FAULT_WAIT_NS] / 1e6,
        n[P6_GUARDS],
        n[P6_CLAIMS_MISSED],
        n[P6_CLAIM_SPINS],
        n[P6_HOT],
        n[P6_RESTED_HOT],
        n[P6_NOT_ASKED],
        n[P6_FILE_QUICK],
        n[P6_FILE_ALONE],
    );
}

/// The guards' churn line of the frame lines, per frame (nothing while neither cut did anything):
/// [`alias_runs`]'s runs and [`one_hold`]'s holds kept.
fn churn_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let runs: Vec<u64> = ALIAS_RUN_COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    let holds: Vec<u64> = ONE_HOLD_COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    if runs.iter().chain(&holds).all(|&n| n == 0) {
        return;
    }
    let per = |n: u64| n as f64 / frames.max(1.0);
    tracing::info!(
        "the guards' churn per frame: other views made read-only by runs (VEXPORT_GUARD_ALIAS_RUNS) {:.1} runs of {:.1} \
         blocks ({:.1} changes of protection left out), {:.1} runs block by block after all; askings that kept the \
         guards' lock from their look to their changes (VEXPORT_GUARD_ONE_HOLD) {:.1} (a taking of it left out each)",
        per(runs[0]),
        per(runs[1]),
        per(runs[1].saturating_sub(runs[0])),
        per(runs[2]),
        per(holds[0]),
    );
}

/// Whether an asking of view memory with renderer port #6 keeps its shared
/// hold of the guards' lock from its look at the range to its changes, where
/// the look found blocks written and no hole to ask Windows about
/// (`crate::policy::Strategy::GuardOneHold`, `VEXPORT_GUARD_ONE_HOLD`; on
/// unless `0`).
///
/// It took the lock shared twice: for the look, and again for the changes.
/// The lock lets readers wait while a thread waits to hold it alone (a view
/// mapped or unmapped, memory freed, a file read), so each taking could wait
/// behind one: 4.4 ms a frame of all threads' time waiting for the guards in
/// gameplay (play-1201-210317). Kept, what the look saw cannot change before
/// the changes either.
fn one_hold() -> bool {
    #[cfg(test)]
    if let Some(on) = ONE_HOLD_IN_TEST.get() {
        return on;
    }
    crate::policy::on(crate::policy::Strategy::GuardOneHold)
}

#[cfg(test)]
thread_local! {
    /// [`one_hold`] for what this thread does (`None`: the policy's).
    static ONE_HOLD_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Since the last line ([`churn_line`]): askings that kept their hold ([`one_hold`]).
static ONE_HOLD_COUNTS: [std::sync::atomic::AtomicU64; 1] = [const { std::sync::atomic::AtomicU64::new(0) }; 1];

/// The blocks known to be view memory (renderer port #6): guarded by us
/// once, or found a view by [`guard`]. The kernel refuses to ask about them
/// (its write watch is not kept for views), and with the switch such a
/// range goes to the guards at once. Forgotten when the memory is unmapped
/// or freed; a block wrongly here is only looked at by the guards, which
/// find it no view ([`is_view`]) and say the range is not watched.
static VIEWS: Bits = Bits::new();

/// Whether a block of `[first, last)` is known view memory and the kernel
/// need not be asked ([`VIEWS`]).
fn known_views(first: usize, last: usize) -> bool {
    port_guard() && light() && VIEWS.any(first, last)
}

/// A bit per block of the address space, in pieces made when first needed
/// and never let go.
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    fn set(&self, block: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % Bits::WORDS].fetch_or(1 << (block % 64), SeqCst);
        }
    }

    /// Sets it if it was not set: whether it was not.
    fn try_set(&self, block: usize) -> bool {
        self.set_was(block) == Some(false)
    }

    /// Sets it; whether it was set before (`None`: out of the address space).
    fn set_was(&self, block: usize) -> Option<bool> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let place = self.0.get(word / Bits::WORDS)?;
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        let bit = 1 << (block % 64);
        self.piece(word).map(|piece| piece[word % Bits::WORDS].fetch_or(bit, SeqCst) & bit != 0)
    }

    /// Whether it was set; it is not now.
    fn clear_was(&self, block: usize) -> bool {
        let word = block / 64;
        let bit = 1 << (block % 64);
        self.piece(word)
            .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
    }

    /// Those set of `[first, last)`, in order (`last` at most the address
    /// space's end).
    fn set_in(&self, first: usize, last: usize) -> impl Iterator<Item = usize> + '_ {
        let last = last.min(Bits::PIECES * Bits::WORDS * 64).max(first);
        let mut word = first / 64;
        let end = last.div_ceil(64);
        let mut bits = 0u64;
        std::iter::from_fn(move || {
            loop {
                if bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    return Some((word - 1) * 64 + bit);
                }
                if word >= end {
                    return None;
                }
                match self.piece(word) {
                    Some(piece) => {
                        bits = piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & in_word(word * 64, first, last);
                        word += 1;
                    }
                    None => word = (word / Bits::WORDS + 1) * Bits::WORDS,
                }
            }
        })
    }

    /// How many are set.
    fn count(&self) -> usize {
        self.0
            .iter()
            .filter_map(|p| {
                // SAFETY: null, or a piece made by `set`, which is never freed.
                unsafe { p.load(std::sync::atomic::Ordering::Acquire).as_ref() }
            })
            .map(|piece| piece.iter().map(|w| w.load(std::sync::atomic::Ordering::SeqCst).count_ones() as usize).sum::<usize>())
            .sum()
    }

    /// Sixty-four of them.
    fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Whether it was set, and is no more.
    fn take(&self, block: usize) -> bool {
        self.any(block, block + 1) && {
            let (word, bit) = (block / 64, 1 << (block % 64));
            self.piece(word)
                .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
        }
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            piece[word % Bits::WORDS].fetch_and(!(1 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Whether a bit of `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                        return true;
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// The blocks that are read-only by our hand, not written since, and of
/// which the journal holds every write from before that: for those, what
/// [`writes`] answers is in the journal, and neither the kernel, nor the
/// guards' lock, nor [`ASKING`] need be asked.
///
/// Why that is so: a block's bit is set under the guards' lock while the
/// block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found ([`publish`]). It is cleared under the same
/// lock, before the block becomes writable again ([`open`]) or is forgotten
/// ([`title_memory_remapped`]). So while the bit is set nothing can have
/// written the block through this address, and who sees the bit and looks
/// at the journal after that finds every earlier write in it. A write that
/// comes while the bit is looked at is no different from one that comes just
/// after an asking: the next asking finds the block open.
///
/// So too for the blocks of placeholders that were copied as zeros
/// (`Guards::held`): nothing can be there before the runtime maps it, and
/// it tells of that ([`title_memory_remapped`]) before the title is.
static PUBLISHED: Bits = Bits::new();

/// The blocks read-only by our hand, or about to be: set under the guards'
/// lock ahead of the protection, cleared under it when the block is open
/// again. Who finds none set has no guard to open and need not wait for the
/// lock ([`writing`]): some 700 pieces a frame are landed in memory that is
/// no view.
static PROTECTED: Bits = Bits::new();

/// The blocks the title's bytes were put in beside their guards
/// ([`put_beside`]) and that no asking has told as written since. Such a
/// block is as it was else: read-only, clean, and an asking that finds its
/// bit here takes the bit and tells it as written.
///
/// The bit is set when the bytes are in, at every view of the page, and
/// [`PUBLISHED`]'s is cleared after that. So an asking either finds the bit
/// or came before the title's thread went on from its write; and who takes
/// the bit reads the bytes after.
static BESIDE: Bits = Bits::new();

/// How much was put into a block beside its guard since it was last told as
/// written (`crate::titlewrite::MOST`), by a few bits of its number.
static PUT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn put_count(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &PUT[block % PUT.len()]
}

/// Whether [`put_beside`] put it there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Beside {
    Done,
    /// The block has had its share.
    Full,
    /// Not guarded, or there is no other way to its page, or the runtime is
    /// changing a mapping.
    Cannot,
}

/// Whether a block of `[at, at + len)` is (or is about to be) read-only by
/// our hand. `len` is not 0.
#[inline]
pub(crate) fn guards_any(at: usize, len: usize) -> bool {
    PROTECTED.any(at / BLOCK, (at.saturating_add(len) - 1) / BLOCK + 1)
}

/// The title's bytes for a guarded block, put in by `put` at our own view of
/// the same page: it is given what to add to an address of the block (as by
/// `wrapping_add`). `weight`: how much of the block's share it is.
pub(crate) fn put_beside(block: usize, weight: u32, put: impl FnOnce(usize)) -> Beside {
    use std::sync::atomic::Ordering::Relaxed;
    if !light() || !view_guard() || !PROTECTED.any(block, block + 1) {
        return Beside::Cannot;
    }
    let count = put_count(block);
    if count.load(Relaxed) + weight > crate::titlewrite::MOST {
        return Beside::Full;
    }
    // No mapping changes until all is told: a view of the page that came
    // after the look at them would not be.
    let Some(_reading) = title_memory_reading_now() else {
        return Beside::Cannot;
    };
    let Some((page, shown)) = crate::inplace::beside_page(block * BLOCK) else {
        return Beside::Cannot;
    };
    put(page.wrapping_sub(block * BLOCK));
    count.fetch_add(weight, Relaxed);
    for view in shown.iter().filter(|&&view| view != 0) {
        BESIDE.set(view / BLOCK);
    }
    for view in shown.iter().filter(|&&view| view != 0) {
        PUBLISHED.clear(view / BLOCK);
    }
    Beside::Done
}

/// A faulting store of the title's leaves `block` as it is: whether it may be
/// left out (until that has been so often, since the block was taken, that
/// the faults cost more than opening it).
pub(crate) fn nothing_put(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let count = put_count(block);
    count.load(Relaxed) < crate::titlewrite::MOST && count.fetch_add(1, Relaxed) < crate::titlewrite::MOST
}

/// The title is about to write block by block around `at`: as by a fault.
pub(crate) fn opened_for_writing(at: usize) {
    open_faulted(at);
}

/// Opens the guarded block at `at` for a write of the title's that faulted
/// there (or is about to be made), and notes it opened: how many blocks were
/// opened (0: it was not guarded, or another thread opened it first), and how
/// long the guards' lock was waited for.
///
/// With renderer port #6 the lock is taken shared and the claims of the block
/// and of its page's other views are waited for, in order: the block's state
/// is changed by nobody else meanwhile, and other faults go on beside this.
fn open_faulted(at: usize) -> (usize, std::time::Duration) {
    let block = at / BLOCK;
    let began = std::time::Instant::now();
    if !port_guard() {
        let g = guards();
        let waited = began.elapsed();
        let opened = open(&g, at, at + 1);
        if opened != 0 {
            g.opened(block);
        }
        return (opened, waited);
    }
    let g = guards_shared();
    let waited = began.elapsed();
    port6_count(P6_FAULT_WAIT_NS, waited.as_nanos() as u64);
    let mut views: Vec<usize> = vec![block];
    loop {
        let _claims = Claims::wait_for(&views);
        if !g.protected.contains(block) {
            return (0, waited);
        }
        let given = if g.aliased.contains(block) {
            // (The views as the table has them now, as `open` looks them up;
            // a view mapped after this opens what is guarded of the page
            // again, holding the lock alone: `views_mapped`.)
            let mut now: Vec<usize> = crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect();
            now.push(block);
            now.sort_unstable();
            now.dedup();
            if now.iter().any(|b| views.binary_search(b).is_err()) {
                // Their claims too, in order: again.
                views = now;
                continue;
            }
            Some(now)
        } else {
            None
        };
        let opened = open_given(&g, at, at + 1, given.as_deref());
        if opened != 0 {
            g.opened(block);
            port6_count(P6_FAULTS, 1);
        }
        return (opened, waited);
    }
}

/// An asking made blocks of `pages` clean and noted them in the journal.
fn publish(pages: &[usize]) {
    if port_guard() {
        // A block's claim while its bit is set: a fault opening it meanwhile
        // clears the bit after this sets it, never before.
        let g = guards_shared();
        for &page in pages {
            let _claim = Claims::wait_for(&[page]);
            if g.clean.contains(page) || g.held.contains(page) {
                PUBLISHED.set(page);
                if BESIDE.any(page, page + 1) {
                    PUBLISHED.clear(page);
                }
            }
        }
        return;
    }
    let g = guards();
    for &page in pages {
        if g.clean.contains(page) || g.held.contains(page) {
            PUBLISHED.set(page);
            // (Put there since: whoever did clears the bit after this is
            // set, or its own bit is found here.)
            if BESIDE.any(page, page + 1) {
                PUBLISHED.clear(page);
            }
        }
    }
}

/// Whether placeholders are known for what they are (`VEXPORT_KNOWN_HOLES=0`:
/// every hole is looked at at every asking, as before).
///
/// Most ranges asked about have holes, reservations the title maps its pages
/// into as it streams (231,000 regions, 1,125 of a frame's 1,530 asked view
/// ranges, run next1-1). Such a range was never known whole: each asking put
/// a question to Windows for each of its holes, under the guards' lock, and
/// 111 ms a frame of all threads' time went into waiting for that lock.
fn known_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_KNOWN_HOLES").is_none_or(|v| v != "0") && light())
}

/// Whether `block` lies in a placeholder: a reservation in which pages come
/// to be only by mapping a view (or an allocation) in its place, which an
/// ordinary commit cannot do.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk).
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    // (Class 3 answers with the kind of memory in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The runtime gave the title memory at `[at, at + len)`, allocated or
/// committed: what was known of holes there is asked again.
pub fn title_memory_allocated(at: usize, len: usize) {
    if len == 0 || !known_holes() {
        return;
    }
    let g = guards();
    let blocks: Vec<usize> = g.held.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).collect();
    for block in blocks {
        g.held.remove(block);
        PUBLISHED.clear(block);
    }
}

/// Once a frame: a hundredth of the known holes are looked at, in case one
/// was filled with nobody telling ([`title_memory_allocated`],
/// [`title_memory_remapped`]), which no title we know does.
pub(crate) fn look_at_holes() {
    const PARTS: usize = 100;
    if !known_holes() {
        return;
    }
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let blocks: Vec<usize> = {
        let g = guards();
        let from = FROM.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = g.held.range(from..).take(g.held.len() / PARTS + 1).collect();
        FROM.store(part.last().map_or(0, |b| b + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    let mut until = 0;
    for block in blocks {
        if block >= until {
            until = uncommitted_end(block);
        }
        if block >= until {
            // (Or unmapped memory was mapped since the part was taken: told
            // already, and forgotten.)
            let g = guards();
            if g.held.remove(block) {
                PUBLISHED.clear(block);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        address = format_args!("{:#x}", block * BLOCK),
                        "a placeholder of the title's was filled with nobody telling (VEXPORT_KNOWN_HOLES=0 asks every time)"
                    );
                });
            }
        }
    }
}

/// Whether a block of `[start, end)` is view memory read-only by our hand:
/// the kernel keeps no written pages of it and would refuse an asking.
pub(crate) fn guarded(start: usize, end: usize) -> bool {
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether nothing of `[start, end)` can have been written since an asking
/// noted it in the journal ([`PUBLISHED`]).
fn published(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // (In this order: who puts something in beside a guard sets the one bit,
    // then clears the other, which an asking that is publishing the block may
    // just be setting.)
    light() && (PUBLISHED.all(first, last) || published_but_cpu_only(first, last)) && !BESIDE.any(first, last)
}

/// Whether `[first, last)` has blocks left alone as CPU-only memory
/// ([`cpu_only`]: never told written) and every other block of it is
/// published. Their bits are never set (nothing would clear them when the
/// memory goes and another class comes in its place): the classes are looked
/// up at each asking, as the askings themselves do.
fn published_but_cpu_only(first: usize, last: usize) -> bool {
    if !crate::memclass::cpu_only_unguarded() {
        return false;
    }
    let runs = crate::memclass::cpu_only_blocks(first, last, BLOCK);
    if runs.is_empty() {
        return false;
    }
    let mut at = first;
    for &(a, b) in &runs {
        if a > at && !PUBLISHED.all(at, a) {
            return false;
        }
        at = b;
    }
    at >= last || PUBLISHED.all(at, last)
}

/// The blocks of `[first, last)` wholly in CPU-only title memory, as runs in
/// order (`crate::memclass::cpu_only_blocks`), and whether they are left
/// alone (`VEXPORT_CPU_ONLY_UNGUARDED`, `crate::memclass::cpu_only_unguarded`):
/// not asked about, not made read-only, not told written, so the refreshes of
/// copies over them leave them as first taken (no shader reads them: the
/// console's GPU does not map that memory). Without diagnostics none are
/// looked up while the switch is off; with them, to count what it would leave
/// out.
fn cpu_only(first: usize, last: usize) -> (Vec<(usize, usize)>, bool) {
    let on = crate::memclass::cpu_only_unguarded();
    if !on && !cfg!(feature = "diagnostics") {
        return (Vec::new(), false);
    }
    (crate::memclass::cpu_only_blocks(first, last, BLOCK), on)
}

/// Of the 64 blocks from word `word` on, those in `runs`, a bit each.
fn runs_word(runs: &[(usize, usize)], word: usize) -> u64 {
    runs.iter().fold(0, |bits, &(a, b)| bits | in_word(word * 64, a, b))
}

/// Whether `block` lies in one of `runs`.
fn in_runs(runs: &[(usize, usize)], block: usize) -> bool {
    runs.iter().any(|&(a, b)| (a..b).contains(&block))
}

/// `[first, last)` without the runs at its ends (`runs` in order, apart, cut
/// to it): empty if they are all of it.
fn trimmed(first: usize, last: usize, runs: &[(usize, usize)]) -> (usize, usize) {
    let (mut from, mut to) = (first, last);
    for &(a, b) in runs {
        if a <= from && b > from {
            from = b;
        }
    }
    for &(a, b) in runs.iter().rev() {
        if b >= to && a < to {
            to = a;
        }
    }
    (from, to.max(from))
}

/// The bytes of `pages` (by number, with their written parts) that lie in
/// `runs`.
#[cfg(any(test, feature = "diagnostics"))]
fn bytes_in_runs(pages: &[(usize, u16)], runs: &[(usize, usize)]) -> u64 {
    pages.iter().filter(|p| in_runs(runs, p.0)).map(|p| u64::from(p.1.count_ones()) * KERNEL_PAGE as u64).sum()
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
static ASKS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Diagnostics: where a refresh's time goes, counted on the thread that does it, so that the flushes handed
    /// to the helper threads can say it of their refreshes that copy (`crate::host`'s `FlushClock` takes them at
    /// each piece's start and end, [`parts_take`]). Plain data (no destructor: see AGENTS.md's runtime traps).
    /// Indices: [`rp`].
    static REFRESH_PARTS: std::cell::Cell<[u64; rp::N]> = const { std::cell::Cell::new([0; rp::N]) };
}

/// The parts of [`REFRESH_PARTS`].
#[cfg(feature = "diagnostics")]
pub(crate) mod rp {
    /// Nanoseconds in `VirtualProtect` making blocks read-only (a range's own, and other views of its pages).
    pub(crate) const PROTECT_NS: usize = 0;
    /// Those calls.
    pub(crate) const PROTECT_CALLS: usize = 1;
    /// The blocks they made read-only (asked for).
    pub(crate) const PROTECT_BLOCKS: usize = 2;
    /// Nanoseconds waiting for the guards' lock (shared or alone).
    pub(crate) const LOCK_NS: usize = 3;
    /// Nanoseconds waiting for blocks' claims (renderer port #6).
    pub(crate) const CLAIM_NS: usize = 4;
    /// Nanoseconds in the guards' look and re-guard of a range ([`super::guard`]), the above among them.
    pub(crate) const GUARD_NS: usize = 5;
    /// Nanoseconds noting what the guards found in the journal and publishing it (bits of [`super::PUBLISHED`]).
    pub(crate) const NOTE_NS: usize = 6;
    /// Nanoseconds waiting to hold the range asked about ([`super::ASKING`]).
    pub(crate) const HOLD_NS: usize = 7;
    /// Nanoseconds of a refresh's asking (`writes`), all of the above among them.
    pub(crate) const ASK_NS: usize = 8;
    /// Nanoseconds taking title memory into the copy (the copies themselves).
    pub(crate) const COPY_NS: usize = 9;
    /// The bytes taken.
    pub(crate) const COPY_BYTES: usize = 10;
    /// Nanoseconds of a refresh's plan of what to take (`Shadow::copy_stale` but the copies).
    pub(crate) const PLAN_NS: usize = 11;
    /// Askings that went to the guards.
    pub(crate) const GUARDED: usize = 12;
    /// Runs of blocks guarded for several refreshes at once (`crate::policy::Strategy::ReguardRuns`), and the
    /// nanoseconds of them (among the above).
    pub(crate) const RUNS: usize = 13;
    pub(crate) const RUNS_NS: usize = 14;
    pub(crate) const N: usize = 15;
}

/// Adds `n` to part `what` of this thread's [`REFRESH_PARTS`].
#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn part(what: usize, n: u64) {
    REFRESH_PARTS.with(|p| {
        let mut a = p.get();
        a[what] = a[what].wrapping_add(n);
        p.set(a);
    });
}

/// Adds the nanoseconds since `began` to part `what` ([`part`]).
#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn part_since(what: usize, began: std::time::Instant) {
    part(what, began.elapsed().as_nanos() as u64);
}

/// This thread's [`REFRESH_PARTS`], taken (they are 0 after).
#[cfg(feature = "diagnostics")]
pub(crate) fn parts_take() -> [u64; rp::N] {
    REFRESH_PARTS.with(|p| p.replace([0; rp::N]))
}

/// Of [`ASKS`], the nanoseconds all threads waited for the guards' lock, read without taking
/// them (the slow frames' recorder, `crate::host`'s `spikes`; they go back to 0 with [`asks`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn guard_wait_ns() -> u64 {
    ASKS[7].load(std::sync::atomic::Ordering::Relaxed)
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Where a submission's one asking ([`ask_once`]) spends its time on the thread that makes it, and what the
/// asking made beside it ([`beside`]) did, since the last frame line: the parts of [`once`], nanoseconds unless
/// said. Diagnostics only; the frame line of title memory says them ([`once_text`]).
#[cfg(feature = "diagnostics")]
static ONCE: [AtomicU64; once::N] = [const { AtomicU64::new(0) }; once::N];

/// The parts of [`ONCE`]. (Without diagnostics nothing is counted: the names stay for the calls, which do
/// nothing.)
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod once {
    /// Submissions' one askings (a count).
    pub(super) const CALLS: usize = 0;
    /// All of [`super::ask_once`], on the submitting thread.
    pub(super) const WALL: usize = 1;
    /// Ending the asking that stood ([`super::ask_once_end`]).
    pub(super) const END: usize = 2;
    /// Finding what to ask the kernel: the pieces (view memory known by its bits left out), in order, and the
    /// runs of them asked together; and what the asking ahead left to the rest.
    pub(super) const PLAN: usize = 3;
    /// Of [`PLAN`], the runs the other way of `VEXPORT_WC_ASK_TIGHT` would make, for the cost line: diagnostics
    /// only.
    pub(super) const OTHER_WAY: usize = 4;
    /// Waiting until no other thread asks about the same pages ([`super::AskingMany`]).
    pub(super) const HOLD: usize = 5;
    /// In the kernel's `GetWriteWatch` (which resets what it finds), its askings, the KiB asked and the 4 KiB
    /// pages found written.
    pub(super) const KERNEL: usize = 6;
    pub(super) const ASKINGS: usize = 7;
    pub(super) const KIB: usize = 8;
    pub(super) const PAGES: usize = 9;
    /// Reading the kernel's answers into pages and their parts, CPU-only memory looked up (with diagnostics
    /// even with `VEXPORT_CPU_ONLY_UNGUARDED` off, to count what it would leave out).
    pub(super) const READ: usize = 10;
    /// Noting the pages found in the journal, and the ranges and number the asking stands under.
    pub(super) const NOTE: usize = 11;
    /// The counters and class lookups of each kernel asking: diagnostics only.
    pub(super) const BOOKED: usize = 12;
    /// Beside ([`super::beside`]): askings handed to its thread, their pieces, its busy time.
    pub(super) const B_ASKINGS: usize = 13;
    pub(super) const B_PIECES: usize = 14;
    pub(super) const B_BUSY: usize = 15;
    /// Its time in the kernel, its kernel askings, KiB asked, pages found.
    pub(super) const B_KERNEL: usize = 16;
    pub(super) const B_CALLS: usize = 17;
    pub(super) const B_KIB: usize = 18;
    pub(super) const B_PAGES: usize = 19;
    /// Waits for its pieces (all threads, [`super::beside::wait_for`] and `wait_all`): how many, how long.
    pub(super) const B_WAITS: usize = 20;
    pub(super) const B_WAITED: usize = 21;
    /// Of that time, the waits for all of it ([`super::beside::wait_all`]: a new asking, its end, our own writes).
    pub(super) const B_WAITED_ALL: usize = 22;
    /// Askings with the strategy on made here all the same (too few runs to hand over).
    pub(super) const B_HERE: usize = 23;
    pub(super) const N: usize = 24;
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Whether this thread is the one that answers askings made beside ([`beside`]); plain data (no
    /// destructor, `AGENTS.md`: runtime traps).
    static BESIDE_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether what this thread does now is a submission's one asking: made here, or by the thread beside.
#[cfg(feature = "diagnostics")]
fn in_once() -> bool {
    ASKER.try_with(std::cell::Cell::get).is_ok_and(|who| who == crate::memclass::asker::SUBMISSION)
}

/// Now, inside a submission's one asking made on this thread (not beside), for [`once_add`]; `None` otherwise
/// and without diagnostics.
#[inline]
fn once_clock() -> Option<std::time::Instant> {
    #[cfg(feature = "diagnostics")]
    if in_once() && !BESIDE_THREAD.try_with(std::cell::Cell::get).unwrap_or(false) {
        return Some(std::time::Instant::now());
    }
    None
}

/// Adds the time since `since` ([`once_clock`]) to part `what` of [`ONCE`].
#[inline]
fn once_add(what: usize, since: Option<std::time::Instant>) {
    #[cfg(feature = "diagnostics")]
    if let Some(since) = since {
        ONCE[what].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, since);
}

/// Adds `n` to part `what` of [`ONCE`] (diagnostics; nothing without).
#[inline]
fn once_count(what: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    ONCE[what].fetch_add(n, Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, n);
}

/// A kernel asking of `kib` KiB took `kernel_ns` and found `pages`; `rest`: the diagnostics' bookkeeping after
/// it and the reading of its answer (`None`: it failed). Counted for a submission's one asking, here or beside.
#[cfg(feature = "diagnostics")]
fn once_kernel(kernel_ns: u64, kib: u64, pages: u64, rest: Option<(u64, u64)>) {
    if !in_once() {
        return;
    }
    if BESIDE_THREAD.try_with(std::cell::Cell::get).unwrap_or(false) {
        for (what, n) in [(once::B_KERNEL, kernel_ns), (once::B_CALLS, 1), (once::B_KIB, kib), (once::B_PAGES, pages)] {
            once_count(what, n);
        }
        return;
    }
    let (booked, read) = rest.unwrap_or((0, 0));
    for (what, n) in [
        (once::KERNEL, kernel_ns),
        (once::ASKINGS, 1),
        (once::KIB, kib),
        (once::PAGES, pages),
        (once::BOOKED, booked),
        (once::READ, read),
    ] {
        once_count(what, n);
    }
}

/// What the frame line of title memory says, appended, of a submission's one asking over `frames` ([`ONCE`],
/// taken): where its time on the submitting thread went, and what was asked beside it.
#[cfg(feature = "diagnostics")]
pub(crate) fn once_text(frames: f64) -> String {
    let n: [u64; once::N] = std::array::from_fn(|i| ONCE[i].swap(0, Ordering::Relaxed));
    once_text_of(&n, frames, beside::on())
}

/// [`once_text`] of counts `n`; `beside`: whether the strategy is on now.
#[cfg(any(test, feature = "diagnostics"))]
fn once_text_of(n: &[u64; once::N], frames: f64, beside: bool) -> String {
    let frames = frames.max(1e-9);
    let ms = |i: usize| n[i] as f64 / 1e6 / frames;
    let per = |i: usize| n[i] as f64 / frames;
    let parts = [once::END, once::PLAN, once::HOLD, once::KERNEL, once::READ, once::NOTE, once::BOOKED];
    let rest = (n[once::WALL] as f64 - parts.iter().map(|&i| n[i] as f64).sum::<f64>()).max(0.0) / 1e6 / frames;
    format!(
        "; a submission's one asking (watch.rs ask_once), the submitting thread: {:.0} a frame, {:.2} ms: {:.2} ending the \
         one that stood, {:.2} finding the runs ({:.2} of it the other way's, diagnostics only), {:.2} waiting for other \
         askers, {:.2} in {:.0} kernel askings over {:.0} MB ({:.0} pages of 4 KiB found written), {:.2} reading their \
         answers, {:.2} noting them, {:.2} the kernel askings' counters (diagnostics only), {:.2} the rest; beside it \
         (VEXPORT_ASK_BESIDE is {}): {:.0} askings handed over in {:.0} pieces ({:.0} made here, too few runs), the \
         thread beside {:.2} ms busy, {:.2} of it in {:.0} kernel askings over {:.0} MB ({:.0} pages found); {:.0} waits \
         for its pieces, {:.2} ms (all threads), {:.2} ms of them for all of it",
        per(once::CALLS),
        ms(once::WALL),
        ms(once::END),
        ms(once::PLAN),
        ms(once::OTHER_WAY),
        ms(once::HOLD),
        ms(once::KERNEL),
        per(once::ASKINGS),
        per(once::KIB) / 1024.0,
        per(once::PAGES),
        ms(once::READ),
        ms(once::NOTE),
        ms(once::BOOKED),
        rest,
        if beside { "on" } else { "off" },
        per(once::B_ASKINGS),
        per(once::B_PIECES),
        per(once::B_HERE),
        ms(once::B_BUSY),
        ms(once::B_KERNEL),
        per(once::B_CALLS),
        per(once::B_KIB) / 1024.0,
        per(once::B_PAGES),
        per(once::B_WAITS),
        ms(once::B_WAITED),
        ms(once::B_WAITED_ALL),
    )
}

#[cfg(test)]
mod once_text_tests {
    use super::{once, once_text_of};

    /// The parts are said per frame, in milliseconds, MB and counts, and what the parts leave of the asking's
    /// time is "the rest".
    #[test]
    fn the_parts_of_the_one_asking_are_said_per_frame() {
        let mut n = [0u64; once::N];
        n[once::CALLS] = 40;
        n[once::WALL] = 6_000_000;
        n[once::END] = 200_000;
        n[once::PLAN] = 400_000;
        n[once::OTHER_WAY] = 100_000;
        n[once::KERNEL] = 4_000_000;
        n[once::ASKINGS] = 600;
        n[once::KIB] = 2 * 1024 * 1024;
        n[once::PAGES] = 10_000;
        n[once::NOTE] = 600_000;
        n[once::B_BUSY] = 3_000_000;
        let text = once_text_of(&n, 2.0, false);
        assert!(text.starts_with("; a submission's one asking"), "{text}");
        for part in [
            "20 a frame, 3.00 ms: 0.10 ending",
            "0.20 finding the runs (0.05 of it",
            "2.00 in 300 kernel askings over 1024 MB (5000 pages",
            "0.30 noting them",
            "0.40 the rest",
            "(VEXPORT_ASK_BESIDE is off)",
            "the thread beside 1.50 ms busy",
        ] {
            assert!(text.contains(part), "{part:?} not in {text}");
        }
        // Nothing counted: zeros, no division by nothing.
        assert!(once_text_of(&[0; once::N], 0.0, true).contains("0 a frame, 0.00 ms"));
    }
}

/// The guards' lock, the wait for it counted.
#[track_caller]
fn guards_timed() -> Alone {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let g = guards();
    #[cfg(feature = "diagnostics")]
    {
        let ns = started.elapsed().as_nanos() as u64;
        tally(7, ns);
        part(rp::LOCK_NS, ns);
    }
    g
}

/// [`guards_shared`], the wait for it counted.
fn guards_timed_shared() -> std::sync::RwLockReadGuard<'static, Guards> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let g = guards_shared();
    #[cfg(feature = "diagnostics")]
    {
        let ns = started.elapsed().as_nanos() as u64;
        tally(7, ns);
        part(rp::LOCK_NS, ns);
    }
    g
}

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is. Of atomic words (renderer port #6): a thread holding
/// [`GUARDS`] shared changes the bits of the blocks it holds the claims of
/// ([`BUSY`]), while others read and change other blocks' bits of the same
/// words. Who holds the lock alone sees and changes them as before.
struct Blocks(Bits);

impl Blocks {
    /// The blocks of 4 GiB (a piece of [`Bits`]).
    #[cfg(test)]
    const IN_PIECE: usize = Bits::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(Bits::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.word(word)
    }

    fn contains(&self, block: usize) -> bool {
        self.word(block / 64) >> (block % 64) & 1 != 0
    }

    /// Whether it was not there.
    fn insert(&self, block: usize) -> bool {
        self.0.set_was(block) == Some(false)
    }

    /// Whether it was there.
    fn remove(&self, block: usize) -> bool {
        self.0.clear_was(block)
    }

    fn insert_all(&self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    /// Those of `range`, in order.
    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.set_in(first, last)
    }

    fn len(&self) -> usize {
        self.0.count()
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`VEXPORT_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
fn open_one_view() -> bool {
    crate::toggled!("VEXPORT_OPEN_ONE_VIEW")
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`VEXPORT_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("VEXPORT_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("VEXPORT_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

struct Guards {
    /// Blocks we made read-only.
    protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]).
    held: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    foreign: BTreeSet<usize>,
    /// Blocks (first, past the last) the runtime has unmapped in a change
    /// not yet done ([`title_memory_unmapping`]); with those the kernel writes
    /// now ([`KERNEL`]), not in the sets above, and left as they are by
    /// [`guard`], which reports them written ([`Guards::left_alone`]).
    changing: Vec<(usize, usize)>,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    aliased: Blocks,
    /// Blocks opened by a write fault, and when ([`rest`]); and how hot each
    /// is ([`hot_rest`]). Behind a lock of its own: faults note in it holding
    /// [`GUARDS`] shared.
    opened: Mutex<std::collections::HashMap<usize, Opened, std::hash::BuildHasherDefault<PageHash>>>,
}

/// When a write fault opened a block, and how often it had been written again
/// soon after it was taken ([`hot_rest`]).
#[derive(Clone, Copy)]
struct Opened {
    at: std::time::Instant,
    hot: u8,
}

/// How long a block the title writes again soon after each time it is taken
/// rests at most (renderer port #6, `VEXPORT_GUARD_HOT=<ms>`; unset or 0:
/// off, [`rest`] for all). A block opened by a fault within its rest and
/// 50 ms more after it last was rests twice as long the next time, up to
/// this; one that stayed clean longer rests [`rest`] again. Such a block is
/// told as written at every asking while it rests (as a resting block always
/// was), so what is missed is nothing; what it costs is a look at its bytes
/// at every refresh of a copy over it instead of a protection change and a
/// fault each time.
fn hot_rest() -> std::time::Duration {
    #[cfg(test)]
    if HOT_IN_TEST.get() != 0 {
        return std::time::Duration::from_millis(HOT_IN_TEST.get());
    }
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VEXPORT_GUARD_HOT") == Some(false) {
        return std::time::Duration::ZERO;
    }
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VEXPORT_GUARD_HOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(1000)
    });
    if ms == 0 || !port_guard() {
        return std::time::Duration::ZERO;
    }
    std::time::Duration::from_millis(ms)
}

impl Opened {
    /// How long a block opened so rests.
    fn rest(&self, rest: std::time::Duration) -> std::time::Duration {
        if self.hot == 0 || rest.is_zero() {
            return rest;
        }
        let most = hot_rest();
        if most.is_zero() {
            return rest;
        }
        rest.saturating_mul(1 << self.hot.min(16)).min(most.max(rest))
    }
}

impl Guards {
    /// With the lock shared, asked again once the block's claim is held ([`protect_claimed`],
    /// [`protect_alias`]): a kernel write registers its range holding the claims of its blocks
    /// ([`kernel_writing`]).
    fn left_alone(&self, block: usize) -> bool {
        self.changing.iter().any(|&(first, last)| (first..last).contains(&block)) || KERNEL.contains(block)
    }

    /// Whether `block` is left open for now: the title has just written it, or it is GPU read-only memory the
    /// title rewrites often, kept open while compares find it changing ([`keep`], `VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE`).
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        if keep::any() && keep::kept(block) && keep::still(block) {
            if !self.rests_as_usual(block, rest) {
                keep::skipped(block);
            }
            keep::left_open(block, true);
            return true;
        }
        let rests = self.rests_as_usual(block, rest);
        if rests {
            keep::left_open(block, false);
        }
        rests
    }

    /// [`Guards::rests`] by its rest alone ([`rest`], [`hot_rest`]).
    fn rests_as_usual(&self, block: usize, rest: std::time::Duration) -> bool {
        if rest.is_zero() {
            return false;
        }
        let opened = self.opened.lock().unwrap_or_else(|e| e.into_inner());
        opened.get(&block).is_some_and(|o| {
            let elapsed = o.at.elapsed();
            let longer = o.rest(rest);
            if elapsed >= rest && elapsed < longer {
                port6_count(P6_RESTED_HOT, 1);
            }
            elapsed < longer
        })
    }

    /// A write fault opened `block`.
    fn opened(&self, block: usize) {
        const MANY: usize = 1 << 13;
        // Counted by how soon it came again, and kept open if it is GPU read-only memory the title rewrites often
        // (with diagnostics or the strategy only; outside the map's lock).
        keep::faulted(block);
        let rest = rest();
        let mut opened = self.opened.lock().unwrap_or_else(|e| e.into_inner());
        if opened.len() >= MANY {
            let keep = std::time::Duration::from_millis(50).max(hot_rest() + std::time::Duration::from_millis(50));
            opened.retain(|_, o| o.at.elapsed() < keep);
            if opened.len() >= MANY {
                opened.clear();
            }
        }
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        let now = std::time::Instant::now();
        let hot = match opened.get(&block) {
            // Written again within its rest and a little more: hotter.
            Some(o) if !hot_rest().is_zero() && now.duration_since(o.at) < o.rest(rest) + std::time::Duration::from_millis(50) => {
                port6_count(P6_HOT, 1);
                o.hot.saturating_add(1).min(16)
            }
            _ => 0,
        };
        opened.insert(block, Opened { at: now, hot });
    }
}

/// Read by many threads at once with renderer port #6 ([`port_guard`]), held
/// alone otherwise and by what changes more than single blocks' states.
static GUARDS: RwLock<Guards> = RwLock::new(Guards {
    protected: Blocks::new(),
    clean: Blocks::new(),
    absent: Blocks::new(),
    held: Blocks::new(),
    foreign: BTreeSet::new(),
    changing: Vec::new(),
    aliased: Blocks::new(),
    opened: Mutex::new(std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new())),
});

/// The guards, alone.
#[track_caller]
fn guards() -> Alone {
    let g = match GUARDS.try_write() {
        Ok(g) => g,
        Err(_) => waited(3, || GUARDS.write().unwrap_or_else(|e| e.into_inner())),
    };
    Alone {
        g,
        #[cfg(feature = "diagnostics")]
        since: (std::time::Instant::now(), std::panic::Location::caller()),
    }
}

/// Vexport: the guards held alone. With diagnostics, how long and by which line of the runtime is counted when it
/// is let go ([`alone_report`]): in a gameplay frame (session play-1130-183035) refreshes and faults waited 16 to 32
/// ms a frame for the guards while faults waited only 0.02 ms for their shared hold, so the time goes to those
/// that hold them alone, and nothing said which those were.
struct Alone {
    g: std::sync::RwLockWriteGuard<'static, Guards>,
    #[cfg(feature = "diagnostics")]
    since: (std::time::Instant, &'static std::panic::Location<'static>),
}

impl std::ops::Deref for Alone {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        &self.g
    }
}

impl std::ops::DerefMut for Alone {
    fn deref_mut(&mut self) -> &mut Guards {
        &mut self.g
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Alone {
    fn drop(&mut self) {
        let (since, at) = self.since;
        let ns = since.elapsed().as_nanos() as u64;
        let mut held = HELD_ALONE.lock().unwrap_or_else(|e| e.into_inner());
        let entry = held.entry((at.file(), at.line())).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += ns;
    }
}

/// Per line of the runtime that took the guards alone: how many times, and nanoseconds held.
#[cfg(feature = "diagnostics")]
static HELD_ALONE: Mutex<std::collections::BTreeMap<(&'static str, u32), (u64, u64)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// For the memory line: the lines that held the guards alone longest since the last call, per frame over `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn alone_report(frames: f64) -> String {
    let taken = std::mem::take(&mut *HELD_ALONE.lock().unwrap_or_else(|e| e.into_inner()));
    let mut by_time: Vec<_> = taken.into_iter().collect();
    by_time.sort_by(|a, b| b.1.1.cmp(&a.1.1));
    let frames = frames.max(1.0);
    let total: u64 = by_time.iter().map(|(_, (_, ns))| ns).sum();
    let top: Vec<String> = by_time
        .iter()
        .take(6)
        .map(|((file, line), (n, ns))| {
            let file = file.rsplit(['/', '\\']).next().unwrap_or(file);
            format!("{file}:{line} {:.2} ms in {:.1}", *ns as f64 / 1e6 / frames, *n as f64 / frames)
        })
        .collect();
    let [quick, alone] = REMAPS_QUICK.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    format!(
        "{:.2} ms a frame in all; {}; remaps without them held alone {:.1} a frame, with {:.1} (VEXPORT_REMAP_QUICK)",
        total as f64 / 1e6 / frames,
        top.join(", "),
        quick as f64 / frames,
        alone as f64 / frames
    )
}

/// The guards, shared (renderer port #6): what changes a block's state holds
/// its claim ([`Claims`]).
fn guards_shared() -> std::sync::RwLockReadGuard<'static, Guards> {
    if let Ok(g) = GUARDS.try_read() {
        return g;
    }
    waited(3, || GUARDS.read().unwrap_or_else(|e| e.into_inner()))
}

/// The 4 KiB pages of title memory that what shaders wrote was put into,
/// and the frame it last was: in pieces made when first needed and never let
/// go. Some 20,000 pages a frame are noted by the relay and the landing
/// threads: in a map behind one lock that was 309 waits for it and 280 looks
/// at its table in the 40 s of a profile, as many as all else of the landings'
/// notes (run faults-5).
struct Landed([std::sync::atomic::AtomicPtr<LandedPiece>; Landed::PIECES]);

/// Of 256 MiB: the frame (its low 31 bits and one), 0 for never.
type LandedPiece = [std::sync::atomic::AtomicU32; Landed::PAGES];

impl Landed {
    const PAGES: usize = 1 << 16;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 19;

    fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    fn note(&self, page: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<LandedPiece> = Box::new([const { std::sync::atomic::AtomicU32::new(0) }; Landed::PAGES]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[page % Landed::PAGES] };
        let stamp = Landed::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// Whether `page` was noted in a frame from `since` on, up to `now`.
    fn since(&self, page: usize, since: u64, now: u64) -> bool {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return false;
        };
        // SAFETY: null, or a piece, which is never freed.
        let Some(piece) = (unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
            return false;
        };
        let stamp = piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed);
        stamp != 0 && u64::from(Landed::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff) <= now.saturating_sub(since)
    }
}

static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// Which bytes of a 4 KiB page: its 512 cells of 8 bytes, a bit each.
pub(crate) type Cells = [u64; 8];

/// The cells of the bytes `[from, to)` of a page (offsets in it).
pub(crate) fn cells_between(from: usize, to: usize) -> Cells {
    let mut cells = [0u64; 8];
    if from < to {
        for cell in from / 8..=(to.min(KERNEL_PAGE) - 1) / 8 {
            cells[cell / 64] |= 1 << (cell % 64);
        }
    }
    cells
}

/// A page of [`LandedCells`]: the span of frames it was last noted in (its number and one; 0: never; all ones:
/// being turned over), the cells noted in that span and those noted in the span before it.
struct PageCells {
    span: std::sync::atomic::AtomicU32,
    now: [std::sync::atomic::AtomicU64; 8],
    before: [std::sync::atomic::AtomicU64; 8],
}

type CellsPiece = [PageCells; Landed::PAGES];

/// [`Landed`] by cells of 8 bytes: where in a page what shaders wrote was put into title memory, lately. A page
/// says that a shader's write went into it; the title keeps its own constants beside what its shaders write
/// (a ring in the heap the skinning passes write), and by pages those looked written by shaders for as long as
/// a neighbour 16 bytes away was: every copy of the title's into them at its place in a list waited for the
/// flights, 50 to 65 ms of a 110 ms frame (2026-11-27). Pieces of 256 MiB as there, made (all zeros, which the
/// system commits page by page) when a page of theirs is first noted, and never let go.
struct LandedCells([std::sync::atomic::AtomicPtr<CellsPiece>; Landed::PIECES]);

impl LandedCells {
    /// Frames in a span: "lately" is this span and the one before it, 512 to 1,023 frames.
    const SPAN: u64 = 512;

    fn span(frame: u64) -> u32 {
        ((frame / Self::SPAN) as u32 & 0x3fff_ffff) + 1
    }

    fn page(&self, page: usize, make: bool) -> Option<&PageCells> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let place = self.0.get(page / Landed::PAGES)?;
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            if !make {
                return None;
            }
            let layout = std::alloc::Layout::new::<CellsPiece>();
            // SAFETY: a layout of some size; all zeros is a piece no page of which was noted.
            let made = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<CellsPiece>();
            if made.is_null() {
                return None;
            }
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now with this layout, and another thread's is there.
                    unsafe { std::alloc::dealloc(made.cast(), layout) };
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        Some(unsafe { &(&*piece)[page % Landed::PAGES] })
    }

    fn note(&self, page: usize, cells: &Cells, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
        let Some(p) = self.page(page, true) else {
            return;
        };
        let span = Self::span(frame);
        loop {
            let was = p.span.load(Acquire);
            if was == span {
                break;
            }
            if was == u32::MAX {
                std::hint::spin_loop();
                continue;
            }
            if p.span.compare_exchange(was, u32::MAX, AcqRel, Acquire).is_ok() {
                // Turned over: what was noted in the span just before this one is kept as "before".
                for (now, before) in p.now.iter().zip(&p.before) {
                    let noted = now.swap(0, Relaxed);
                    before.store(if was != 0 && was.wrapping_add(1) == span { noted } else { 0 }, Relaxed);
                }
                p.span.store(span, Release);
                break;
            }
        }
        for (now, &more) in p.now.iter().zip(cells) {
            if more != 0 && now.load(Relaxed) & more != more {
                now.fetch_or(more, Relaxed);
            }
        }
    }

    /// Whether one of `cells` of `page` was noted in the span of `frame` or the one before it.
    fn lately(&self, page: usize, cells: &Cells, frame: u64) -> bool {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let Some(p) = self.page(page, false) else {
            return false;
        };
        let span = Self::span(frame);
        let was = p.span.load(Acquire);
        if was == u32::MAX {
            // Being turned over: something is landing there now.
            return true;
        }
        if was == span {
            (0..8).any(|i| (p.now[i].load(Relaxed) | p.before[i].load(Relaxed)) & cells[i] != 0)
        } else if was != 0 && was.wrapping_add(1) == span {
            (0..8).any(|i| p.now[i].load(Relaxed) & cells[i] != 0)
        } else {
            false
        }
    }
}

static LANDED_CELLS: LandedCells = LandedCells([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// What shaders wrote went into title memory in these cells: for each, the 4 KiB page (its number) and the
/// cells in it. Beside the pages' note ([`landing`], [`landed_beside`]), which says no more than the page. The
/// same pages at other addresses are noted as well, as there.
pub(crate) fn landing_cells(pages: &[(usize, Cells)]) {
    let (Some(first), Some(last)) = (pages.iter().map(|p| p.0).min(), pages.iter().map(|p| p.0).max()) else {
        return;
    };
    let frame = crate::frame::current();
    for (page, cells) in pages {
        LANDED_CELLS.note(*page, cells, frame);
    }
    for (block, others) in elsewhere(first * KERNEL_PAGE, (last - first + 1) * KERNEL_PAGE) {
        let block = block / KERNEL_PAGE;
        for (page, cells) in pages.iter().filter(|p| (block..block + BLOCK / KERNEL_PAGE).contains(&p.0)) {
            for other in &others {
                LANDED_CELLS.note(page - block + other / KERNEL_PAGE, cells, frame);
            }
        }
    }
}

/// [`landing_cells`] for every byte of `[at, at + len)`: a caller that does not know which of them change.
pub(crate) fn landing_cells_whole(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let pages: Vec<(usize, Cells)> = (at / KERNEL_PAGE..=(at + len - 1) / KERNEL_PAGE)
        .map(|page| {
            let base = page * KERNEL_PAGE;
            (page, cells_between(at.max(base) - base, (at + len).min(base + KERNEL_PAGE) - base))
        })
        .collect();
    landing_cells(&pages);
}

/// Whether shaders' writes went into bytes of `[at, at + len)` (by cells of 8) in the last 512 to 1,023
/// frames. [`landed_lately`] asks by pages.
pub(crate) fn landed_lately_exact(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let frame = crate::frame::current();
    (at / KERNEL_PAGE..=(at + len - 1) / KERNEL_PAGE).any(|page| {
        let base = page * KERNEL_PAGE;
        let cells = cells_between(at.max(base) - base, (at + len).min(base + KERNEL_PAGE) - base);
        LANDED_CELLS.lately(page, &cells, frame)
    })
}

#[cfg(test)]
mod cells_tests {
    use super::*;

    #[test]
    fn cells_are_the_bytes_of_a_page_by_eights() {
        assert_eq!(cells_between(0, 0), [0; 8]);
        assert_eq!(cells_between(0, 1), [1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(cells_between(7, 9), [3, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(cells_between(8, 16), [2, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(cells_between(4088, 4096), [0, 0, 0, 0, 0, 0, 0, 1 << 63]);
        assert_eq!(cells_between(0, 4096), [u64::MAX; 8]);
    }

    /// The case the cells are for: the title's constants end where a shader's small buffer begins.
    #[test]
    fn a_write_beside_other_bytes_of_the_page_is_not_one_into_them() {
        static NOTED: LandedCells = LandedCells([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let page = 0xd66bb;
        NOTED.note(page, &cells_between(0xe30, 0xe88), 1000);
        // The constants at 0xc00..0xe30, and the shader's bytes.
        assert!(!NOTED.lately(page, &cells_between(0xc00, 0xe30), 1000));
        assert!(NOTED.lately(page, &cells_between(0xe30, 0xe31), 1000));
        assert!(NOTED.lately(page, &cells_between(0xe00, 0xe38), 1000));
        assert!(!NOTED.lately(page, &cells_between(0xe88, 0x1000), 1000));
        assert!(!NOTED.lately(page + 1, &cells_between(0, 0x1000), 1000));
        // Known through the next span of frames, forgotten in the one after.
        assert!(NOTED.lately(page, &cells_between(0xe30, 0xe88), 1000 + LandedCells::SPAN));
        assert!(!NOTED.lately(page, &cells_between(0xe30, 0xe88), 1000 + 2 * LandedCells::SPAN));
        // A note in the next span keeps the one before beside it; one two spans on drops both.
        NOTED.note(page, &cells_between(0x100, 0x108), 1000 + LandedCells::SPAN);
        assert!(NOTED.lately(page, &cells_between(0xe30, 0xe88), 1000 + LandedCells::SPAN));
        assert!(NOTED.lately(page, &cells_between(0x100, 0x108), 1000 + LandedCells::SPAN));
        NOTED.note(page, &cells_between(0x200, 0x208), 1000 + 3 * LandedCells::SPAN);
        assert!(!NOTED.lately(page, &cells_between(0x100, 0x108), 1000 + 3 * LandedCells::SPAN));
        assert!(!NOTED.lately(page, &cells_between(0xe30, 0xe88), 1000 + 3 * LandedCells::SPAN));
        assert!(NOTED.lately(page, &cells_between(0x200, 0x208), 1000 + 3 * LandedCells::SPAN));
    }
}

/// A page's number, spread.
#[derive(Default)]
struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// What shaders wrote is about to go into title memory at `[at, at + len)`.
pub(crate) fn landing(at: usize, len: usize) {
    {
        let frame = crate::frame::current();
        let (first, last) = (at / KERNEL_PAGE, (at + len.max(1) - 1) / KERNEL_PAGE);
        (first..=last).for_each(|page| LANDED.note(page, frame));
        for (block, others) in elsewhere(at, len) {
            let block = block / KERNEL_PAGE;
            let here = first.max(block)..=last.min(block + BLOCK / KERNEL_PAGE - 1);
            for other in others {
                here.clone().for_each(|page| LANDED.note(page - block + other / KERNEL_PAGE, frame));
            }
        }
    }
    writing(at, len);
}


/// What shaders wrote went into title memory through another view of the
/// same pages (`crate::inplace::beside`): `pages` (of 4 KiB, by number)
/// hold some of it, all of them in `spans` (address, bytes).
///
/// Nothing faulted and no guard was opened. A guarded block stays read-only,
/// clean, and known by its bit ([`PUBLISHED`]), all of which say that the
/// title wrote nothing there: our write is an entry of the journal, which
/// every answer about the block comes from, the quick ones and the guards'
/// alike (a block whose guard is off they report anyway). So neither the
/// guards' lock nor a protection is touched here, or by the next refresh.
/// Noted after the bytes are in, never before: a copy that read the block
/// before they were did so with the number of an asking made before that,
/// which is under the one given here, and takes it again; noted before, a
/// copy could read the older bytes with a number above the note's.
///
/// Returns the note's number, and for each 64 KiB block noted the number of
/// the block's last write before (0: none is known).
pub(crate) fn landed_beside(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    let mut before = Vec::with_capacity(spans.len());
    let noted;
    // The same pages at other addresses: copies of the memory there have not
    // what was put in either.
    let elsewhere: Vec<(usize, Vec<usize>)> = spans.iter().flat_map(|&(at, len)| elsewhere(at, len)).collect();
    {
        let frame = crate::frame::current();
        for &page in pages {
            LANDED.note(page, frame);
        }
        for (block, others) in &elsewhere {
            let first = block / KERNEL_PAGE;
            for &page in pages.iter().filter(|&&page| (first..first + BLOCK / KERNEL_PAGE).contains(&page)) {
                others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
            }
        }
    }
    {
        let mut blocks: Vec<(usize, u16)> = Vec::with_capacity(spans.len());
        for &page in pages {
            let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
            match blocks.last_mut() {
                Some((last, parts)) if *last == block => *parts |= part,
                _ => blocks.push((block, part)),
            }
        }
        let others = || elsewhere.iter().flat_map(|(_, others)| others.iter().map(|other| other / PAGE));
        if port_journal() {
            // Renderer port #7: shared, the parts of its pages held.
            let j = journal();
            let mut held = j.notes.hold(shards_of_pages(blocks.iter().map(|b| b.0).chain(others())), true);
            let now = next_asking();
            noted = now;
            for (block, parts) in blocks {
                before.push((block, held.note(block, parts, now)));
            }
            for other in others() {
                held.note(other, WHOLE, now);
            }
            port7_count(P7_SHARED_NOTES, 1);
        } else {
            let mut j = journal_mut();
            let now = next_asking();
            noted = now;
            for (block, parts) in blocks {
                before.push((block, j.notes.note(block, parts, now)));
            }
            for other in others() {
                j.notes.note(other, WHOLE, now);
            }
        }
    }
    for &(at, len) in spans {
        // A placed texture there changes with no descriptor written.
        crate::descriptor::host::remapped(at, len);
    }
    for other in elsewhere.into_iter().flat_map(|(_, others)| others) {
        crate::descriptor::host::remapped(other, BLOCK);
    }
    (noted, before)
}

/// Whether every write of the title's to 64 KiB block `block` so far is in
/// the journal ([`PUBLISHED`]).
pub(crate) fn block_published(block: usize) -> bool {
    published(block * BLOCK, (block + 1) * BLOCK)
}

/// Whether shaders' writes went into a page of `[at, at + len)` in the last
/// `frames` frames.
pub(crate) fn landed_lately(at: usize, len: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).any(|page| LANDED.since(page, now.saturating_sub(frames), now))
}

/// Whether every block of `[at, at + len)` is view memory written since a
/// host copy last took it: guarded then, and the guard is off. (Written by
/// the title, or by us putting a flight's shader writes into it, if not
/// beside the guard, [`landed_beside`].) Not for
/// blocks no copy ever took, which were never guarded: the caller's range
/// lies in a copy a flight was given, which took all of it. (Nor for blocks
/// read-only by way of another view of their page: whether they were written
/// since is not known.)
pub(crate) fn written_since_taken(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    // Vexport: shared. It only looks, and it is asked for each small fill (`VEXPORT_FILL_TITLE`, on in the
    // launcher): taken alone, 1,000 to 2,300 times a frame (session play-1130-212320, `watch.rs` this line), each
    // time making the title's write faults that take the guards shared queue behind it (a waiting writer goes
    // first). What changes these blocks with the guards shared holds their claims, and makes a block
    // protected before it is clean and opens it whole: a look between finds it not written, and the fill waits
    // for its flights, as it would have a moment before.
    let g = guards_shared();
    (at / BLOCK..=(at + len - 1) / BLOCK)
        .all(|b| !g.clean.contains(b) && !g.absent.contains(b) && !g.protected.contains(b))
}

/// Whether every block of `[first, last)` is clean or in `left` (blocks left
/// alone as CPU-only memory, [`cpu_only`]).
fn clean_or_left(g: &Guards, first: usize, last: usize, left: &[(usize, usize)]) -> bool {
    if left.is_empty() {
        return g.clean.range(first..last).count() == last - first;
    }
    (first / 64..last.div_ceil(64)).all(|word| {
        let want = in_word(word * 64, first, last);
        (g.clean.word(word) | runs_word(left, word)) & want == want
    })
}

/// Of blocks left alone as CPU-only memory (`left`), the bits of bytes put in
/// beside a guard ([`BESIDE`]) are taken: no asking tells such a block as
/// written, and the bit would keep its range from being known by its bits.
/// (Only a block read-only as another view of a guarded page has one; that
/// page's other views keep theirs.)
fn left_beside(left: &[(usize, usize)]) {
    for &(a, b) in left {
        if BESIDE.any(a, b) {
            let set: Vec<usize> = BESIDE.set_in(a, b).collect();
            for block in set {
                BESIDE.take(block);
            }
        }
    }
}

/// With the switch off and diagnostics: the blocks of CPU-only memory (`cpu`)
/// an asking tells as `written`, which it would leave alone with it on.
fn would_leave(written: &[usize], cpu: &[(usize, usize)], on: bool) {
    #[cfg(feature = "diagnostics")]
    if !on && !cpu.is_empty() {
        let n = written.iter().filter(|&&block| in_runs(cpu, block)).count();
        crate::memclass::cpu_left(crate::memclass::left::WOULD_BLOCKS, n as u64);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (written, cpu, on);
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
/// Blocks wholly in CPU-only memory are neither guarded nor told written
/// (`VEXPORT_CPU_ONLY_UNGUARDED`, [`cpu_only`]), unless read-only already as
/// another view of a guarded page, which stays so.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VEXPORT_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known = !*ASK.get_or_init(|| std::env::var_os("VEXPORT_GUARD_ASK").is_some_and(|v| v == "1"))
        && (PROTECTED.any(first, first + 1) || {
            // (Renderer port #6: shared, a look only.)
            let of = |g: &Guards| g.protected.contains(first) || g.absent.contains(first);
            if port_guard() { of(&guards_timed_shared()) } else { of(&guards_timed()) }
        });
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    // Blocks wholly in CPU-only memory are left as they are, never told
    // written ([`cpu_only`]); `cpu` with the switch off only to be counted.
    let (cpu, cpu_on) = cpu_only(first, last);
    let left: &[(usize, usize)] = if cpu_on { &cpu } else { &[] };
    left_beside(left);
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Windows is asked with the lock not held (the range is, no
    // other thread asks about it: `ASKING`); what the runtime tells meanwhile
    // takes the block out of the set, and it is looked at as any other.
    // With renderer port #6 and [`one_hold`], the shared hold of the look,
    // kept for the changes where there is no hole to ask Windows about.
    let mut held: Option<std::sync::RwLockReadGuard<'static, Guards>> = None;
    let unsure: Vec<usize> = {
        let of = |g: &Guards| -> Option<Vec<usize>> {
            if clean_or_left(g, first, last, left) && !BESIDE.any(first, last) {
                return None;
            }
            Some(g.absent.range(first..last).filter(|block| !g.held.contains(*block)).collect())
        };
        // (Renderer port #6: shared, a look only. A block a fault opens
        // meanwhile was clean, read-only and unwritten when looked at.)
        let unsure = if port_guard() {
            let g = guards_timed_shared();
            let unsure = of(&g);
            if unsure.as_ref().is_some_and(Vec::is_empty) && one_hold() {
                held = Some(g);
            }
            unsure
        } else {
            of(&guards_timed())
        };
        match unsure {
            Some(unsure) => unsure,
            None => {
                // Nothing written, mapped or new since the range was last taken.
                #[cfg(feature = "diagnostics")]
                tally(3, 1);
                stay::asked(first, last, &[]);
                return Some(Vec::new());
            }
        }
    };
    let mut came: Vec<(usize, bool)> = Vec::new();
    let mut uncommitted_until = first;
    for block in unsure {
        // One question for the blocks of a region.
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block >= uncommitted_until {
            // The hole may have been given up, and its address be the
            // title's heap's, or code's, now: not ours to guard.
            came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
        }
    }
    let rest = rest();
    // Known for a view from now on: renderer port #6 asks the guards at once
    // for it ([`known_views`]), and a flush's re-guards by runs
    // ([`reguard_candidate`]) join only such ranges. (Without the port only
    // the latter reads the bits.)
    if !VIEWS.all(first, last) {
        (first..last).for_each(|block| VIEWS.set(block));
    }
    if port_guard() {
        return Some(guard_shared(first, last, &came, rest, &cpu, cpu_on, held));
    }
    let mut g = guards_timed();
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    for &(block, view) in &came {
        if g.absent.remove(block) && !view {
            g.foreign.insert(block);
        }
    }
    // The range's blocks that are neither clean nor known to be holes (nor
    // left alone as CPU-only memory). A frame asks about some 10 GB of view
    // memory, 150,000 blocks, nearly all clean.
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let known = g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word) | runs_word(left, word);
        written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
    }
    would_leave(&written, &cpu, cpu_on);
    stay::asked(first, last, &written);
    let mut run: Option<(usize, usize)> = None;
    for &block in &written {
        if let Some((from, to)) = run
            && to != block
        {
            protect(&g, from, to);
            run = None;
            // Faults of the title's wait for the lock: each block is done on
            // its own, and looked at anew below.
            drop(g);
            g = guards_timed();
        }
        // Told as written by this, and read by the caller after.
        if BESIDE.take(block) {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if g.protected.contains(block) {
            // Read-only by way of another view of its page, or not clean
            // because one could not be made so. (Or clean, and bytes were put
            // in beside the guard: it stays.)
            if let Some((from, to)) = run.take() {
                protect(&g, from, to);
            }
            if g.clean.contains(block) {
                continue;
            }
            if cover(&g, block, block + 1, None) {
                g.clean.insert(block);
            }
        } else if !g.foreign.contains(&block) && !g.left_alone(block) && !g.rests(block, rest) && !stay::keeps_open(block) {
            run = Some((run.map_or(block, |r| r.0), block + 1));
        } else if let Some((from, to)) = run.take() {
            protect(&g, from, to);
        }
    }
    if let Some((from, to)) = run {
        protect(&g, from, to);
    }
    drop(g);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    Some(written)
}

/// The rest of [`guard`] with renderer port #6: the lock shared, and a
/// block's claim held while its state changes. What a fault opens meanwhile
/// is opened before or after the block's state is looked at and changed,
/// never in between; a block whose claim another holds (a fault, a cover of
/// another range's) is left as it is, written: told so now, and looked at
/// again at the next asking.
///
/// `held`: the shared hold of [`guard`]'s look, kept ([`one_hold`]); only
/// with nothing in `came`, whose blocks take the lock alone.
#[allow(clippy::too_many_arguments)]
fn guard_shared(
    first: usize,
    last: usize,
    came: &[(usize, bool)],
    rest: std::time::Duration,
    cpu: &[(usize, usize)],
    cpu_on: bool,
    mut held: Option<std::sync::RwLockReadGuard<'static, Guards>>,
) -> Vec<usize> {
    let left: &[(usize, usize)] = if cpu_on { cpu } else { &[] };
    debug_assert!(held.is_none() || came.is_empty(), "a shared hold kept for blocks that take the lock alone");
    if !came.is_empty() {
        // (Changes no block's protection: the sets of what is where. Never
        // with a shared hold of this thread's: it would wait for itself.)
        drop(held.take());
        let mut g = guards_timed();
        for &(block, view) in came {
            if g.absent.remove(block) && !view {
                g.foreign.insert(block);
            }
        }
    }
    port6_count(P6_GUARDS, 1);
    let g = match held {
        Some(g) => {
            ONE_HOLD_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            g
        }
        None => guards_timed_shared(),
    };
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let known = g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word) | runs_word(left, word);
        written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
    }
    would_leave(&written, cpu, cpu_on);
    stay::asked(first, last, &written);
    let mut run: Option<(usize, usize)> = None;
    for &block in &written {
        if let Some((from, to)) = run
            && to != block
        {
            protect_claimed(&g, from, to);
            run = None;
        }
        // Told as written by this, and read by the caller after.
        if BESIDE.take(block) {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if g.protected.contains(block) {
            if let Some((from, to)) = run.take() {
                protect_claimed(&g, from, to);
            }
            if g.clean.contains(block) {
                continue;
            }
            // (No other claim is held here.)
            let mut claims = Claims::wait_for(&[block]);
            if g.protected.contains(block) && !g.clean.contains(block) && cover(&g, block, block + 1, Some(&mut claims)) {
                g.clean.insert(block);
            }
        } else if !g.foreign.contains(&block) && !g.left_alone(block) && !g.rests(block, rest) && !stay::keeps_open(block) {
            run = Some((run.map_or(block, |r| r.0), block + 1));
        } else if let Some((from, to)) = run.take() {
            protect_claimed(&g, from, to);
        }
    }
    if let Some((from, to)) = run {
        protect_claimed(&g, from, to);
    }
    drop(g);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    written
}

/// [`protect`] of `[from, to)` with the lock shared: of the blocks whose
/// claims can be had now, each run, its other views' blocks only where their
/// claims can be had too.
///
/// Whether a block is left alone was looked at before its claim was had: a
/// kernel write that registered its range since, holding the range's claims
/// ([`kernel_writing`] with [`kernel_quick`]), is seen by the look made here
/// with the claim held, and such a block is left as it is.
fn protect_claimed(g: &Guards, from: usize, to: usize) {
    #[cfg(test)]
    spin_for(CLAIM_PAUSE_IN_TEST.get());
    let mut claims = Claims::none();
    let mut start = None;
    for block in from..to {
        // (A block claimed and then found left alone stays claimed until the
        // end: `cover` finds it held, and `protect_alias` leaves it too.)
        if claims.try_one(block) && !g.left_alone(block) {
            start.get_or_insert(block);
        } else if let Some(s) = start.take() {
            protect_run(g, s, block, &mut claims);
        }
    }
    if let Some(s) = start {
        protect_run(g, s, to, &mut claims);
    }
}

fn protect_run(g: &Guards, from: usize, to: usize, claims: &mut Claims) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover(g, from, to, Some(claims));
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VEXPORT_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VEXPORT_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VEXPORT_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &Guards, from: usize, to: usize) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover(g, from, to, None);
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VEXPORT_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the blocks `[from, to)`, which are read-only by our hand where they
/// can be: every other view of their pages is made read-only too. Where one
/// cannot be (the kernel writes through it now, or the runtime is changing
/// it), a write through it would not be seen: that block is not clean, and
/// told as written at every asking, until it can. Whether all are covered.
///
/// With the lock shared (renderer port #6), `claims` holds the claims of
/// `[from, to)`'s blocks, and gets those of the other views' blocks it can
/// have now; a view whose block's claim cannot be had is not covered.
fn cover(g: &Guards, from: usize, to: usize, mut claims: Option<&mut Claims>) -> bool {
    let shown = elsewhere(from * BLOCK, (to - from) * BLOCK);
    if shown.iter().map(|(_, others)| others.len()).sum::<usize>() >= 2 && alias_runs() {
        return cover_by_runs(g, shown, claims);
    }
    let mut all = true;
    for (page, others) in shown {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.aliased.insert(block);
        let mut covered = true;
        for other in others {
            covered &= protect_alias(g, other / BLOCK, claims.as_deref_mut());
        }
        if !covered {
            all = false;
            g.clean.remove(block);
        }
    }
    all
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
fn protect_alias(g: &Guards, block: usize, claims: Option<&mut Claims>) -> bool {
    match alias_wants(g, block, claims) {
        None => false,
        Some(true) => true,
        Some(false) => alias_protect_one(g, block),
    }
}

/// What [`protect_alias`] would do with `block` before its change of protection: `None`, leave it (not
/// covered: another holds its claim, or it is left open for now); `Some(true)`, nothing (read-only already);
/// `Some(false)`, make it read-only. Its claim is had, as there.
fn alias_wants(g: &Guards, block: usize, claims: Option<&mut Claims>) -> Option<bool> {
    if let Some(claims) = claims
        && !claims.holds(block)
        && !claims.try_one(block)
    {
        // Another changes it now (a fault opens it): not covered.
        return None;
    }
    g.aliased.insert(block);
    if g.protected.contains(block) {
        return Some(true);
    }
    if g.left_alone(block) || g.rests(block, rest()) || stay::staying(block) {
        return None;
    }
    Some(false)
}

/// Whether the other views of blocks made read-only are made read-only by runs
/// (`crate::policy::Strategy::GuardAliasRuns`, `VEXPORT_GUARD_ALIAS_RUNS`; on unless `0`).
///
/// A run of blocks made read-only at one view of the title's pages has its other views at runs of blocks too
/// (the title maps the same pages at a CPU view and a GPU view, side by side): [`protect_alias`] changed them one
/// block, one `VirtualProtect` (and one shootdown of every core's TLB) at a time, under the guards' lock. In
/// gameplay (2026-12-01) the CPU-only class alone, which is such views, had 25.5 MB a frame made read-only again,
/// some 400 blocks, of the 7.3 ms a frame all threads spent changing protections.
fn alias_runs() -> bool {
    #[cfg(test)]
    if let Some(on) = ALIAS_RUNS_IN_TEST.get() {
        return on;
    }
    crate::policy::on(crate::policy::Strategy::GuardAliasRuns)
}

#[cfg(test)]
thread_local! {
    /// [`alias_runs`] for what this thread does (`None`: the policy's).
    static ALIAS_RUNS_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Since the last line ([`port_guard_line`]): runs of other views made read-only by one change of protection, the
/// blocks in them, and runs done block by block after all (not one region of one view, or the change failed).
static ALIAS_RUN_COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`cover`] with [`alias_runs`]: the same blocks end read-only, noted the same, and the same pages are covered,
/// but the other views that need a change of protection get one per run of touching blocks that is one region of
/// one view ([`alias_protect_run`]).
fn cover_by_runs(g: &Guards, shown: Vec<(usize, Vec<usize>)>, mut claims: Option<&mut Claims>) -> bool {
    // (block, its other views' blocks)
    let mut pages: Vec<(usize, Vec<usize>)> = Vec::with_capacity(shown.len());
    let mut wanted: Vec<usize> = Vec::new();
    let mut left: Vec<usize> = Vec::new();
    for (page, others) in shown {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.aliased.insert(block);
        let others: Vec<usize> = others.into_iter().map(|other| other / BLOCK).collect();
        for &other in &others {
            match alias_wants(g, other, claims.as_deref_mut()) {
                None => left.push(other),
                Some(true) => {}
                Some(false) => wanted.push(other),
            }
        }
        pages.push((block, others));
    }
    wanted.sort_unstable();
    wanted.dedup();
    left.sort_unstable();
    let mut i = 0;
    while i < wanted.len() {
        let mut k = i + 1;
        while k < wanted.len() && wanted[k] == wanted[k - 1] + 1 {
            k += 1;
        }
        alias_protect_run(g, wanted[i], wanted[k - 1] + 1);
        i = k;
    }
    let mut all = true;
    for (block, others) in pages {
        // Covered: each other view read-only now (by us, holding its claim with the lock shared) and not one left
        // as it was for want of its claim or for resting.
        if !others.iter().all(|&other| left.binary_search(&other).is_err() && g.protected.contains(other)) {
            all = false;
            g.clean.remove(block);
        }
    }
    all
}

/// Makes the other views' blocks `[from, to)` read-only, as [`alias_protect_one`] each: by one change of
/// protection where one question to Windows finds them one region (of one view: a region never spans two
/// allocations), committed and all read-write or read-only, so the change's old protection speaks for every block
/// of it; else block by block.
fn alias_protect_run(g: &Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualProtect, VirtualQuery,
    };
    if to - from < 2 {
        (from..to).for_each(|block| {
            alias_protect_one(g, block);
        });
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((from * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    let one_region = n != 0
        && info.BaseAddress as usize == from * BLOCK
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= to * BLOCK
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && matches!(info.Protect, PAGE_READWRITE | PAGE_READONLY);
    if one_region {
        // Ahead of the protection.
        (from..to).for_each(|block| PROTECTED.set(block));
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory, one region of one view; only its protection changes.
        let done = unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READONLY, &mut old) } != 0;
        #[cfg(feature = "diagnostics")]
        {
            let ns = started.elapsed().as_nanos() as u64;
            let n = (to - from) as u64;
            tally(5, n);
            tally(8, ns);
            part(rp::PROTECT_NS, ns);
            part(rp::PROTECT_CALLS, 1);
            part(rp::PROTECT_BLOCKS, n);
            crate::memclass::made_read_only((from * BLOCK) as u64, n * BLOCK as u64, ns);
            (from..to).for_each(|block| crate::memclass::alias_read_only((block * BLOCK) as u64));
        }
        if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            (from..to).for_each(|block| {
                g.protected.insert(block);
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
            });
            ALIAS_RUN_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ALIAS_RUN_COUNTS[1].fetch_add((to - from) as u64, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        if done {
            // Changed under us since the question: as it was (the first block as the change found it, the others
            // as the question did), then block by block.
            let mut was = 0;
            // SAFETY: as above.
            unsafe {
                VirtualProtect(((from + 1) * BLOCK) as *const _, (to - from - 1) * BLOCK, info.Protect, &mut was);
                VirtualProtect((from * BLOCK) as *const _, BLOCK, old, &mut was);
            }
        }
        (from..to).for_each(|block| PROTECTED.clear(block));
    }
    ALIAS_RUN_COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    (from..to).for_each(|block| {
        alias_protect_one(g, block);
    });
}

/// [`protect_alias`]'s change of protection, for a block [`alias_wants`] says is to be made read-only.
fn alias_protect_one(g: &Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    // Ahead of the protection.
    PROTECTED.set(block);
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        let ns = started.elapsed().as_nanos() as u64;
        tally(5, 1);
        tally(8, ns);
        part(rp::PROTECT_NS, ns);
        part(rp::PROTECT_CALLS, 1);
        part(rp::PROTECT_BLOCKS, 1);
        crate::memclass::made_read_only((block * BLOCK) as u64, BLOCK as u64, ns);
        crate::memclass::alias_read_only((block * BLOCK) as u64);
    }
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        #[cfg(feature = "diagnostics")]
        crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    false
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            // What is there is not for us to guard (code, or memory the
            // title protects itself): as it was.
            // SAFETY: as above.
            unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            done = false;
        }
        #[cfg(feature = "diagnostics")]
        {
            let ns = started.elapsed().as_nanos() as u64;
            tally(5, (to - from) as u64);
            tally(8, ns);
            part(rp::PROTECT_NS, ns);
            part(rp::PROTECT_CALLS, 1);
            part(rp::PROTECT_BLOCKS, (to - from) as u64);
            // By the class at the run's start (`crate::memclass`).
            crate::memclass::made_read_only((from * BLOCK) as u64, ((to - from) * BLOCK) as u64, ns);
        }
        done
    };
    let note = |g: &Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    if set(from, to) {
        note(g, from, to);
        return;
    }
    let mut uncommitted_until = from;
    for block in from..to {
        // (Not one question a block of a region that is not there.)
        if block >= uncommitted_until && set(block, block + 1) {
            note(g, block, block + 1);
            continue;
        }
        PROTECTED.clear(block);
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block < uncommitted_until {
            g.absent.insert(block);
            if known_holes() && placeholder(block) {
                g.held.insert(block);
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. The same physical pages at
/// every other view of them are written by that too (the write that faulted,
/// or is ours, `crate::host::copy_mapped`, goes through one view): they are
/// clean no longer, whether they are opened as well ([`open_one_view`]) or
/// not.
fn open(g: &Guards, start: usize, end: usize) -> usize {
    open_given(g, start, end, None)
}

/// [`open`]; `given`: the blocks of the page's views, for a fault opening one
/// block with the lock shared, which holds their claims ([`open_faulted`]).
fn open_given(g: &Guards, start: usize, end: usize, given: Option<&[usize]>) -> usize {
    open_views(g, start, end, |block| match given {
        Some(given) => given.to_vec(),
        None => crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect(),
    })
}

/// [`open`], the blocks of an aliased block's page's views as `views_of` says.
fn open_views(g: &Guards, start: usize, end: usize, views_of: impl Fn(usize) -> Vec<usize>) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    let mut blocks: Vec<usize> = g.protected.range(first..last).collect();
    let here = blocks.len();
    let aliased: Vec<usize> = g.aliased.range(first..last).collect();
    if !aliased.is_empty() {
        let one = open_one_view();
        for block in aliased {
            g.aliased.remove(block);
            let others: Vec<usize> = views_of(block);
            for other in others {
                if one {
                    // Before the first can be written.
                    g.clean.remove(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                g.aliased.remove(other);
                if !(first..last).contains(&other) && g.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    unguard(g, &blocks);
    here
}

/// Whether guarded blocks that follow each other are given write access
/// back by one change of protection (`VEXPORT_UNGUARD_RUNS=0`: a change a
/// block, as before).
///
/// A kernel read into guarded memory, a write of ours or a view mapped
/// beside guarded ones opens every guarded block of its range, under the
/// guards' lock with the title's faults waiting: a change of protection
/// each, and each tells every core to forget the page. Blocks of one view
/// that follow each other take one change. A run that is not of one view
/// (the change fails, and changes nothing) is done block by block.
///
/// What it takes for granted, as [`protect_here`] does for a run it makes
/// read-only: that the first block's protection speaks for the run. Block by
/// block, one that is not as we left it (other memory at its address) keeps
/// its protection; in a run only the first is known, and those behind it
/// are writable afterwards whatever they were. Other memory at a guarded
/// address is another allocation, where the run's change fails; what this
/// does not see is a protection the title changed itself inside a view,
/// behind the run's first block. (After XaviFortes/VIctory-RDNA 8abd367.)
fn unguard_runs() -> bool {
    crate::toggled!("VEXPORT_UNGUARD_RUNS")
}

/// Gives write access back to `blocks`, guarded ones.
fn unguard(g: &Guards, blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    for &block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
    }
    let one = |block: usize| {
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe {
            if VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
                && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
            {
                // Not what we left there: the address is other memory's
                // (code's, say), which keeps its protection.
                VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
            }
        }
        PROTECTED.clear(block);
    };
    if blocks.len() < 2 || !unguard_runs() {
        blocks.iter().copied().for_each(one);
    } else {
        let mut sorted = blocks.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut i = 0;
        while i < sorted.len() {
            let from = sorted[i];
            let mut k = i + 1;
            while k < sorted.len() && sorted[k] == sorted[k - 1] + 1 {
                k += 1;
            }
            let to = sorted[k - 1] + 1;
            i = k;
            if to - from == 1 {
                one(from);
                continue;
            }
            let mut old = 0;
            // SAFETY: blocks we made read-only.
            let done = unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READWRITE, &mut old) } != 0;
            #[cfg(any(test, feature = "diagnostics"))]
            UNGUARD_RUNS[usize::from(!done)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if !done {
                // Not of one view, or not all there: each for itself.
                (from..to).for_each(one);
                continue;
            }
            if !matches!(old, PAGE_READONLY | PAGE_READWRITE) {
                // The first is other memory's, and keeps its protection.
                // SAFETY: as it was.
                unsafe { VirtualProtect((from * BLOCK) as *const _, BLOCK, old, &mut old) };
            }
            (from..to).for_each(|block| PROTECTED.clear(block));
        }
    }
    #[cfg(feature = "diagnostics")]
    if !blocks.is_empty() {
        tally(8, started.elapsed().as_nanos() as u64);
    }
}

/// Diagnostics, since the start: runs of guarded blocks opened by one change
/// of protection ([`unguard_runs`]), and runs it failed for.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) static UNGUARD_RUNS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if !light() || PROTECTED.any(at / BLOCK, last) {
        let opened = if quick_file_read(at / BLOCK, last) {
            port6_count(P6_FILE_QUICK, 1);
            open_claimed(&guards_timed_shared(), at, at.saturating_add(len), || ())
        } else {
            if port_guard() {
                port6_count(P6_FILE_ALONE, 1);
            }
            open(&guards_timed(), at, at.saturating_add(len))
        };
        #[cfg(feature = "diagnostics")]
        {
            tally(6, opened as u64);
            crate::faultbook::note(crate::faultbook::What::Ours, at / BLOCK, last, opened as u64);
        }
        let _ = opened;
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    // Nothing known of them stands while they are left alone; and they are
    // left alone from now on (before they are opened: with the lock shared,
    // holding their claims, which a refresh that would guard one waits for).
    let alone = |g: &Guards| {
        if len != 0 {
            let absent: Vec<usize> = g.absent.range(first..last).collect();
            for block in absent {
                g.absent.remove(block);
                if g.held.remove(block) {
                    PUBLISHED.clear(block);
                }
            }
            KERNEL.add((first, last));
        }
    };
    if quick_file_read(first, last) {
        port6_count(P6_FILE_QUICK, 1);
        let g = guards_timed_shared();
        open_claimed(&g, at, at.saturating_add(len), || alone(&*g));
    } else {
        if port_guard() {
            port6_count(P6_FILE_ALONE, 1);
        }
        let g = guards_timed();
        open(&g, at, at.saturating_add(len));
        alone(&*g);
    }
    crate::descriptor::host::remapped(at, len);
    KernelWrite(first, if len == 0 { first } else { last })
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        // (Its end needs no lock of the guards: from now on a refresh may
        // guard the range again, and one that still finds it left alone
        // leaves a block written, which it is told as.)
        let _alone = if kernel_quick() { None } else { Some(guards()) };
        KERNEL.remove((self.0, self.1));
    }
}

/// Vexport: whether a file read's destination is opened ([`writing`],
/// [`kernel_writing`]) with the guards' lock shared and the claims of its
/// blocks, as a write fault opens one ([`open_faulted`]), and the kernel's
/// ranges are kept by a lock of their own ([`KERNEL`]) (renderer port #6
/// only, and ranges of at most 1,024 blocks; `VEXPORT_KERNEL_QUICK=0`: the
/// guards held alone, as before; A/B-able by that name).
///
/// In gameplay (the frame lines of the run before this, renderer port #6 on)
/// faults opened under the shared lock 300 to 420 times a frame and waited
/// 9.8 to 13.8 ms a frame for it, while the guards were held alone only
/// 0.3 ms a frame in about 150 takes, the most of them by `writing` (0.12 ms
/// in 17.6 a frame) and `kernel_writing` (0.11 ms in 13.8): each such take
/// waits for the refreshes guarding under the shared lock, and every fault
/// queues behind it meanwhile (a waiting writer goes first).
///
/// Why it is safe: what changes a block's state with the lock shared holds
/// its claim ([`Claims`]), so the openings meet the faults and refreshes as
/// two faults meet. The one look made before a claim is had is the refresh's
/// whether a block is left alone ([`guard_shared`]); the kernel's range is
/// registered holding the claims of all its blocks, and that is looked at
/// again with the claim held ([`protect_claimed`], [`protect_alias`]): a
/// refresh that claims a block after the registration sees it, one that
/// claimed it before has guarded it before the opening, which opens it.
/// `absent` and `held` are changed with the lock shared already, under the
/// claims of the blocks ([`protect_here`] from [`protect_run`]), and read
/// with them ([`publish`], [`untracked`]) or as a look whose answer stands for
/// the moment it was made.
fn kernel_quick() -> bool {
    crate::toggled!("VEXPORT_KERNEL_QUICK")
}

/// Whether a file read's opening of blocks `[first, last)` is made without
/// the guards held alone ([`kernel_quick`]).
fn quick_file_read(first: usize, last: usize) -> bool {
    // A long range is left to the guards held alone, as before: its claims
    // would be many (`fread`'s length is saturated).
    first < last && last - first <= 1024 && port_guard() && kernel_quick()
}

/// [`open`] of `[start, end)` with the guards shared: the claims of its
/// blocks, and of every view of the pages of its aliased blocks, are waited
/// for in order, and `first` is done holding them before the opening.
fn open_claimed(g: &Guards, start: usize, end: usize, first: impl FnOnce()) -> usize {
    let (from, to) = (start / BLOCK, end.div_ceil(BLOCK));
    let mut first = Some(first);
    let mut want: Vec<usize> = (from..to).collect();
    loop {
        let _claims = Claims::wait_for(&want);
        // (The views as the table has them now, as `open` looks them up; a
        // view mapped after this opens what is guarded of the page again,
        // holding the lock alone: `views_mapped`.)
        let views: BTreeMap<usize, Vec<usize>> = g
            .aliased
            .range(from..to)
            .map(|block| {
                let mut now: Vec<usize> = crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect();
                now.push(block);
                now.sort_unstable();
                now.dedup();
                (block, now)
            })
            .collect();
        let more = claims_wanted(&want, views.values().flatten().copied());
        if more.len() != want.len() {
            // Their claims too, in order: again.
            want = more;
            continue;
        }
        if let Some(first) = first.take() {
            first();
        }
        return open_views(g, start, end, |block| views.get(&block).cloned().unwrap_or_default());
    }
}

/// `want` (in order, each once) with `more`, in order and each once.
fn claims_wanted(want: &[usize], more: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut all = want.to_vec();
    all.extend(more);
    all.sort_unstable();
    all.dedup();
    all
}

/// The ranges of blocks (first, past the last) the kernel writes now
/// ([`kernel_writing`]): left alone by the refreshes ([`Guards::left_alone`]).
/// Behind a lock of their own, so that a file read is registered with the
/// guards' lock shared ([`kernel_quick`]).
struct KernelRanges {
    ranges: Mutex<Vec<(usize, usize)>>,
    /// How many there are: none, nothing to lock for (asked for each block a
    /// refresh would guard).
    count: std::sync::atomic::AtomicUsize,
}

impl KernelRanges {
    const fn new() -> KernelRanges {
        KernelRanges { ranges: Mutex::new(Vec::new()), count: std::sync::atomic::AtomicUsize::new(0) }
    }

    fn add(&self, range: (usize, usize)) {
        let mut ranges = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        ranges.push(range);
        self.count.store(ranges.len(), Ordering::SeqCst);
    }

    /// One of them, as added.
    fn remove(&self, range: (usize, usize)) {
        let mut ranges = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = ranges.iter().position(|&r| r == range) {
            ranges.swap_remove(i);
        }
        self.count.store(ranges.len(), Ordering::SeqCst);
    }

    fn contains(&self, block: usize) -> bool {
        self.count.load(Ordering::SeqCst) != 0
            && self.ranges.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(first, last)| (first..last).contains(&block))
    }
}

/// [`KernelRanges`].
static KERNEL: KernelRanges = KernelRanges::new();

/// What `VEXPORT_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished;
/// 8, for those finished plain reads only bit 2's look at the textures.
/// Unset: bits 1, 2 and 8. `guards`: bit 1 alone (Vexport's default until
/// 2026-11-26). `0`: nothing, counted only. `1`: bits 1 and 2. `slots`:
/// bit 2 alone. `all`: every bit.
///
/// Bit 1: every run had 10,000 to 50,000 guarded blocks of host copies
/// under such writes, holding the bytes from before; opening them cost
/// nothing seen.
///
/// Bits 2 and 8 (Vexport, after fxceless/victory-fork e4245f3, GPL-3.0):
/// the black skin and faces. A texture picked by index is uploaded when its
/// slot is first looked at; the title often streams its levels in after
/// that, through DirectStorage or a plain read, which no guard sees. The
/// upload kept what was there first - zeros, so black - until the slot was
/// written again, which for characters' skin and clothes may be never.
/// Only slots uploaded before the bytes landed are made due again
/// (`HostHeap::texture_slots_page_written`); one still waiting for its first
/// upload takes whatever is there by then.
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VEXPORT_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("guards") => 1,
        Ok("all") => 15,
        _ => 1 | 2 | 8,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & (4 | 8) == 0 {
            return;
        }
        if mode & 4 == 0 {
            // Bit 8 without bit 4: a finished plain read touches only the
            // placed textures under it; the guards stay as they are.
            crate::descriptor::host::page_written(at, len);
            return;
        }
    }
    {
        let g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again - and are, the pages noted written, which also has the next check
/// guard the new view ([`cover`]).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    if !ranges.iter().any(|&(at, n)| PROTECTED.any(at / BLOCK, (at + n).div_ceil(BLOCK))) {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let g = guards();
    let blocks: Vec<usize> =
        ranges.iter().flat_map(|&(at, n)| g.protected.range(at / BLOCK..(at + n).div_ceil(BLOCK)).collect::<Vec<_>>()).collect();
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
    unguard(&g, &blocks);
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    let mut g = guards();
    // (The view itself too: the part that stays is read-only until then. And
    // all of them told as written before the first is writable.)
    for &other in &others {
        g.clean.remove(other / BLOCK);
        PUBLISHED.clear(other / BLOCK);
    }
    open(&g, at, at.saturating_add(len));
    for other in others {
        open(&g, other, other + BLOCK);
        if CHANGING.get().0 {
            CHANGING.set((true, true));
            g.changing.push((other / BLOCK, other / BLOCK + 1));
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Whether a read in place that names its range ([`title_memory_reading_range`])
/// waits only for the changes of mapping that touch that range
/// (`VEXPORT_REMAP_SPANS=0`: for every change, as before; `VEXPORT_AB` can
/// name it).
///
/// [`MAPPING`] is one lock for all of title memory, and while the world
/// streams the runtime holds it most of the time: the GPU's page mappings come
/// 16 pages to a hold, each page an unmapping and a mapping the kernel takes
/// 0.1 to 3 ms for. Standing at a save with the idle camera (Series X profile,
/// Ryzen 5 7600X, 2026-11-27) that was 5 to 13 ms a frame held and 2 to 7 ms
/// of all threads' texture refreshes waiting; in a run where the title streamed
/// through the measurement, 192 ms a frame held, 352 ms of refreshes waiting
/// and frames of 160 to 580 ms (logs s3-base, s4-thin6). Nearly every refresh
/// that waited was of a texture whose pages the change did not touch: the
/// title maps the pages of the textures that arrive, and the refreshes are of
/// all the textures the frame draws with.
///
/// What a change unmaps for its moment is known before it begins: the views
/// its pages lie in ([`title_memory_remapping_of`]; a page of a longer view
/// takes the whole view away and brings the rest back). A read of memory
/// outside those views meets no gap, so it goes on beside the change. A
/// change that does not say what it touches counts as touching everything.
fn remap_spans() -> bool {
    crate::toggled!("VEXPORT_REMAP_SPANS")
}

/// What changes of mapping touch and what is read in place beside them
/// ([`remap_spans`]).
struct Spans {
    /// The number of the last change that declared its spans.
    last: u64,
    /// Changes under way or waiting to begin: their number, and the spans
    /// (first byte, past the last) they may unmap for their moment.
    changing: Vec<(u64, Vec<(usize, usize)>)>,
    /// Ranges being read in place by readers that named them.
    reading: Vec<(usize, usize)>,
}

impl Spans {
    /// Whether a change touches `[start, end)`.
    fn changes(&self, start: usize, end: usize) -> bool {
        self.changing.iter().any(|(_, of)| of.iter().any(|&(a, b)| a < end && start < b))
    }

    /// Whether a named read is under way in what change `number` touches.
    fn read(&self, number: u64) -> bool {
        self.changing.iter().find(|(n, _)| *n == number).is_some_and(|(_, of)| {
            self.reading.iter().any(|&(start, end)| of.iter().any(|&(a, b)| a < end && start < b))
        })
    }
}

static SPANS: Mutex<Spans> = Mutex::new(Spans { last: 0, changing: Vec::new(), reading: Vec::new() });

/// A change or a named read ended: who waits for it looks again.
static SPANS_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Since the last frame-rate line, of the reads in place that named their
/// range ([`title_memory_reading_range`], with [`remap_spans`]): how many
/// there were, how many went on beside a change under way that did not touch
/// them, and how many waited for one that did.
pub(crate) static SPAN_READS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `of`, in order and with those that touch joined.
fn joined(of: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut sorted: Vec<(usize, usize)> = of.iter().copied().filter(|&(a, b)| a < b).collect();
    sorted.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
    for (a, b) in sorted {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// A change of mapping is to begin that may unmap `of` for its moment: no
/// named read of them begins from now on, and those under way are waited
/// for. Its number, for [`undeclare`].
fn declare(of: &[(usize, usize)]) -> u64 {
    let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    spans.last += 1;
    let number = spans.last;
    spans.changing.push((number, joined(of)));
    while spans.read(number) {
        spans = SPANS_MOVED.wait(spans).unwrap_or_else(|e| e.into_inner());
    }
    number
}

/// Change `number` is done.
fn undeclare(number: u64) {
    let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    spans.changing.retain(|(n, _)| *n != number);
    drop(spans);
    SPANS_MOVED.notify_all();
}

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(
    #[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>,
    std::time::Instant,
    /// The thread's priority before [`remap_boost`] raised it.
    Option<i32>,
    /// Who took it.
    &'static std::panic::Location<'static>,
    /// Its number among the changes that declared what they touch ([`SPANS`]).
    u64,
);

impl Drop for Remapping {
    fn drop(&mut self) {
        // The change is done: what is there now may be guarded.
        if CHANGING.replace((false, false)).1 {
            guards().changing.clear();
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let held = self.1.elapsed().as_micros() as u64;
        REMAP_TIMES[2].fetch_add(held, std::sync::atomic::Ordering::Relaxed);
        REMAP_TIMES[3].fetch_max(held, std::sync::atomic::Ordering::Relaxed);
        if held >= 20_000 {
            // Said at the 1st, 2nd, 4th and so on: where the long holds come from.
            static LONG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = LONG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(n, held_ms = held / 1000, at = %self.3, "a change of mapping held title memory still for long");
            }
        }
        // What it took away is back: named reads of it may begin (the others
        // when the lock goes, right after this).
        undeclare(self.4);
        if let Some(before) = self.2 {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
            // SAFETY: a plain call on this thread.
            unsafe { SetThreadPriority(GetCurrentThread(), before) };
        }
    }
}

/// Whether the thread that changes a mapping runs at the highest priority
/// while it holds title memory still (`VEXPORT_REMAP_BOOST=0`: at its own).
///
/// Every texture refresh waits while a change holds it, and the submitting
/// thread waits for the refreshes. The holds were 0.7-0.8 ms a change in the
/// world's load, the longest single hold 8-22 ms in 5 frame lines out of 5:
/// a scheduler's quantum, which is what a thread that the processor's twelve
/// busy threads take turns with loses when it is put aside (run x33). Raised,
/// the holder is not put aside for a thread of normal priority. The workers
/// that do its system calls ([`remap_worker_priority`]) go with it.
pub fn remap_boost() -> bool {
    crate::toggled!("VEXPORT_REMAP_BOOST")
}

/// Since the last frame-rate line: the changes of mapping the runtime made
/// ([`title_memory_remapping`]), in microseconds the time they waited for
/// the reads in place to end, the time they held title memory still (no
/// read in place began meanwhile), and the longest hold.
pub(crate) static REMAP_TIMES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// This thread holds [`Remapping`]; and put blocks in
    /// [`Guards::changing`].
    static CHANGING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// Returns when the change of a mapping that is under way, if one is, is
/// over (or has been going on for 2 ms): pages it took away for its moment
/// are back. Another may have begun.
pub(crate) fn change_over() {
    let now = changes();
    if now.is_multiple_of(2) {
        return;
    }
    let started = std::time::Instant::now();
    while changes() == now && started.elapsed().as_millis() < 2 {
        for _ in 0..50 {
            std::hint::spin_loop();
        }
    }
}

/// [`changes`], when no change is under way (or one has been for a second).
fn change_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
fn came_back(at: usize, write: bool) -> bool {
    let there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        // (With renderer port #6 as a fault opens it; else as before, with
        // no rest noted for the block.)
        let opened = if port_guard() { open_faulted(at).0 } else { open(&guards(), at, at + 1) };
        opened != 0 || writable(at)
    };
    let before = changes();
    if there() || again_after_change(before, there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // (A page Windows has in memory that can be shared and read is a view's
    // or an image's, and is read at the next try either way; of any other the
    // region says.)
    if page_ask()
        && let Some((PAGE_READONLY | PAGE_READWRITE, true)) = page_protection(at)
    {
        return true;
    }
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    #[cfg(feature = "diagnostics")]
    {
        fault_count(FA_REGIONS, 1);
        fault_count(FA_REGIONS_NS, began.elapsed().as_nanos() as u64);
    }
    n != 0
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
}

/// Title memory that could not be written with what was to go there (what a
/// shader wrote, a title's copy): counted, and said at the 1st, 2nd, 4th, 8th
/// and so on. A page the title unmapped loses nothing by it; a page that is
/// there does.
pub(crate) fn lost(what: &'static str, at: usize, len: usize) {
    static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let there = writable(at);
        tracing::warn!(n, what, at = format_args!("{at:#x}"), len, there, "title memory not written");
    }
}


/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
#[track_caller]
pub fn title_memory_remapping() -> Remapping {
    // Nothing said of what it touches: everything.
    title_memory_remapping_of(&[(0, usize::MAX)])
}

/// [`title_memory_remapping`], for a change that unmaps nothing outside `of`
/// (first byte, past the last) for its moment: every view that holds a page
/// it changes, whole (a page of a longer view takes the view away and brings
/// the rest back). Reads in place that named a range outside `of` go on
/// beside it ([`title_memory_reading_range`]); all others wait as before.
#[track_caller]
pub fn title_memory_remapping_of(of: &[(usize, usize)]) -> Remapping {
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    // Raised before the lock is asked for: once it is asked for, new reads
    // in place wait behind it as well.
    let before = remap_boost().then(|| {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
        };
        // SAFETY: plain calls on this thread.
        unsafe {
            let thread = GetCurrentThread();
            let before = GetThreadPriority(thread);
            if before < THREAD_PRIORITY_HIGHEST {
                SetThreadPriority(thread, THREAD_PRIORITY_HIGHEST);
            }
            before
        }
    });
    let asked = std::time::Instant::now();
    // The named reads of what it touches end first, and none begins; then
    // the reads that named nothing.
    let number = declare(of);
    let changing = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    let got = std::time::Instant::now();
    REMAP_TIMES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    REMAP_TIMES[1].fetch_add((got - asked).as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, false));
    Remapping(
        changing,
        got,
        before.filter(|&b| b < windows_sys::Win32::System::Threading::THREAD_PRIORITY_HIGHEST),
        std::panic::Location::caller(),
        number,
    )
}

/// What a read of a range of title memory in place holds
/// ([`title_memory_reading_range`]).
pub enum RangeReading {
    /// As [`title_memory_reading`]: no change of mapping at all meanwhile.
    Whole(#[allow(dead_code)] Reading),
    /// The range, noted in [`SPANS`]: no change that touches it meanwhile.
    Range(usize, usize),
}

impl Drop for RangeReading {
    fn drop(&mut self) {
        let RangeReading::Range(start, end) = *self else {
            return;
        };
        let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = spans.reading.iter().position(|&r| r == (start, end)) {
            spans.reading.swap_remove(at);
        }
        let waited_for = !spans.changing.is_empty();
        drop(spans);
        if waited_for {
            SPANS_MOVED.notify_all();
        }
    }
}

/// For reading `[at, at + len)` of title memory in place: until what it
/// returns is dropped, the runtime changes no mapping that touches the range,
/// so memory found mapped there stays mapped. A change elsewhere goes on
/// beside the read ([`remap_spans`]; without it this is
/// [`title_memory_reading`]). Not to be taken by a thread that holds another
/// of these or a [`Reading`], nor held across anything that maps title memory.
pub fn title_memory_reading_range(at: usize, len: usize) -> RangeReading {
    if !remap_spans() {
        return RangeReading::Whole(title_memory_reading());
    }
    let (start, end) = (at, at.saturating_add(len.max(1)));
    let count = |i: usize| SPAN_READS[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    count(0);
    let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    if spans.changes(start, end) {
        count(2);
        while spans.changes(start, end) {
            spans = SPANS_MOVED.wait(spans).unwrap_or_else(|e| e.into_inner());
        }
    } else if !spans.changing.is_empty() {
        count(1);
    }
    spans.reading.push((start, end));
    RangeReading::Range(start, end)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds [`GUARDS`], which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    // Vexport: nothing the guards keep in the range, nothing to do under the guards held alone (`untracked`).
    if untracked(at, len) {
        title_memory_changed_outside(at, len);
        REMAPS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    REMAPS_QUICK[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    open(&mut title_memory_changed(at, len), at, at.saturating_add(len));
}

/// What [`title_memory_changed`] tells the rest of the runtime, apart from the guards.
fn title_memory_changed_outside(at: usize, len: usize) {
    // What the askings found of the blocks there was of other pages.
    stay::forget(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
}

/// Remaps answered without the guards held alone ([`untracked`]), and those that took them.
pub(crate) static REMAPS_QUICK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Vexport: whether the guards keep nothing of blocks `[at, at + len)`: none protected, clean, absent, held,
/// aliased or foreign (renderer port #6 only; `VEXPORT_REMAP_QUICK=0`: never, as before). Then
/// [`title_memory_changed`] would clear nothing and [`open`] would open nothing, so a remap of such a range needs
/// the guards held alone for nothing. It took them some 500 to 900 times a frame (session play-1130-203618,
/// `watch.rs` `title_memory_remapped`), and while one waits for them, the title's write faults that take them
/// shared queue behind it: in the frames that dropped, faults waited 9 to 16 ms a frame for the shared hold
/// against about 1 at other times, while the guards were held alone for only 1 to 2 ms a frame in all.
///
/// Looked at with the guards shared and the claims of the range's blocks, as a fault opening a block holds
/// them ([`open_faulted`]): with port #6, what changes a block's state with the guards shared holds that block's
/// claim (`protect_claimed`, `cover` and `protect_alias` with claims, `unguard` from a fault), and the rest
/// (`foreign`, `absent`, `held`, and every change without claims) takes the guards alone. So nothing changes
/// these blocks while they are looked at; what changes them after does so after the remap, as it could before.
fn untracked(at: usize, len: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VEXPORT_REMAP_QUICK").is_none_or(|v| v != "0")) || !port_guard() {
        return false;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    // A long range is left to the guards held alone, as before: its claims would be many.
    if first >= last || last - first > 1024 {
        return false;
    }
    let g = guards_timed_shared();
    let blocks: Vec<usize> = (first..last).collect();
    let _claims = Claims::wait_for(&blocks);
    g.protected.range(first..last).next().is_none()
        && g.clean.range(first..last).next().is_none()
        && g.absent.range(first..last).next().is_none()
        && g.held.range(first..last).next().is_none()
        && g.aliased.range(first..last).next().is_none()
        && g.foreign.range(first..last).next().is_none()
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
/// xmem holds `[at, at + len)` as private write-watched memory from now on, with the bytes it showed as a view
/// (`VEXPORT_PAGES_WATCHED`, `vexport-hle` `xmem/watched.rs`): no new contents, only another way to know what is
/// written. What the guards keep of its blocks goes (the replacement takes their read-only protection away, and the
/// kernel's write watch answers for them from now on), and nothing is told written: unlike a new mapping
/// ([`title_memory_remapped`]), which sends the range again from the title's bytes and so undoes, in memory shaders
/// write and that is not copied back, what they wrote. Returns the blocks the guards did not know unwritten (not
/// clean, or not guarded): writes to them may not have been asked about yet, so the caller makes the write watch
/// report them, as a guard asking would have. Called with the title's threads kept off the range.
pub fn title_memory_became_private(at: usize, len: usize) -> Vec<usize> {
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    forget_views(first, last);
    let g = guards();
    let unknown: Vec<usize> = (first..last).filter(|&b| !(g.protected.contains(b) && g.clean.contains(b))).collect();
    let blocks: Vec<usize> = g.protected.range(first..last).collect();
    for block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
        PROTECTED.clear(block);
    }
    drop(g);
    stay::forget(first, last);
    keep::forget(first, last);
    unknown
}

pub fn title_memory_unmapping(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    forget_views(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut g = title_memory_changed(at, len);
    if CHANGING.get().0 && len != 0 {
        CHANGING.set((true, true));
        let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        match g.changing.last_mut() {
            Some(before) if before.1 == first => before.1 = last,
            _ => g.changing.push((first, last)),
        }
    }
    let blocks: Vec<usize> = g.protected.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).collect();
    for block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
        PROTECTED.clear(block);
    }
}

/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    // (Its memory classes are forgotten: `crate::memclass`.)
    crate::memclass::freed(at, len);
    if len != 0 {
        forget_views(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    } else if VIEWS.any(at / BLOCK, at / BLOCK + 1) {
        forget_views(at / BLOCK, allocation_end(at, at).div_ceil(BLOCK).max(at / BLOCK + 1));
    }
    // What is read in place over it goes, and the views the runtime was told of there are no longer shown, as at a
    // remap (`title_memory_changed_outside`). Before, only the remap path told `crate::inplace`: a copy in place
    // over freed private memory kept its placed heap, which pins the pages (the title's free then failed with error
    // 87), and stale view entries stayed in the registry (issue #1 of the repository, item A5). Nothing is in place
    // unless `VEXPORT_INPLACE` (off by default), and then `title_memory_freeing` returns at once.
    let whole = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
    if whole != 0 {
        crate::inplace::views_gone(at, whole);
        crate::inplace::title_memory_freeing(at, whole);
        stay::forget(at / BLOCK, at.saturating_add(whole).div_ceil(BLOCK));
    }
    let mut g = guards();
    let first = at / BLOCK;
    let noted = [g.protected.range(first..).next(), g.absent.range(first..).next(), g.foreign.range(first..).next().copied()];
    let Some(noted) = noted.into_iter().flatten().min() else {
        return;
    };
    let end = if len != 0 {
        at.saturating_add(len).div_ceil(BLOCK)
    } else {
        allocation_end(at, noted * BLOCK).div_ceil(BLOCK)
    };
    if noted >= end {
        return;
    }
    let absent: Vec<usize> = g.absent.range(first..end).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(first..end).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    // (Memory that is still a view is not freed by that call, which fails:
    // it must not stay read-only.)
    open(&g, at, end * BLOCK);
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// What is known of `[first, last)` as view memory ([`VIEWS`]) is forgotten.
fn forget_views(first: usize, last: usize) {
    if !VIEWS.any(first, last) {
        return;
    }
    let set: Vec<usize> = VIEWS.set_in(first, last).collect();
    for block in set {
        VIEWS.clear(block);
    }
}

/// Tells what keeps track of what title memory shows; the guards, with no
/// block of the range known unmapped.
#[track_caller]
fn title_memory_changed(at: usize, len: usize) -> Alone {
    title_memory_changed_outside(at, len);
    let mut g = guards();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let absent: Vec<usize> = g.absent.range(range.clone()).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(range.clone()).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    // Kept open no more: what is mapped there now is looked at anew ([`keep`]).
    keep::forget(range.start, range.end);
    let aliased: Vec<usize> = g.aliased.range(range).collect();
    for block in aliased {
        g.aliased.remove(block);
    }
    g
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        let _fault = crate::timeline::span("a fault looked at");
        #[cfg(feature = "diagnostics")]
        let _timed = FaultTimed(std::time::Instant::now(), page_ask());
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const READ: usize = 0;
        const WRITE: usize = 1;
        // A fault of our own copies (`crate::safecopy`): whatever it is, if
        // it is not a block we guard, the copy fails and goes on from there.
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize);
        // SAFETY: as above.
        let context = unsafe { (*info).ContextRecord };
        let fail = move |exit: usize| {
            // SAFETY: the context the system passes, to go on from.
            unsafe { (*context).Rip = exit as u64 };
            EXCEPTION_CONTINUE_EXECUTION
        };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return match ours {
                Some(exit) => fail(exit),
                None if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                    && r.NumberParameters >= 2
                    && r.ExceptionInformation[0] == READ
                    && came_back(r.ExceptionInformation[1], false) =>
                {
                    EXCEPTION_CONTINUE_EXECUTION
                }
                None => EXCEPTION_CONTINUE_SEARCH,
            };
        }
        let at = r.ExceptionInformation[1];
        let block = at / BLOCK;
        if ours.is_none()
            && PROTECTED.any(block, block + 1)
            // SAFETY: the context the system passes, to go on from.
            && crate::titlewrite::store(unsafe { &mut *context }, at)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Another thread may have opened the block since this one faulted
        // (then nothing waits for the lock), and a copy may have guarded it
        // again since that (then it is ours again, not read-only for some
        // other reason).
        for _ in 0..3 {
            if !PROTECTED.any(block, block + 1) && writable(at) {
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Open, block, 0, 0);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            #[cfg(feature = "diagnostics")]
            let began = std::time::Instant::now();
            // (Let go again before the next look: the runtime wants the
            // guards to end a change.)
            let (opened, _waited) = open_faulted(at);
            #[cfg(feature = "diagnostics")]
            let waited = _waited;
            if opened != 0 {
                // Renderer port #2's fallback says who wrote a block of the heap.
                crate::port_descriptors::faulted(at, r.ExceptionAddress as usize);
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    // By the console's class at the address (`crate::memclass`).
                    crate::memclass::faulted(at as u64, began.elapsed().as_nanos() as u64);
                    let ns = waited.as_nanos().min(u128::from(u32::MAX)) as usize;
                    let held = began.elapsed().saturating_sub(waited).as_nanos() as u64;
                    crate::faultbook::note(crate::faultbook::What::Fault, block, opened << 32 | ns, held);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if writable(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        match ours {
            Some(exit) => fail(exit),
            None if came_back(at, true) => EXCEPTION_CONTINUE_EXECUTION,
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether a fault asks Windows about its one page before it asks about the
/// region around it (`VEXPORT_PAGE_ASK=0`: the region only, as before).
///
/// `VirtualQuery` answers for the whole run of pages around an address that
/// are alike and walks to the end of it to say how long it is, with the
/// address space held against every change of protection meanwhile; a title
/// thread whose write faulted on a block another thread had just opened asks
/// so ([`writable`]). `QueryWorkingSetEx` says what one page is and walks
/// nothing. (After KyleS98/VIctory-Neo 0fb1e38.)
fn page_ask() -> bool {
    crate::toggled!("VEXPORT_PAGE_ASK")
}

/// What Windows says of the one page `at` lies in, where it has that page in
/// memory: its protection, and whether it is a page that can be shared (a
/// view's). `None`: the page is not in memory (never touched, trimmed,
/// reserved, free), or Windows would not say; the region says then.
fn page_protection(at: usize) -> Option<(u32, bool)> {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // SAFETY: plain data, the address asked about in it.
    let mut info: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
    info.VirtualAddress = at as *mut _;
    // SAFETY: our own process; one record of that size.
    let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), std::ptr::from_mut(&mut info).cast(), size_of_val(&info) as u32) } != 0;
    // SAFETY: every form of the answer is these bits.
    let flags = unsafe { info.VirtualAttributes.Flags };
    // Bit 0: the page is in memory; then bits 4 to 14 are its protection and
    // bit 15 says that it can be shared.
    let said = (ok && flags & 1 != 0).then(|| (((flags >> 4) & 0x7ff) as u32, flags >> 15 & 1 != 0));
    #[cfg(feature = "diagnostics")]
    {
        fault_count(if said.is_some() { FA_PAGES } else { FA_PAGES_UNSAID }, 1);
        fault_count(FA_PAGES_NS, began.elapsed().as_nanos() as u64);
    }
    said
}

/// Since the last frame line: what the title's faults asked Windows, and how
/// long they were looked at. Questions about a region ([`writable`] and
/// [`readable_view`] with `VirtualQuery`) and their nanoseconds; questions
/// about one page that the page answered, those it did not, and the
/// nanoseconds of both; faults looked at with [`page_ask`] off and their
/// nanoseconds, and the same with it on (all threads).
#[cfg(feature = "diagnostics")]
static FAULT_ASKS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
#[cfg(feature = "diagnostics")]
const FA_REGIONS: usize = 0;
#[cfg(feature = "diagnostics")]
const FA_REGIONS_NS: usize = 1;
#[cfg(feature = "diagnostics")]
const FA_PAGES: usize = 2;
#[cfg(feature = "diagnostics")]
const FA_PAGES_UNSAID: usize = 3;
#[cfg(feature = "diagnostics")]
const FA_PAGES_NS: usize = 4;
#[cfg(feature = "diagnostics")]
const FA_FAULTS: usize = 5;

#[cfg(feature = "diagnostics")]
fn fault_count(what: usize, n: u64) {
    FAULT_ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// A fault being looked at by the handler: counted with its time when it is
/// done, by whether faults ask about their page.
#[cfg(feature = "diagnostics")]
struct FaultTimed(std::time::Instant, bool);

#[cfg(feature = "diagnostics")]
impl Drop for FaultTimed {
    fn drop(&mut self) {
        let at = FA_FAULTS + 2 * usize::from(self.1);
        fault_count(at, 1);
        fault_count(at + 1, self.0.elapsed().as_nanos() as u64);
    }
}

/// The faults' line of the frame lines, per frame ([`FAULT_ASKS`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn fault_asks_line(frames: f64) {
    let n: Vec<f64> = FAULT_ASKS.iter().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames).collect();
    if n.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "the title's faults per frame, all threads (VEXPORT_PAGE_ASK): {:.0} looked at in {:.2} ms asking about regions only, {:.0} in {:.2} ms \
         asking about the page first; questions about a region {:.0} in {:.3} ms, about one page {:.0} answered and {:.0} not in {:.3} ms",
        n[FA_FAULTS],
        n[FA_FAULTS + 1] / 1e6,
        n[FA_FAULTS + 2],
        n[FA_FAULTS + 3] / 1e6,
        n[FA_REGIONS],
        n[FA_REGIONS_NS] / 1e6,
        n[FA_PAGES],
        n[FA_PAGES_UNSAID],
        n[FA_PAGES_NS] / 1e6,
    );
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    if page_ask()
        && let Some((protection, _)) = page_protection(at)
    {
        return protection == PAGE_READWRITE;
    }
    writable_region(at)
}

/// [`writable`], by the region `at` lies in.
fn writable_region(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    #[cfg(feature = "diagnostics")]
    {
        fault_count(FA_REGIONS, 1);
        fault_count(FA_REGIONS_NS, began.elapsed().as_nanos() as u64);
    }
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod parts_tests {
    use super::*;

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = Shard::new();
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4), 3);
        assert_eq!(j.note(7, 0b10_0000, 6), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }

    /// In order or as a list, the ranges asked ahead hold the same: what
    /// lies in one of them. (After TaynanGT/Vice-Tay 755dc92's test.)
    #[test]
    fn ranges_asked_ahead_hold_what_lies_in_one_of_them() {
        let all = [(30, 40), (12, 14), (10, 16), (15, 35), (40, 48), (10, 20), (10, 20), (50, 51), (60, 61), (59, 62)];
        let listed = Ahead::made(all.to_vec(), false);
        let ordered = Ahead::made(all.to_vec(), true);
        assert_eq!(listed.ranges.len(), all.len());
        // Those in no other: starts and ends both rise.
        assert_eq!(ordered.ranges, [(10, 20), (15, 35), (30, 40), (40, 48), (50, 51), (59, 62)]);
        // Added one by one: each is added if nothing added before holds it.
        for order in [true, false] {
            let mut added = Ahead::made(Vec::new(), order);
            let mut slow: Vec<(usize, usize)> = Vec::new();
            for (first, last) in all {
                let new = !slow.iter().any(|&(a, b)| a <= first && last <= b);
                // (Not empty from the second on: the order stays as it was made.)
                if added.is_empty() {
                    added.ranges.push((first, last));
                } else {
                    assert_eq!(added.add(first, last), new, "{first}..{last}, in order: {order}");
                }
                if new {
                    slow.push((first, last));
                }
            }
            if order {
                assert_eq!(added.ranges, ordered.ranges);
            }
            for first in 0..64 {
                for last in first + 1..66 {
                    let held = all.iter().any(|&(a, b)| a <= first && last <= b);
                    assert_eq!(listed.holds(first, last), held, "{first}..{last} listed");
                    assert_eq!(ordered.holds(first, last), held, "{first}..{last} in order");
                    assert_eq!(added.holds(first, last), held, "{first}..{last} added, in order: {order}");
                }
            }
        }
        assert!(!Ahead::new().holds(0, 1));
        let mut none = ordered;
        none.clear();
        assert!(none.is_empty() && !none.holds(10, 11));
        // The first of an empty one goes by the switch, which is on.
        assert!(none.add(3, 4) && none.ordered && none.holds(3, 4));
    }

    /// An asking of many ranges holds those and no others: a range between
    /// them is another thread's at once, one that meets them only when they
    /// are let go. (After maren-halv/VIctory-DXR 965e092's test.)
    #[test]
    fn an_asking_of_many_ranges_leaves_the_others_free() {
        // (Page numbers no memory has: nothing else asks about them.)
        const AT: usize = usize::MAX / PAGE - 1000;
        let held = AskingMany::hold(vec![(AT + 200, AT + 220), (AT + 100, AT + 120), (AT + 110, AT + 130), (AT + 7, AT + 7)]);
        assert_eq!(held.0, [(AT + 100, AT + 130), (AT + 200, AT + 220)]);
        let (free, met) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
        let between = std::thread::spawn(move || {
            let _between = Asking::hold(AT + 130, AT + 200);
            let _others = AskingMany::hold(vec![(AT + 300, AT + 310), (AT + 90, AT + 100)]);
            free.0.send(()).unwrap();
        });
        free.1.recv_timeout(std::time::Duration::from_secs(10)).expect("ranges that meet none of those held are free");
        between.join().unwrap();
        let meeting = std::thread::spawn(move || {
            let _meets = AskingMany::hold(vec![(AT + 50, AT + 60), (AT + 219, AT + 230)]);
            met.0.send(()).unwrap();
        });
        assert!(met.1.recv_timeout(std::time::Duration::from_millis(200)).is_err(), "a range that meets one held was taken");
        drop(held);
        met.1.recv_timeout(std::time::Duration::from_secs(10)).expect("let go, the ranges are free");
        meeting.join().unwrap();
        let held = ASKING.0.lock().unwrap();
        assert!(!held.iter().any(|r| r.0 >= AT), "ranges left held: {held:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Asked with a small answer array (`answer_most`), the kernel's answer comes in several calls and is the same
    /// as one call's: every written 4 KiB part found once, in order, and reset (asked again, nothing).
    #[test]
    fn the_write_watch_asked_in_parts_finds_and_resets_every_page() {
        const PAGES: usize = 8;
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let (first, last) = (p / PAGE, p / PAGE + PAGES);
        let write = |pattern: usize| {
            for part in (0..PAGES * PAGE / KERNEL_PAGE).filter(|k| k % pattern == 1) {
                // SAFETY: committed pages of ours.
                unsafe { ((p + part * KERNEL_PAGE + 8) as *mut u8).write(1) };
            }
        };
        let ask = |most: Option<usize>| {
            ANSWER_MOST_IN_TEST.set(most);
            let found = kernel_written(first, last).expect("watched");
            ANSWER_MOST_IN_TEST.set(None);
            found
        };
        ask(None);
        for most in [1, 3, 7, 64, 100_000] {
            write(3);
            let whole = ask(Some(usize::MAX));
            write(3);
            let parts = ask(Some(most));
            assert_eq!(parts, whole, "asked {most} at a time");
            assert_eq!(parts.len(), PAGES);
            assert_eq!(ask(Some(most)), [], "reset, asked {most} at a time");
        }
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// Guarded blocks that follow each other are opened together where they
    /// are one view's, each for itself where they are not, and what is opened
    /// counts as written. (`VEXPORT_UNGUARD_RUNS`.)
    #[test]
    fn guarded_blocks_in_a_row_are_opened_together() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, PAGE_READONLY, VirtualProtect,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // Seven blocks: a view of four, a view of two, and one of one.
        let p = {
            use windows_sys::Win32::System::Memory::{MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, VirtualAlloc2};
            // SAFETY: a fresh placeholder, split in three.
            unsafe {
                let p = VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null(),
                    7 * BLOCK,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                ) as usize;
                assert_ne!(p, 0);
                assert_ne!(VirtualFree(p as *mut _, 4 * BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
                assert_ne!(VirtualFree((p + 4 * BLOCK) as *mut _, 2 * BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
                p
            }
        };
        let view = |at: usize, blocks: usize| {
            // SAFETY: a section of its own in place of the placeholder.
            unsafe {
                let section =
                    CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (blocks * BLOCK) as u32, std::ptr::null());
                assert!(!section.is_null());
                let got = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    at as *const _,
                    0,
                    blocks * BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(got.Value as usize, at);
            }
        };
        view(p, 4);
        view(p + 4 * BLOCK, 2);
        view(p + 6 * BLOCK, 1);
        let all: Vec<usize> = (p / BLOCK..p / BLOCK + 7).collect();
        let guarded = |blocks: std::ops::Range<usize>, protect: u32| {
            for b in blocks {
                assert_eq!(protection(p + b * BLOCK), protect, "block {b}");
                assert_eq!(PROTECTED.any(p / BLOCK + b, p / BLOCK + b + 1), protect == PAGE_READONLY, "block {b}");
            }
        };
        // (Other tests open runs meanwhile: at least ours.)
        let runs = || [0, 1].map(|n| UNGUARD_RUNS[n].load(std::sync::atomic::Ordering::Relaxed));
        let before = runs();
        // All seven, across the three views: every one is open after.
        assert_eq!(guard(p, p + 7 * BLOCK), Some(all.clone()));
        guarded(0..7, PAGE_READONLY);
        writing(p, 7 * BLOCK);
        guarded(0..7, PAGE_READWRITE);
        assert!(runs()[1] > before[1], "a run across views was opened by one change");
        assert_eq!(guard(p, p + 7 * BLOCK), Some(all.clone()), "what was opened counts as written");
        // A part of a view, and blocks that do not follow each other.
        writing(p + BLOCK, 2 * BLOCK);
        writing(p + 5 * BLOCK, 2 * BLOCK);
        guarded(0..1, PAGE_READONLY);
        guarded(1..3, PAGE_READWRITE);
        guarded(3..5, PAGE_READONLY);
        guarded(5..7, PAGE_READWRITE);
        assert!(runs()[0] > before[0] && runs()[1] > before[1] + 1, "{before:?} {:?}", runs());
        assert_eq!(guard(p, p + 7 * BLOCK), Some(vec![all[1], all[2], all[5], all[6]]));
        // The first of a run is not as we left it: it stays as it is, the
        // others are opened.
        let mut old = 0;
        // SAFETY: a block of the first view.
        assert_ne!(unsafe { VirtualProtect(p as *const _, BLOCK, PAGE_NOACCESS, &mut old) }, 0);
        let before = runs();
        writing(p, 4 * BLOCK);
        assert!(runs()[0] > before[0], "a view's four blocks were not opened by one change");
        assert_eq!(protection(p), PAGE_NOACCESS);
        guarded(1..4, PAGE_READWRITE);
        assert!(!PROTECTED.any(p / BLOCK, p / BLOCK + 4), "the first view's blocks are no longer guarded");
        // SAFETY: as it was made.
        assert_ne!(unsafe { VirtualProtect(p as *const _, BLOCK, PAGE_READWRITE, &mut old) }, 0);
        title_memory_unmapping(p, 7 * BLOCK);
        for at in [p, p + 4 * BLOCK, p + 6 * BLOCK] {
            // SAFETY: our views.
            unsafe {
                windows_sys::Win32::System::Memory::UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut _,
                })
            };
        }
    }

    /// Blocks wholly in CPU-only memory (`VEXPORT_CPU_ONLY_UNGUARDED`) are
    /// neither made read-only nor told written, the title writes them with no
    /// fault, and the range is known by its bits around them; a block partly
    /// CPU-only, and the others, are guarded and told as before; a range all
    /// CPU-only is asked about not at all.
    #[test]
    fn cpu_only_blocks_are_left_unguarded() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY, UnmapViewOfFile};
        if !crate::memclass::cpu_only_unguarded() {
            return;
        }
        // SAFETY: a pagefile section of five blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (5 * BLOCK) as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 5 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let b = |i: usize| at / BLOCK + i;
        // Block 0 shared, 1 and 2 CPU-only, 3 half CPU-only and half shared, 4 shared.
        crate::memclass::title_memory_class(at, BLOCK, 0x2004, 0x23, false);
        crate::memclass::title_memory_class(at + BLOCK, 2 * BLOCK + BLOCK / 2, 0x4, 0x21, false);
        crate::memclass::title_memory_class(at + 3 * BLOCK + BLOCK / 2, BLOCK + BLOCK / 2, 0x2004, 0x23, false);
        let new = |since: u64, found: Vec<(usize, u64)>| found.into_iter().filter(|w| w.1 > since).map(|w| w.0).collect::<Vec<_>>();
        let (now, found) = writes(at, at + 5 * BLOCK, true).expect("a view");
        assert_eq!(new(now - 1, found), [b(0), b(3), b(4)]);
        for i in [0, 3, 4] {
            assert_eq!(protection(at + i * BLOCK), PAGE_READONLY, "block {i}");
        }
        for i in [1, 2] {
            assert_eq!(protection(at + i * BLOCK), PAGE_READWRITE, "block {i}");
            assert!(!PROTECTED.any(b(i), b(i) + 1) && !guarded(at + i * BLOCK, at + (i + 1) * BLOCK), "block {i}");
        }
        assert!(published(at, at + 5 * BLOCK) || !light(), "known by the bits around the CPU-only blocks");
        // The title's CPU writes them: no fault, nothing told, nothing asked.
        // SAFETY: bytes of our view.
        unsafe {
            ((at + BLOCK + 8) as *mut u8).write(1);
            ((at + 2 * BLOCK + 8) as *mut u8).write(1);
        }
        assert!(writable(at + BLOCK) && writable(at + 2 * BLOCK));
        assert!(published(at, at + 5 * BLOCK) || !light());
        assert_eq!(guard(at, at + 5 * BLOCK), Some(Vec::new()));
        let (later, found) = writes(at, at + 5 * BLOCK, true).expect("a view");
        assert_eq!(new(now, found), []);
        // A guarded block written: told as before.
        // SAFETY: as above; the guard's fault opens it.
        unsafe { ((at + 8) as *mut u8).write(1) };
        assert!(!published(at, at + 5 * BLOCK));
        let (_, found) = writes(at, at + 5 * BLOCK, true).expect("a view");
        assert_eq!(new(later, found), [b(0)]);
        // A range all CPU-only: not asked, nothing told, still not guarded.
        let (_, found) = writes(at + BLOCK, at + 3 * BLOCK, true).expect("a view");
        assert_eq!(new(later, found), []);
        assert!(!PROTECTED.any(b(1), b(3)));
        crate::memclass::freed(at, 5 * BLOCK);
        title_memory_unmapping(at, 5 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// The same with renderer port #6.
    #[test]
    fn cpu_only_blocks_are_left_unguarded_with_the_guards_shared() {
        PORT_GUARD_IN_TEST.set(true);
        cpu_only_blocks_are_left_unguarded();
    }

    /// What the kernel's write watch finds written in blocks wholly in
    /// CPU-only memory is not noted (`VEXPORT_CPU_ONLY_UNGUARDED`); the rest
    /// is, as before.
    #[test]
    fn the_write_watch_leaves_cpu_only_blocks_out() {
        if !crate::memclass::cpu_only_unguarded() {
            return;
        }
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        crate::memclass::title_memory_class(p, PAGE, 0x2004, 0x23, false);
        crate::memclass::title_memory_class(p + PAGE, 2 * PAGE, 0x4, 0x21, false);
        crate::memclass::title_memory_class(p + 3 * PAGE, PAGE, 0x2004, 0x23, false);
        let (none, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        for page in 0..4 {
            // SAFETY: committed pages of ours.
            unsafe { ((p + page * PAGE + 8) as *mut u8).write(1) };
        }
        let new = |found: Vec<(usize, u64)>| found.into_iter().filter(|w| w.1 > none).map(|w| w.0).collect::<Vec<_>>();
        let (_, found) = writes(p, p + 4 * PAGE, false).expect("watched");
        assert_eq!(new(found), [p / PAGE, p / PAGE + 3]);
        // All CPU-only: not asked, nothing told.
        let (_, found) = writes(p + PAGE, p + 3 * PAGE, false).expect("CPU-only");
        assert_eq!(new(found), []);
        crate::memclass::freed(p, 4 * PAGE);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A range's CPU-only ends are cut off, what lies between stays; the bits
    /// of runs in a word.
    #[test]
    fn cpu_only_ends_are_trimmed() {
        assert_eq!(trimmed(10, 20, &[]), (10, 20));
        assert_eq!(trimmed(10, 20, &[(10, 12), (14, 15), (18, 20)]), (12, 18));
        assert_eq!(trimmed(10, 20, &[(10, 20)]), (20, 20), "all of it");
        assert_eq!(trimmed(10, 20, &[(11, 12)]), (10, 20), "only between");
        assert_eq!(runs_word(&[(2, 4), (63, 66)], 0), 0b1100 | 1 << 63);
        assert_eq!(runs_word(&[(2, 4), (63, 66)], 1), 0b11);
        assert!(in_runs(&[(2, 4)], 3) && !in_runs(&[(2, 4)], 4));
        assert_eq!(bytes_in_runs(&[(1, WHOLE), (3, 0b101), (5, 1)], &[(3, 6)]), 3 * KERNEL_PAGE as u64);
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// The same with renderer port #6: the kernel's range opened and
    /// registered with the guards shared (`VEXPORT_KERNEL_QUICK`).
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing_with_the_guards_shared() {
        PORT_GUARD_IN_TEST.set(true);
        let before = PORT6[P6_FILE_QUICK].load(std::sync::atomic::Ordering::Relaxed);
        a_refresh_leaves_open_what_the_kernel_is_writing();
        assert!(PORT6[P6_FILE_QUICK].load(std::sync::atomic::Ordering::Relaxed) > before || !kernel_quick());
    }

    /// [`what_is_left_alone_is_no_known_hole`] with renderer port #6.
    #[test]
    fn what_is_left_alone_is_no_known_hole_with_the_guards_shared() {
        PORT_GUARD_IN_TEST.set(true);
        what_is_left_alone_is_no_known_hole();
    }

    /// [`what_the_kernel_writes_through_is_not_guarded_for_another_view`] with
    /// renderer port #6: the other view's block is claimed and opened too.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view_with_the_guards_shared() {
        PORT_GUARD_IN_TEST.set(true);
        what_the_kernel_writes_through_is_not_guarded_for_another_view();
    }

    /// Kernel reads into a view, each registered with the guards shared,
    /// while other threads refresh the view with the guards shared (renderer
    /// port #6) and write it through a second view: no read is cut short (a
    /// refresh that looked before the registration and claimed the block
    /// after it would make the block read-only under the kernel's write: the
    /// refreshes here wait between the two), and every write is told.
    #[test]
    fn kernel_reads_with_the_guards_shared_are_never_guarded_under() {
        use std::io::{Read, Seek, Write};
        const SIZE: usize = 4 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            for t in 0..3 {
                let stop = &stop;
                s.spawn(move || {
                    PORT_GUARD_IN_TEST.set(true);
                    CLAIM_PAUSE_IN_TEST.set(std::time::Duration::from_micros(200));
                    let mut n = 0usize;
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        let at = if (n + t) % 2 == 0 { one } else { two };
                        assert!(guard(at, at + SIZE).is_some());
                        if n % 3 == t {
                            // SAFETY: a word of the view's last block, which
                            // no read writes; opened by the handler.
                            unsafe { ((two + 3 * BLOCK + 8 * t) as *mut u64).write_volatile(n as u64) };
                        }
                        n += 1;
                    }
                });
            }
            let reader = |t: usize| {
                move || {
                    PORT_GUARD_IN_TEST.set(true);
                    let mut file = tempfile::tempfile().unwrap();
                    let bytes: Vec<u8> = (0..BLOCK as u32 + 4096).map(|i| (i * 7 + t as u32) as u8).collect();
                    file.write_all(&bytes).unwrap();
                    for round in 0..300usize {
                        // Within the first three blocks, across a block's end
                        // at times; each thread its own half of each block.
                        let block = round % 3;
                        let len = if round % 4 == 0 { BLOCK / 2 + 4096 } else { 4096 };
                        let into = (one + block * BLOCK + t * (BLOCK / 2)).min(one + 3 * BLOCK - len);
                        file.rewind().unwrap();
                        let writing = kernel_writing(into, len);
                        // (A refresh that looked before the registration
                        // claims meanwhile.)
                        spin_for(std::time::Duration::from_micros(300));
                        // SAFETY: bytes of our view; the threads' ranges of a
                        // round may meet, and what lands there is not read.
                        let landed = unsafe { std::slice::from_raw_parts_mut(into as *mut u8, len) };
                        let read = file.read(landed);
                        assert!(read.as_ref().is_ok_and(|&n| n == len), "round {round}: the kernel's read was cut short: {read:?}");
                        drop(writing);
                    }
                }
            };
            let readers = [s.spawn(reader(0)), s.spawn(reader(1))];
            // (A reader that failed ends the refreshes too.)
            let read = readers.map(|r| r.join());
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            for r in read {
                if let Err(e) = r {
                    std::panic::resume_unwind(e);
                }
            }
        });
        // Written through the second view, asked about at the first: told.
        let (before, _) = writes(one, one + SIZE, true).expect("a view");
        // SAFETY: as above.
        unsafe { ((two + 3 * BLOCK) as *mut u64).write_volatile(7) };
        let (_, told) = writes(one, one + SIZE, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == (one + 3 * BLOCK) / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(!KERNEL.contains(one / BLOCK) && !KERNEL.contains(two / BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// The kernel's ranges: each registration stands until it is ended, the
    /// same range twice included.
    #[test]
    fn kernel_ranges_stand_until_each_is_ended() {
        let k = KernelRanges::new();
        assert!(!k.contains(5));
        k.add((4, 8));
        k.add((6, 10));
        k.add((4, 8));
        assert!(k.contains(4) && k.contains(7) && k.contains(9) && !k.contains(10) && !k.contains(3));
        k.remove((4, 8));
        assert!(k.contains(4), "the same range, registered twice");
        k.remove((4, 8));
        assert!(!k.contains(4) && k.contains(6));
        k.remove((1, 2));
        assert!(k.contains(9));
        k.remove((6, 10));
        assert!(!k.contains(6) && k.count.load(Ordering::SeqCst) == 0);
    }

    /// The claims a file read waits for: in order, each once.
    #[test]
    fn claims_wanted_are_in_order_and_once() {
        assert_eq!(claims_wanted(&[3, 4, 5], [9, 4, 1, 9]), vec![1, 3, 4, 5, 9]);
        assert_eq!(claims_wanted(&[3, 4], []), vec![3, 4]);
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!guards().held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !guards().held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !guards().held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = guards();
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!guards().left_alone(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            let g = guards();
            assert!(holes.iter().all(|&block| !g.held.contains(block) && !g.absent.contains(block)));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let p = placeholder(3);
        let noted = |block: usize| {
            let g = guards();
            let block = p / BLOCK + block;
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        let _one = ONE_SUBMISSION.lock().unwrap_or_else(|e| e.into_inner());
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_rest(&ranges);
        let last = journal().notes.range(p / PAGE + 1, p / PAGE + 2).first().map(|n| n.1);
        ask_once_end();
        assert!(last.is_some_and(|last| last > copied), "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A range that becomes private memory with the same bytes (xmem's `VEXPORT_PAGES_WATCHED`): the guards forget
    /// it without telling any block written, and say which blocks they did not know unwritten.
    #[test]
    fn a_range_that_became_private_names_only_the_blocks_not_known_unwritten() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        assert_eq!(guard(guarded, guarded + SIZE).map(|w| w.len()), Some(2));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the guarded view, read-write once the handler has opened it.
        unsafe { ((guarded + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(title_memory_became_private(guarded, SIZE), vec![guarded / BLOCK + 1]);
        {
            let g = guards();
            assert!(!g.protected.contains(guarded / BLOCK) && !g.clean.contains(guarded / BLOCK), "forgotten");
        }
        assert!(!VIEWS.any(guarded / BLOCK, (guarded + SIZE) / BLOCK));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A GPU read-only block the title writes again soon after it was guarded is kept open ([`keep`]): told
    /// written at every asking and never made read-only, so writes to it do not fault, while the other view of its
    /// page, asked about for a copy of its own, is told written at every asking too (it cannot be clean while a
    /// view of its page is open), as with a block that rests. Once kept for the quiet frames with no change found,
    /// both are guarded again. With the guards held alone and shared (renderer port #6).
    #[test]
    fn a_read_only_block_written_often_is_kept_open_at_every_view() {
        for port in [false, true] {
            PORT_GUARD_IN_TEST.set(port);
            keep::ON_IN_TEST.set(true);
            // (Frames apart from the first round's: its views may have had these addresses.)
            let mut frame = if port { 3000 } else { 2000 };
            keep::FRAME_IN_TEST.set(Some(frame));
            let (section, one, two) = two_views(BLOCK);
            for view in [one, two] {
                crate::memclass::title_memory_class(view, BLOCK, 0x1004, 0x183, false);
            }
            let page = |view: usize| view / PAGE;
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            // As a copy over it takes it.
            keep::taken(one, one + BLOCK, true);
            // SAFETY (all): a view, opened by the handler.
            unsafe { ((one + 8) as *mut u8).write(1) };
            assert!(!keep::kept(one / BLOCK), "the first write: guarded as before");
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(!writable(one));
            unsafe { ((one + 8) as *mut u8).write(2) };
            assert!(keep::kept(one / BLOCK), "written again soon: kept");
            for _ in 0..3 {
                assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
                assert!(writable(one), "left open");
                assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]), "the other view cannot be clean");
                assert!(!published(one, one + BLOCK) && !published(two, two + BLOCK));
                unsafe { ((one + 8) as *mut u8).write(3) };
            }
            // Within the quiet frames of its keeping: still open.
            frame += keep::quiet() - 1;
            keep::FRAME_IN_TEST.set(Some(frame));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(writable(one));
            // No change found for the quiet frames: guarded again, at both views.
            frame += 1;
            keep::FRAME_IN_TEST.set(Some(frame));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(!keep::kept(one / BLOCK) && !writable(one));
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
            assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
            for view in [one, two] {
                crate::memclass::freed(view, BLOCK);
            }
            drop_views(section, &[one, two], BLOCK);
            keep::ON_IN_TEST.set(false);
            keep::FRAME_IN_TEST.set(None);
            PORT_GUARD_IN_TEST.set(false);
        }
    }

    /// A block found written at every asking for a streak stays open (`VEXPORT_GUARD_STAY_OPEN`, [`stay`]): not
    /// made read-only, so the title's writes through it do not fault, and told written at every asking, at both
    /// views of its page (the other view, asked about for a copy of its own, cannot be clean while it is open). Once its stay is over it is made read-only (a probe); written again, it stays open at once, longer;
    /// found clean, it is guarded as before. With the guards held alone and shared (renderer port #6).
    #[test]
    fn a_block_written_at_every_asking_stays_open() {
        for port in [false, true] {
            PORT_GUARD_IN_TEST.set(port);
            stay::ON_IN_TEST.set(Some(true));
            let mut frame = if port { 7000 } else { 6000 };
            stay::FRAME_IN_TEST.set(Some(frame));
            let (section, one, two) = two_views(BLOCK);
            let page = |view: usize| view / PAGE;
            let streak = usize::from(stay::streak());
            // The first asking finds it written (never guarded): one of the streak.
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(!writable(one));
            for _ in 1..streak - 1 {
                // SAFETY (all): a view, opened by the handler.
                unsafe { ((one + 8) as *mut u8).write(1) };
                assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
                assert!(!writable(one), "within the streak: guarded as before");
            }
            unsafe { ((one + 8) as *mut u8).write(2) };
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(writable(one), "the streak is full: left open");
            for _ in 0..3 {
                unsafe { ((one + 8) as *mut u8).write(3) };
                assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "told written at every asking");
                assert!(writable(one), "no fault for the next write");
                assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]), "the other view cannot be clean");
                assert!(writable(one), "an asking of the other view leaves it open");
                assert!(!published(one, one + BLOCK) && !published(two, two + BLOCK));
            }
            // Its stay is over: made read-only again, and told written once more.
            frame += 2;
            stay::FRAME_IN_TEST.set(Some(frame));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(!writable(one));
            // Written again: open at once.
            unsafe { ((one + 8) as *mut u8).write(4) };
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(writable(one), "written after the probe: open again");
            // Twice as long: still open after two frames.
            frame += 2;
            stay::FRAME_IN_TEST.set(Some(frame));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(writable(one));
            frame += 2;
            stay::FRAME_IN_TEST.set(Some(frame));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(!writable(one), "probed again");
            // Not written since: clean, its record ends, guarded as before (both views).
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
            assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
            assert!(!writable(one) && !writable(two));
            unsafe { ((one + 8) as *mut u8).write(5) };
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(!writable(one), "a new streak begins: guarded");
            drop_views(section, &[one, two], BLOCK);
            stay::ON_IN_TEST.set(None);
            stay::FRAME_IN_TEST.set(None);
            PORT_GUARD_IN_TEST.set(false);
        }
    }

    /// By frames (`VEXPORT_GUARD_STAY_FRAMES`, [`stay`]): a block the title writes once a frame, found clean by the
    /// askings between, stays open from its third frame written, told written at every asking at both views; the
    /// asking past the askings' bound in a frame makes it read-only again, and a write after that faults and is told.
    /// With the guards held alone and shared (renderer port #6).
    #[test]
    fn by_frames_a_block_written_once_a_frame_stays_open() {
        for port in [false, true] {
            PORT_GUARD_IN_TEST.set(port);
            stay::FRAMES_ON_IN_TEST.set(Some(true));
            let mut frame = if port { 9500 } else { 9000 };
            stay::FRAME_IN_TEST.set(Some(frame));
            let (section, one, two) = two_views(BLOCK);
            let page = |view: usize| view / PAGE;
            // Never guarded: told written, made read-only (the first frame written).
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(!writable(one));
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "clean between the writes");
            // The second frame: written once, clean after.
            frame += 1;
            stay::FRAME_IN_TEST.set(Some(frame));
            // SAFETY (all): a view, opened by the handler.
            unsafe { ((one + 8) as *mut u8).write(1) };
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(!writable(one), "two frames of three: guarded as before");
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
            // The third: left open.
            frame += 1;
            stay::FRAME_IN_TEST.set(Some(frame));
            unsafe { ((one + 8) as *mut u8).write(2) };
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(writable(one), "written in three frames: left open");
            let askings = usize::from(stay::frames().askings);
            for n in 2..=askings {
                unsafe { ((one + 8) as *mut u8).write(3) };
                assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "told written at every asking");
                assert!(writable(one), "asking {n} of the frame: still open");
                assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]), "the other view cannot be clean");
                assert!(!published(one, one + BLOCK) && !published(two, two + BLOCK));
            }
            // Past the bound: read-only again, and told written.
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
            assert!(!writable(one), "asked about too often in the frame: read-only again");
            unsafe { ((one + 8) as *mut u8).write(4) };
            assert!(writable(one), "the write faulted and opened it");
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "and is told");
            assert!(!writable(one));
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
            assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
            drop_views(section, &[one, two], BLOCK);
            stay::FRAMES_ON_IN_TEST.set(None);
            stay::FRAME_IN_TEST.set(None);
            PORT_GUARD_IN_TEST.set(false);
        }
    }

    /// The other views of a run of blocks are made read-only by one change of protection
    /// (`VEXPORT_GUARD_ALIAS_RUNS`), and end the same as block by block: read-only, not clean (told written at
    /// their own asking), and a write through any of them faults and is told at both views. With the guards held
    /// alone and shared (renderer port #6), the strategy on and off; and the shared hold kept from the look to the
    /// changes (`VEXPORT_GUARD_ONE_HOLD`) and not.
    #[test]
    fn other_views_are_made_read_only_by_runs_and_lose_no_write() {
        const N: usize = 4;
        for (port, runs, hold) in [(false, false, false), (false, true, false), (true, false, false), (true, true, true), (true, false, true)] {
            PORT_GUARD_IN_TEST.set(port);
            ALIAS_RUNS_IN_TEST.set(Some(runs));
            ONE_HOLD_IN_TEST.set(Some(hold));
            let (section, one, two) = two_views(N * BLOCK);
            let pages = |view: usize| (0..N).map(|i| view / PAGE + i).collect::<Vec<_>>();
            let before = ALIAS_RUN_COUNTS[1].load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(guard(one, one + N * BLOCK), Some(pages(one)));
            if runs {
                assert!(ALIAS_RUN_COUNTS[1].load(std::sync::atomic::Ordering::Relaxed) >= before + N as u64, "one run of {N}");
            }
            for i in 0..N {
                assert!(!writable(one + i * BLOCK) && !writable(two + i * BLOCK), "block {i} read-only at both views");
            }
            assert!(!published(two, two + N * BLOCK), "the other view is not clean");
            assert_eq!(guard(two, two + N * BLOCK), Some(pages(two)), "told written at its own asking");
            assert_eq!(guard(one, one + N * BLOCK), Some(Vec::new()));
            assert_eq!(guard(two, two + N * BLOCK), Some(Vec::new()));
            // A write through the other view, block 2: faults, and is told at both.
            // SAFETY: a view, opened by the handler.
            unsafe { ((two + 2 * BLOCK + 8) as *mut u8).write(7) };
            assert_eq!(guard(one, one + N * BLOCK), Some(vec![one / PAGE + 2]));
            assert_eq!(guard(two, two + N * BLOCK), Some(vec![two / PAGE + 2]));
            // SAFETY: a view of the same page.
            assert_eq!(unsafe { ((one + 2 * BLOCK + 8) as *const u8).read() }, 7);
            for i in 0..N {
                assert!(!writable(one + i * BLOCK) && !writable(two + i * BLOCK), "block {i} read-only again");
            }
            // A write through the first view, block 0, after the second view's asking made it read-only again.
            // SAFETY: as above.
            unsafe { (one as *mut u8).write(9) };
            assert_eq!(guard(two, two + N * BLOCK), Some(vec![two / PAGE]));
            assert_eq!(guard(one, one + N * BLOCK), Some(vec![one / PAGE]));
            drop_views(section, &[one, two], N * BLOCK);
            ALIAS_RUNS_IN_TEST.set(None);
            ONE_HOLD_IN_TEST.set(None);
            PORT_GUARD_IN_TEST.set(false);
        }
    }

    /// The other views' run is done block by block where it is not one region of one view: here a run of the
    /// second view's blocks with the third view's first block behind it (two views mapped side by side are two
    /// regions), and the change of protection never spans them.
    #[test]
    fn a_run_of_other_views_across_two_views_goes_block_by_block() {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE};
        ALIAS_RUNS_IN_TEST.set(Some(true));
        // One section of 2 blocks shown at `one`, and its blocks again at `two` and `three` (one block each),
        // adjacent if the address space lets them be; whether they are or not, the guards must end the same.
        // SAFETY: a fresh pagefile section mapped three times; the views are let go below.
        let (section, one, two, three) = unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, (2 * BLOCK) as u32, std::ptr::null());
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK).Value as usize;
            let three = MapViewOfFile(section, FILE_MAP_WRITE, 0, BLOCK as u32, BLOCK).Value as usize;
            assert!(one != 0 && two != 0 && three != 0);
            crate::inplace::title_memory_view(one, 2 * BLOCK, section as usize, 0);
            crate::inplace::title_memory_view(two, BLOCK, section as usize, 0);
            crate::inplace::title_memory_view(three, BLOCK, section as usize, BLOCK as u64);
            (section as usize, one, two, three)
        };
        assert_eq!(guard(one, one + 2 * BLOCK), Some(vec![one / PAGE, one / PAGE + 1]));
        assert!(!writable(two) && !writable(three), "both other views read-only");
        // SAFETY: views of the section, opened by the handler.
        unsafe { ((three + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + 2 * BLOCK), Some(vec![one / PAGE + 1]));
        assert!(!writable(three));
        for view in [two, three] {
            use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
            title_memory_remapped(view, BLOCK);
            // SAFETY: a view of the section mapped above.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
        }
        drop_views(section, &[one], 2 * BLOCK);
        ALIAS_RUNS_IN_TEST.set(None);
    }

    /// No write is lost to the guards' churn cuts: a thread of "the title's" writes all over the second view of a
    /// page range while this one asks about the first, over and over, frames going by, and takes what each asking
    /// tells written; once the writer stops, one more asking leaves the copy holding what memory holds. With the
    /// other views made read-only by runs (`VEXPORT_GUARD_ALIAS_RUNS`), the hold kept (`VEXPORT_GUARD_ONE_HOLD`),
    /// and the stay by frames (`VEXPORT_GUARD_STAY_FRAMES`) on and off, the guards held alone and shared.
    #[test]
    fn the_churn_cuts_lose_no_write_of_a_concurrent_writer_at_another_view() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        const N: usize = 16;
        for (round, (port, frames)) in [(false, false), (true, false), (false, true), (true, true)].into_iter().enumerate() {
            PORT_GUARD_IN_TEST.set(port);
            ALIAS_RUNS_IN_TEST.set(Some(true));
            ONE_HOLD_IN_TEST.set(Some(true));
            stay::FRAMES_ON_IN_TEST.set(Some(frames));
            let mut frame = 20_000 + 1_000 * round as u64;
            stay::FRAME_IN_TEST.set(Some(frame));
            let (section, one, two) = two_views(N * BLOCK);
            let mut copy = vec![0u8; N * BLOCK];
            let take = |copy: &mut [u8], pages: &[usize]| {
                for &page in pages {
                    let i = page - one / PAGE;
                    // SAFETY: the test's own view; racy reads of bytes the writer may be writing are taken again.
                    unsafe { std::ptr::copy_nonoverlapping((one + i * BLOCK) as *const u8, copy[i * BLOCK..].as_mut_ptr(), BLOCK) };
                }
            };
            take(&mut copy, &guard(one, one + N * BLOCK).expect("a view"));
            let stop = std::sync::Arc::new(AtomicBool::new(false));
            let writes = std::sync::Arc::new(AtomicU64::new(0));
            let writer = {
                let (stop, writes) = (stop.clone(), writes.clone());
                std::thread::spawn(move || {
                    PORT_GUARD_IN_TEST.set(port);
                    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ round as u64;
                    let mut next = move || {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x
                    };
                    while !stop.load(Ordering::Relaxed) {
                        // Some blocks often (as the title's constants), the rest now and then.
                        let block = if next() % 3 == 0 { next() as usize % N } else { next() as usize % 3 };
                        let at = two + block * BLOCK + next() as usize % (BLOCK - 8);
                        // SAFETY: the test's own view of the section.
                        unsafe { (at as *mut u64).write_unaligned(next()) };
                        writes.fetch_add(1, Ordering::Relaxed);
                    }
                })
            };
            // On until the writer has written a while (its thread may start late).
            let began = std::time::Instant::now();
            let mut k = 0u64;
            while k < 600 || (writes.load(Ordering::Relaxed) < 5_000 && began.elapsed() < std::time::Duration::from_secs(20)) {
                k += 1;
                if k % 6 == 0 {
                    frame += 1;
                    stay::FRAME_IN_TEST.set(Some(frame));
                }
                take(&mut copy, &guard(one, one + N * BLOCK).expect("a view"));
            }
            stop.store(true, Ordering::SeqCst);
            writer.join().expect("the writer");
            take(&mut copy, &guard(one, one + N * BLOCK).expect("a view"));
            // SAFETY: the test's own view, quiet now.
            let now = unsafe { std::slice::from_raw_parts(one as *const u8, N * BLOCK) };
            for i in 0..N {
                assert!(
                    copy[i * BLOCK..][..BLOCK] == now[i * BLOCK..][..BLOCK],
                    "port {port}, frames {frames}: block {i} of the copy is behind memory ({} writes)",
                    writes.load(Ordering::Relaxed)
                );
            }
            assert!(writes.load(Ordering::Relaxed) > 100, "the writer hardly wrote");
            drop_views(section, &[one, two], N * BLOCK);
            ALIAS_RUNS_IN_TEST.set(None);
            ONE_HOLD_IN_TEST.set(None);
            stay::FRAMES_ON_IN_TEST.set(None);
            stay::FRAME_IN_TEST.set(None);
            PORT_GUARD_IN_TEST.set(false);
        }
    }

    /// With the strategy off a block written at every asking is guarded at every asking, as before.
    #[test]
    fn with_stay_open_off_a_block_written_at_every_asking_is_guarded_each_time() {
        stay::ON_IN_TEST.set(Some(false));
        let (section, one, two) = two_views(BLOCK);
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        for n in 0..8u8 {
            // SAFETY: a view, opened by the handler.
            unsafe { ((one + 8) as *mut u8).write(n) };
            assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
            assert!(!writable(one));
        }
        drop_views(section, &[one, two], BLOCK);
        stay::ON_IN_TEST.set(None);
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let (section, one, two) = two_views(BLOCK);
        crate::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| loop {
            // SAFETY: a byte of the section's only page.
            let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
            // (Other tests hold changes of mapping.)
            if done != Beside::Cannot {
                return done;
            }
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two) && !published(one, one + BLOCK) && !published(two, two + BLOCK));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        // Opened by a fault, it is told by that.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
        crate::title_memory_section_gone(section);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        assert_eq!(guard(one, one + SIZE), Some(pages(one)));
        assert_eq!(guard(two, two + SIZE), Some(pages(two)));
        let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = if copy == real as *const () as usize {
            crate::titlewrite::copy_for_test(real as *const () as usize)
        } else {
            copy
        };
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            while title_memory_reading_now().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times: {:?}", crate::titlewrite::DONE);
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
        crate::title_memory_section_gone(section);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn what_is_taken_again_is_what_was_written() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The set of blocks against another of the same.
    #[test]
    fn blocks_are_a_set() {
        let (set, mut other) = (Blocks::new(), BTreeSet::new());
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..40_000 {
            // About the ends of pieces and words.
            let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            if next(3) == 0 {
                assert_eq!(set.remove(block), other.remove(&block));
            } else {
                assert_eq!(set.insert(block), other.insert(block));
            }
            assert_eq!(set.contains(block), other.contains(&block));
            if round % 64 == 0 {
                let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                assert_eq!(set.len(), other.len());
            }
        }
        assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        let (section, one, two) = two_views(BLOCK);
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// What Windows says of one page is what the region around it says of
    /// it: a committed page that can be written, one that can only be read
    /// and one that is only reserved, in private memory and in a view; of a
    /// page it does not have in memory the region is asked.
    /// (`VEXPORT_PAGE_ASK`.)
    #[test]
    fn a_fault_asks_about_its_one_page() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        const KERNEL_PAGE: usize = 4096;
        let protect = |at: usize, to: u32| {
            let mut old = 0;
            // SAFETY: a committed page of the test's own.
            assert_ne!(unsafe { VirtualProtect(at as *const _, KERNEL_PAGE, to, &mut old) }, 0);
        };
        // SAFETY: four pages reserved, the first three committed; freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 4 * KERNEL_PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        // SAFETY: inside the reservation.
        assert_ne!(unsafe { VirtualAlloc(p as *const _, 3 * KERNEL_PAGE, MEM_COMMIT, PAGE_READWRITE) } as usize, 0);
        let (written, read_only, untouched, reserved) = (p, p + KERNEL_PAGE, p + 2 * KERNEL_PAGE, p + 3 * KERNEL_PAGE);
        // SAFETY: committed pages of ours.
        unsafe {
            (written as *mut u8).write(1);
            (read_only as *mut u8).write(1);
        }
        protect(read_only, PAGE_READONLY);
        assert_eq!(page_protection(written), Some((PAGE_READWRITE, false)));
        assert_eq!(page_protection(read_only), Some((PAGE_READONLY, false)));
        // (Committed and never touched: not in memory, unless Windows brought
        // it in beside its neighbour.)
        assert!(matches!(page_protection(untouched), None | Some((PAGE_READWRITE, false))));
        assert_eq!(page_protection(reserved), None);
        for (at, can) in [(written, true), (read_only, false), (untouched, true), (reserved, false)] {
            assert_eq!(writable(at), can, "page {}", (at - p) / KERNEL_PAGE);
            assert_eq!(writable_region(at), can, "page {} by its region", (at - p) / KERNEL_PAGE);
        }
        assert!(!readable_view(written), "private memory is no view");
        // Made writable again, as a fault of another thread opens a block.
        protect(read_only, PAGE_READWRITE);
        assert_eq!(page_protection(read_only), Some((PAGE_READWRITE, false)));
        assert!(writable(read_only));
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };

        // A view, as title memory is: read-only as a guard leaves it, and open again.
        let (section, one, two) = two_views(BLOCK);
        // SAFETY: the views just mapped.
        unsafe {
            (one as *mut u8).write(1);
            assert_eq!((two as *const u8).read(), 1);
        }
        assert_eq!(page_protection(one), Some((PAGE_READWRITE, true)));
        assert!(writable(one) && readable_view(one));
        // (A page of the view nothing touched.)
        assert!(matches!(page_protection(one + KERNEL_PAGE), None | Some((PAGE_READWRITE, true))));
        assert!(writable(one + KERNEL_PAGE) && readable_view(one + KERNEL_PAGE));
        protect(one, PAGE_READONLY);
        assert_eq!(page_protection(one), Some((PAGE_READONLY, true)));
        assert!(!writable(one) && !writable_region(one) && readable_view(one));
        assert!(writable(two), "the other view of the page is as it was");
        protect(one, PAGE_READWRITE);
        assert_eq!(page_protection(one), Some((PAGE_READWRITE, true)));
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }

    /// Addresses no test maps anything at: what is asked of them is only
    /// who waits for whom.
    const FAR: usize = 0x7a00_0000_0000;

    /// Runs `f` on a thread of its own; what tells when it is done.
    fn beside(f: impl FnOnce() + Send + 'static) -> (std::thread::JoinHandle<()>, mpsc::Receiver<()>) {
        let (done, wait) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            f();
            let _ = done.send(());
        });
        (thread, wait)
    }

    /// A read that names its range waits for a change that touches the range,
    /// and a change for the named reads of what it touches. (Who goes on
    /// beside whom is asked of the table itself, below: other tests change
    /// mappings in this process, and a test that held one of these while it
    /// waited for a thread of its own to pass could wait for them in a ring.)
    #[test]
    fn a_named_read_and_a_change_of_its_memory_wait_for_each_other() {
        use super::{title_memory_reading_range, title_memory_remapping_of};
        // A change holds two spans; a read of a byte of the second does not begin.
        let changing = title_memory_remapping_of(&[(FAR, FAR + 0x1_0000), (FAR + 0x4_0000, FAR + 0x5_0000)]);
        let (touched, done) = beside(|| drop(title_memory_reading_range(FAR + 0x4_ffff, 16)));
        assert!(done.recv_timeout(Duration::from_millis(100)).is_err(), "a read began in memory being changed");
        drop(changing);
        done.recv_timeout(Duration::from_secs(60)).expect("the read went on after the change");
        touched.join().unwrap();
        // A read holds a range; a change of a view around its second page does not begin.
        const AT: usize = FAR + 0x100_0000;
        let reading = title_memory_reading_range(AT + 0x1_0000, 0x2_0000);
        let (touching, done) = beside(|| drop(title_memory_remapping_of(&[(AT + 0x2_0000, AT + 0x3_0000)])));
        assert!(done.recv_timeout(Duration::from_millis(100)).is_err(), "the mapping changed under a named read");
        drop(reading);
        done.recv_timeout(Duration::from_secs(60)).expect("the change went on after the read");
        touching.join().unwrap();
    }

    /// What touches what, to the byte: a change's spans and a read's range
    /// that only meet at their ends do not wait for each other, and a change
    /// that names nothing touches everything.
    #[test]
    fn only_what_touches_waits() {
        use super::{Spans, joined};
        let mut spans = Spans { last: 2, changing: Vec::new(), reading: Vec::new() };
        spans.changing.push((1, joined(&[(0x1_0000, 0x2_0000), (0x4_0000, 0x5_0000)])));
        // A read: between the spans, at their ends, inside one.
        assert!(!spans.changes(0x2_0000, 0x4_0000));
        assert!(!spans.changes(0, 0x1_0000) && !spans.changes(0x5_0000, 0x6_0000));
        assert!(spans.changes(0x1_ffff, 0x2_0000) && spans.changes(0x3_ffff, 0x4_0001) && spans.changes(0, usize::MAX));
        // A change: the reads under way in its spans, and no others.
        spans.reading.push((0x2_0000, 0x4_0000));
        assert!(!spans.read(1));
        spans.reading.push((0x4_8000, 0x4_8010));
        assert!(spans.read(1));
        // One that says nothing of what it touches waits for every read, and every read for it.
        spans.changing.push((2, joined(&[(0, usize::MAX)])));
        assert!(spans.read(2) && spans.changes(0x2_0000, 0x2_0001));
        spans.reading.clear();
        assert!(!spans.read(1) && !spans.read(2));
        // A change that is done is no longer in the table: nothing waits for it.
        assert!(!spans.read(7));
    }

    /// The spans a change declares are kept in order, those that touch as one.
    #[test]
    fn declared_spans_are_joined() {
        use super::joined;
        assert_eq!(joined(&[(30, 40), (10, 20), (20, 25), (5, 5), (38, 50)]), vec![(10, 25), (30, 50)]);
        assert_eq!(joined(&[(0, usize::MAX), (7, 9)]), vec![(0, usize::MAX)]);
        assert!(joined(&[]).is_empty());
    }
}

#[cfg(test)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(0, 0);
    }

    /// The same with renderer port #6 ([`super::port_guard`]): faults and
    /// refreshes beside one another under the shared lock, each block's state
    /// changed by the holder of its claim.
    #[test]
    #[ignore = "beside the crate's other tests one of those fails in a run of ten or twenty (so it does with the port off in these: more views that come and go); run by name: cargo test -p vexport-gpu --lib with_port_6 -- --ignored"]
    fn no_write_to_views_is_lost_between_askers_with_port_6() {
        writes_to_views_are_not_lost::<1>(0, 1);
    }

    /// Pages at three addresses, a view coming and going, with port #6; and
    /// with half the threads under the shared lock and half under the lock
    /// alone (the switch changes in an A/B run).
    #[test]
    #[ignore = "beside the crate's other tests one of those fails in a run of ten or twenty (so it does with the port off in these: more views that come and go); run by name: cargo test -p vexport-gpu --lib with_port_6 -- --ignored"]
    fn no_write_through_another_view_is_lost_with_port_6() {
        writes_to_views_are_not_lost::<3>(0, 1);
        writes_to_views_are_not_lost::<3>(0, 2);
    }

    /// Resting blocks with port #6, hot ones resting longer.
    #[test]
    #[ignore = "beside the crate's other tests one of those fails in a run of ten or twenty (so it does with the port off in these: more views that come and go); run by name: cargo test -p vexport-gpu --lib with_port_6 -- --ignored"]
    fn no_write_to_resting_views_is_lost_with_port_6() {
        writes_to_views_are_not_lost::<3>(50, 1);
        writes_to_views_are_not_lost::<1>(50, 2);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(50, 0);
        writes_to_views_are_not_lost::<3>(50, 0);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `VEXPORT_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        writes_to_views_are_not_lost::<3>(0, 0);
    }

    /// `port`: 0, renderer port #6 off; 1, on in all threads; 2, on in every
    /// other thread.
    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64, port: u8) {
        let rest = std::time::Duration::from_micros(rest);
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let port6 = |what: usize| super::PORT6[what].load(std::sync::atomic::Ordering::Relaxed);
        let port6_before = [super::P6_FAULTS, super::P6_GUARDS].map(port6);
        let past = std::sync::atomic::AtomicUsize::new(0);
        let title_beside = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::PORT_GUARD_IN_TEST.set(port == 1);
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + THREADS * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..THREADS {
                let (by_bits, past, title_beside) = (&by_bits, &past, &title_beside);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::PORT_GUARD_IN_TEST.set(port == 1 || port == 2 && t % 2 == 1);
                    super::HOT_IN_TEST.set(if rest.is_zero() { 0 } else { 20 });
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..500 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        #[allow(unused_assignments)]
                        let mut how = 0;
                        let (at, last) = (all[asked], &mut last[asked]);
                        if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            let word = through + page * PAGE + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            // (Some as a copy of the title's, or a store of it, does.)
                            if next(3) == 0
                                && super::put_beside(word / PAGE, 1, |delta| unsafe {
                                    (word.wrapping_add(delta) as *mut u64).write_volatile(3);
                                }) == super::Beside::Done
                            {
                                title_beside.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}, beside: {number} is not after {}", last[page]);
                                for l in &mut last[from..to] {
                                    *l = now;
                                }
                                continue;
                            }
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            how = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::inplace::beside(word, 8));
                            if let Some(to) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                how += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    how += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        if port != 0 {
            let after = [super::P6_FAULTS, super::P6_GUARDS].map(port6);
            assert!(after[0] > port6_before[0] && after[1] > port6_before[1], "port 6: no fault or guard under the shared lock");
        }
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        assert!(title_beside.into_inner() > 0, "nothing of the title's was put in beside the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
                                    GetCurrentProcess(),
                                    to as *const _,
                                    (block * PAGE) as u64,
                                    PAGE,
                                    MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    std::ptr::null_mut(),
                                    0,
                                );
                                assert_eq!(view.Value as usize, to);
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
    }
}

/// Renderer port #7 ([`port_journal`]): the journal's notes in parts.
#[cfg(test)]
mod port7_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use windows_sys::Win32::System::Memory::*;

    fn rng(seed: &mut u64, n: usize) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize % n.max(1)
    }

    /// The parts of a range, its pieces, and what is read of it a part at a
    /// time or holding its parts, over ranges across the parts' bounds.
    #[test]
    fn parts_pieces_and_ranges_agree() {
        const P: usize = 1 << SHARD_SHIFT;
        assert_eq!(shards_of(0, 0), 0);
        assert_eq!(shards_of(0, 1), 1);
        assert_eq!(shards_of(P - 1, P + 1), 0b11);
        assert_eq!(shards_of(63 * P, 65 * P), 1 << 63 | 1);
        assert_eq!(shards_of(5, 5 + SHARDS * P), u64::MAX);
        assert_eq!(
            pieces(P - 2, 2 * P + 3).unwrap().collect::<Vec<_>>(),
            [(P - 2, P), (P, 2 * P), (2 * P, 2 * P + 3)]
        );
        assert_eq!(pieces(7, 4).unwrap().next(), None);
        assert_eq!(pieces(usize::MAX - 1, usize::MAX).unwrap().next(), Some((usize::MAX - 1, usize::MAX)));
        assert!(pieces(0, 1 << 40).is_none());
        let notes = Notes::new();
        let mut want: BTreeMap<usize, u64> = BTreeMap::new();
        let mut seed = 7;
        for n in 1..4000u64 {
            let page = rng(&mut seed, 70 * P);
            let mut held = notes.hold(shards_of_pages([page]), true);
            held.note(page, WHOLE, n);
            want.insert(page, n);
        }
        for _ in 0..500 {
            let first = rng(&mut seed, 70 * P);
            let last = first + rng(&mut seed, 3 * P);
            let expected: Vec<(usize, u64)> = want.range(first..last).map(|(&p, &w)| (p, w)).collect();
            assert_eq!(notes.range(first, last), expected, "{first}..{last} a part at a time");
            assert_eq!(notes.hold(shards_of(first, last), false).range(first, last), expected, "{first}..{last} held");
        }
        // The whole space: each part once.
        assert_eq!(notes.range(0, usize::MAX / 2), want.iter().map(|(&p, &w)| (p, w)).collect::<Vec<_>>());
        assert_eq!(notes.hold(u64::MAX, false).range(0, usize::MAX / 2).len(), want.len());
    }

    /// Noted out of order (shared noters' numbers may come in any order): a
    /// page's note, and its parts', only go up.
    #[test]
    fn a_part_keeps_its_largest_note_and_a_clean_one_is_passed_over() {
        let mut s = Shard::new();
        assert_eq!(s.max_written, 0);
        s.note(3, WHOLE, 9);
        s.note(4, WHOLE, 5);
        s.note(3, WHOLE, 7);
        assert_eq!(s.max_written, 9);
        let mut notes = Notes::new();
        notes.shard_mut(3).note(3, WHOLE, 9);
        let mut seen = Vec::new();
        assert!(notes.all_newer(0, 8, 9, |p, w| {
            seen.push((p, w));
            false
        }));
        assert!(seen.is_empty(), "nothing is newer than 9");
        assert!(!notes.all_newer(0, 8, 8, |_, _| false));
        assert!(notes.all_newer(0, usize::MAX / 2, 9, |_, _| false));
        assert!(!notes.all_newer(0, usize::MAX / 2, 8, |_, _| false));
        assert!(notes.all_newer(0, 8, 8, |p, w| (p, w) == (3, 9)));
    }

    #[test]
    fn notes_only_go_up() {
        let mut s = Shard::new();
        assert_eq!(s.note(3, WHOLE, 9), 0);
        assert_eq!(s.note(3, 0b11, 5), 9);
        assert_eq!(s.written[&3], 9);
        assert_eq!(s.parts_since(3, 8), WHOLE, "all of it at 9");
        assert_eq!(s.note(3, 0b100, 12), 9);
        assert_eq!(s.parts_since(3, 9), 0b100);
        // An older whole note leaves the newer part as it is.
        assert_eq!(s.note(3, WHOLE, 10), 12);
        assert_eq!(s.parts_since(3, 10), 0b100);
        assert_eq!(s.parts_since(3, 9), WHOLE);
        assert_eq!(s.written[&3], 12);
    }

    /// Many threads note pages (holding their parts for writing, a number
    /// taken under them) and read ranges with a fresh number (holding their
    /// parts for reading), the parts taken in any mix: every reader sees
    /// every note of a lower number of its range's pages (what keeps a write
    /// from being lost), and nobody waits for ever. (A watchdog fails the
    /// test after 60 s.)
    #[test]
    #[ignore = "its check is quadratic: 20 s and more in an unoptimized build, past its own 60 s watchdog when the machine is busy; run by name, optimized: cargo test --profile diag -p vexport-gpu --lib port7_tests -- --ignored"]
    fn a_fresh_number_sees_every_lower_note_and_nobody_deadlocks() {
        const P: usize = 1 << SHARD_SHIFT;
        const THREADS: usize = 8;
        const ROUNDS: usize = 3000;
        static NOTES: Notes = Notes::new();
        static NUMBER: AtomicU64 = AtomicU64::new(0);
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // Per thread: what it noted (page, number) and what it read
            // (first, last, number, the notes read).
            type Read = (usize, usize, u64, Vec<(usize, u64)>);
            let logs: Vec<(Vec<(usize, u64)>, Vec<Read>)> = std::thread::scope(|s| {
                let all: Vec<_> = (0..THREADS)
                    .map(|t| {
                        s.spawn(move || {
                            let mut seed = t as u64 * 104_729 + 3;
                            let (mut noted, mut read) = (Vec::new(), Vec::new());
                            for _ in 0..ROUNDS {
                                let first = rng(&mut seed, 200 * P);
                                if rng(&mut seed, 2) == 0 {
                                    // A few pages, some far apart.
                                    let mut pages: Vec<usize> =
                                        (0..1 + rng(&mut seed, 6)).map(|_| first + rng(&mut seed, 3 * P)).collect();
                                    if rng(&mut seed, 4) == 0 {
                                        pages.push(rng(&mut seed, 200 * P));
                                    }
                                    let mut held = NOTES.hold(shards_of_pages(pages.iter().copied()), true);
                                    let now = NUMBER.fetch_add(1, Relaxed) + 1;
                                    for &p in &pages {
                                        held.note(p, WHOLE, now);
                                        noted.push((p, now));
                                    }
                                } else {
                                    let last = first + 1 + rng(&mut seed, 3 * P);
                                    let held = NOTES.hold(shards_of(first, last), false);
                                    let now = NUMBER.fetch_add(1, Relaxed) + 1;
                                    read.push((first, last, now, held.range(first, last)));
                                }
                            }
                            (noted, read)
                        })
                    })
                    .collect();
                all.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut by_page: std::collections::HashMap<usize, Vec<u64>> = Default::default();
            for (noted, _) in &logs {
                for &(p, n) in noted {
                    by_page.entry(p).or_default().push(n);
                }
            }
            by_page.values_mut().for_each(|v| v.sort_unstable());
            let mut checked = 0;
            for (_, read) in &logs {
                for (first, last, now, seen) in read {
                    let seen: std::collections::HashMap<usize, u64> = seen.iter().copied().collect();
                    for (&p, ns) in by_page.iter().filter(|(p, _)| (*first..*last).contains(*p)) {
                        // The highest note below the reader's number.
                        let below = ns.partition_point(|n| n < now);
                        if below > 0 {
                            let wanted = ns[below - 1];
                            let got = seen.get(&p).copied().unwrap_or(0);
                            assert!(got >= wanted, "page {p}: read {got} with number {now}, note {wanted} missed");
                            checked += 1;
                        }
                    }
                }
            }
            assert!(checked > 1000, "only {checked} checks");
            done.send(()).unwrap();
        });
        wait.recv_timeout(std::time::Duration::from_secs(60)).expect("the parts' holders deadlocked (or a check failed)");
    }

    /// The journal's functions themselves, with the switch on in all threads
    /// and in every other one (as in an A/B run): writers and askers of one
    /// region; a submission's one asking standing over another region, its
    /// thread writing there (told with `wrote` or found by its asking), and
    /// other threads asking about that region meanwhile. Whoever wrote a page
    /// before asking is told of that write.
    #[test]
    fn no_write_is_lost_with_port_7() {
        // (The submission's thread takes the one submission lock at each round, `ONE_SUBMISSION`, which keeps
        // other tests' submissions apart; holding it here as well would make that thread wait for this one.)
        askers_and_a_submission(1);
        askers_and_a_submission(2);
    }

    /// `port`: 1, renderer port #7 on in all threads; 2, in every other.
    fn askers_and_a_submission(port: u8) {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const HALF: usize = PAGES / 2;
        const THREADS: usize = 6;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        let shared_before = PORT7[P7_SHARED_NOTES].load(Relaxed);
        let skipped_before = PORT7[P7_SKIPPED].load(Relaxed);
        std::thread::scope(|s| {
            // Writers and askers of the first half.
            for t in 0..THREADS {
                s.spawn(move || {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || t % 2 == 0);
                    let mut last = [0u64; HALF];
                    let mut seed = t as u64 * 7919 + 1;
                    for _ in 0..2500 {
                        let page = rng(&mut seed, HALF);
                        let from = page - rng(&mut seed, page.min(8) + 1);
                        let to = page + 1 + rng(&mut seed, (HALF - page).min(8));
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                        // Now and then a no-op of the standing asking's.
                        if rng(&mut seed, 16) == 0 {
                            wrote(at + page * PAGE, 8);
                            ask_ahead_done();
                        }
                    }
                });
            }
            // Askers of the second half that write nothing there: they take
            // the kernel's answers from the submission's thread.
            for t in 0..2 {
                s.spawn(move || {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || t == 0);
                    let mut seed = t as u64 * 31 + 5;
                    for _ in 0..3000 {
                        let page = HALF + rng(&mut seed, HALF);
                        let to = (page + 1 + rng(&mut seed, 4)).min(PAGES);
                        let _ = writes(at + page * PAGE, at + to * PAGE, false);
                    }
                });
            }
            // The submission: writes pages of the second half, asks once over
            // all of it, writes more and tells `wrote`, reads everything from
            // the standing asking, ends it.
            s.spawn(move || {
                let mut last = [0u64; HALF];
                let mut seed = 99;
                for round in 0..400 {
                    let _one = ONE_SUBMISSION.lock().unwrap_or_else(|e| e.into_inner());
                    PORT_JOURNAL_IN_TEST.set(port == 1 || round % 2 == 0);
                    let before: Vec<usize> = (0..3).map(|_| rng(&mut seed, HALF)).collect();
                    for &p in &before {
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + (HALF + p) * PAGE) as *mut u64).write_volatile(round) };
                    }
                    let ranges: Vec<(usize, usize)> =
                        (0..4).map(|k| (at + (HALF + k * 6) * PAGE, at + (HALF + k * 6 + 6) * PAGE)).collect();
                    ask_once(&ranges);
                    let told = rng(&mut seed, HALF);
                    // SAFETY: committed memory of ours.
                    unsafe { ((at + (HALF + told) * PAGE + 64) as *mut u64).write_volatile(round) };
                    wrote(at + (HALF + told) * PAGE + 64, 8);
                    let mut read: Vec<usize> = before.iter().copied().chain([told]).collect();
                    read.sort_unstable();
                    read.dedup();
                    for p in read {
                        let (now, written) =
                            writes(at + (HALF + p) * PAGE, at + (HALF + p + 1) * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + HALF + p).map_or(0, |w| w.1);
                        assert!(number > last[p], "round {round}, page {p}: {number} is not after {}", last[p]);
                        last[p] = now;
                    }
                    ask_ahead_done();
                    ask_once_end();
                }
            });
        });
        assert!(PORT7[P7_SHARED_NOTES].load(Relaxed) > shared_before, "the shared notings ran");
        assert!(PORT7[P7_SKIPPED].load(Relaxed) > skipped_before, "needless takings alone were left out");
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}
