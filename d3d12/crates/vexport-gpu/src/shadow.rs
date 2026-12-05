//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// Whether a copy that no submission's shaders may be writing says so
/// without the lock of its declared ranges (`VEXPORT_PENDING_FAST=0`: the
/// lock is taken to find the list empty, as before).
///
/// Every refresh asks it once or twice (`Shadow::update`,
/// `Shadow::nothing_new`, the looks under flights' writes): some 8,500
/// refreshes a frame on several threads, and nearly every copy has no such
/// range. The mark is written under the same lock as the list, so one that
/// reads it sees what it would have seen with the lock taken just before or
/// just after. (After XaviFortes/VIctory-RDNA fdfb306.)
fn pending_fast() -> bool {
    crate::toggled!("VEXPORT_PENDING_FAST")
}

/// Whether the refresh of a host copy costs what is dirty and not what is
/// asked: the pages never copied found by a bitmask, the runs planned from
/// the pages written, the changed dwords of a take compared with AVX2 from
/// any address, and the lists of a card side read without their locks
/// (`VEXPORT_REFRESH_DIRTY=0`: every page of the range looked at one by one,
/// as before). The marks are kept up either way, so the switch may change
/// while the title runs.
///
/// The submitting thread spent 21-54 ms a frame on 6,400 refreshes, 5,180 of
/// them known to copy nothing.
/// (Ported from TaynanGT/Vice-Tay db28bb8 and c289a95.)
fn refresh_dirty() -> bool {
    crate::toggled!("VEXPORT_REFRESH_DIRTY")
}

/// Of a [`Shadow`], under one lock that those who only read share
/// (`Shadow::nothing_new` took two locks, one inside the other, for each
/// refresh): per page of title memory the asking after which it was last
/// copied, and the ranges taken whole.
struct CopiedState {
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never). Set through
    /// [`CopiedState::set`] only, which keeps `uncopied_bits`.
    pages: Vec<u64>,
    /// Bit `i` (word `i / 64`, bit `i % 64`) is 1 iff `pages[i] == 0`: the
    /// pages never copied, found 64 at a time. Unused high bits of the last
    /// word are 0.
    uncopied_bits: Vec<u64>,
    /// How many pages are 0.
    uncopied: usize,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `pages`.
    ranged: [(usize, usize, u64); 2],
}

/// What [`CopiedState::plan_stale`] plans: the coalesced byte runs
/// `(from, to, known)`, and `(page, taken)` of the pages taken before and
/// written since.
type Plan = (Vec<(usize, usize, bool)>, Vec<(usize, u64)>);

impl CopiedState {
    fn new(pages: usize) -> Self {
        let words = pages.div_ceil(64);
        let mut uncopied_bits = vec![u64::MAX; words];
        if pages % 64 != 0 {
            uncopied_bits[words - 1] = (1u64 << (pages % 64)) - 1;
        }
        Self { pages: vec![0; pages], uncopied_bits, uncopied: pages, ranged: Default::default() }
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known).
    fn ranged(&self, from: usize, to: usize) -> u64 {
        self.ranged.iter().filter(|r| r.0 <= from && to <= r.1).map(|r| r.2).max().unwrap_or(0)
    }

    /// Page `index` was copied after asking `now` (0: never). A page that is
    /// not in the copy is left alone.
    fn set(&mut self, index: usize, now: u64) {
        let Some(slot) = self.pages.get_mut(index) else {
            return;
        };
        if *slot == 0 && now != 0 {
            self.uncopied -= 1;
            self.uncopied_bits[index / 64] &= !(1u64 << (index % 64));
        } else if *slot != 0 && now == 0 {
            self.uncopied += 1;
            self.uncopied_bits[index / 64] |= 1u64 << (index % 64);
        }
        *slot = now;
    }

    /// How many pages were copied at least once.
    fn copied_count(&self) -> usize {
        self.pages.len() - self.uncopied
    }

    /// Whether every page index in `lo..=hi` was copied whole at least once.
    fn range_all_copied(&self, lo: usize, hi: usize) -> bool {
        if lo > hi || self.uncopied == 0 {
            return true;
        }
        let (first_w, last_w) = (lo / 64, hi / 64);
        let lo_mask = u64::MAX << (lo % 64);
        let hi_mask = u64::MAX >> (63 - (hi % 64));
        if first_w == last_w {
            return self.uncopied_bits[first_w] & lo_mask & hi_mask == 0;
        }
        self.uncopied_bits[first_w] & lo_mask == 0
            && self.uncopied_bits[first_w + 1..last_w].iter().all(|&w| w == 0)
            && self.uncopied_bits[last_w] & hi_mask == 0
    }

    /// The lowest page index in `from_idx..=hi` that was never copied whole.
    fn next_uncopied(&self, from_idx: usize, hi: usize) -> Option<usize> {
        if from_idx > hi || self.uncopied == 0 {
            return None;
        }
        let mut w = from_idx / 64;
        let last_w = hi / 64;
        let mut word = self.uncopied_bits[w] & (u64::MAX << (from_idx % 64));
        loop {
            if w == last_w {
                word &= u64::MAX >> (63 - (hi % 64));
            }
            if word != 0 {
                return Some(w * 64 + word.trailing_zeros() as usize);
            }
            if w == last_w {
                return None;
            }
            w += 1;
            word = self.uncopied_bits[w];
        }
    }

    /// Where the entries of `written` (by page, in order) from page
    /// `first_page` on begin.
    fn written_start(written: &[(usize, u64)], first_page: usize) -> usize {
        if written.len() > 8 {
            written.partition_point(|&(p, _)| p < first_page)
        } else {
            written.iter().take_while(|&&(p, _)| p < first_page).count()
        }
    }

    /// Of the page indexes `lo..=hi` (`base`'s page is 0), in order, those a
    /// refresh takes from title memory, each with the asking it was taken
    /// after (0: never) to `visit`: the never copied and those `written`
    /// after their copy, found from the bitmask and the sorted `written`
    /// and not by looking at every page. `ranged` (not 0) is the asking
    /// after which a range that holds them was taken whole: no page is
    /// then never copied, and a page's own note counts if it is later.
    fn each_stale(&self, base: usize, lo: usize, hi: usize, ranged: u64, written: &[(usize, u64)], mut visit: impl FnMut(usize, u64)) {
        let last = base + hi;
        let mut wi = Self::written_start(written, base + lo);
        // Every page was copied: only the pages written can be stale.
        if ranged != 0 || self.range_all_copied(lo, hi) {
            let mut seen = usize::MAX;
            for &(page, write) in &written[wi..] {
                if page > last {
                    break;
                }
                let taken = self.pages[page - base].max(ranged);
                if write > taken && page != seen {
                    seen = page;
                    visit(page - base, taken);
                }
            }
            return;
        }
        // Sparse merge of the pages never copied (by the bitmask) and the
        // dirty entries of `written`, skipping the clean pages in between.
        let mut next_u = self.next_uncopied(lo, hi);
        loop {
            while wi < written.len() && written[wi].0 <= last {
                let (page, write) = written[wi];
                let at = self.pages[page - base];
                if at == 0 || write > at {
                    break;
                }
                wi += 1;
            }
            let next_w = (wi < written.len() && written[wi].0 <= last).then(|| written[wi].0 - base);
            let skip_entries = |wi: &mut usize, idx: usize| {
                while *wi < written.len() && written[*wi].0 == base + idx {
                    *wi += 1;
                }
            };
            let (idx, taken) = match (next_u, next_w) {
                (Some(u), Some(w)) if u < w => {
                    next_u = self.next_uncopied(u + 1, hi);
                    (u, 0)
                }
                (Some(u), Some(w)) if w < u => {
                    skip_entries(&mut wi, w);
                    (w, self.pages[w])
                }
                (Some(u), Some(_)) => {
                    next_u = self.next_uncopied(u + 1, hi);
                    skip_entries(&mut wi, u);
                    (u, 0)
                }
                (Some(u), None) => {
                    next_u = self.next_uncopied(u + 1, hi);
                    (u, 0)
                }
                (None, Some(w)) => {
                    skip_entries(&mut wi, w);
                    (w, self.pages[w])
                }
                (None, None) => break,
            };
            visit(idx, taken);
        }
    }

    /// What the dense walk of [`Shadow::copy_stale`] decides over
    /// `[from, to)`, without walking the pages: the coalesced byte runs
    /// `(from, to, known)` to copy from title memory, and `(page, taken)` for
    /// the pages taken before and written since; the pages the range holds
    /// whole are noted copied at `now`. Metadata only.
    #[allow(clippy::too_many_arguments)]
    fn plan_stale(&mut self, base: usize, start: usize, end: usize, from: usize, to: usize, now: u64, ranged: u64, written: &[(usize, u64)]) -> Plan {
        let (mut runs, mut again_at) = (Vec::new(), Vec::new());
        if from >= to {
            return (runs, again_at);
        }
        let (lo, hi) = (from / PAGE - base, (to - 1) / PAGE - base);
        let mut stale: Vec<(usize, u64)> = Vec::new();
        self.each_stale(base, lo, hi, ranged, written, |idx, taken| stale.push((idx, taken)));
        let cut = |runs: &mut Vec<(usize, usize, bool)>, (a, b, known): (usize, usize, bool)| {
            runs.push(((a * PAGE).max(from), (b * PAGE).min(to), known));
        };
        let mut run: Option<(usize, usize, bool)> = None;
        for (idx, taken) in stale {
            let page = base + idx;
            // A page only partly in the range is copied in part: it stays
            // stale for the rest.
            if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                self.set(idx, now);
            }
            // Cut where pages taken before meet pages never taken.
            let again = taken != 0;
            if again {
                again_at.push((page, taken));
            }
            run = match run {
                Some((a, b, known)) if page == b && known == again => Some((a, page + 1, known)),
                Some(done) => {
                    cut(&mut runs, done);
                    Some((page, page + 1, again))
                }
                None => Some((page, page + 1, again)),
            };
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some(done) = run {
            cut(&mut runs, done);
        }
        (runs, again_at)
    }

    /// [`stale_pages_in`] of `[a, e)` without walking the pages.
    fn stale_pages_in(&self, base: usize, a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
        let mut out = Vec::new();
        if let Some((lo, hi)) = self.span(base, a, e) {
            self.each_stale(base, lo, hi, 0, written, |idx, _| out.push(base + idx));
        }
        out
    }

    /// Whether [`CopiedState::stale_pages_in`] holds a page, without making
    /// the list.
    fn has_stale_in(&self, base: usize, a: usize, e: usize, written: &[(usize, u64)]) -> bool {
        let Some((lo, hi)) = self.span(base, a, e) else {
            return false;
        };
        if !self.range_all_copied(lo, hi) {
            return true;
        }
        let w_start = Self::written_start(written, base + lo);
        written[w_start..].iter().take_while(|&&(page, _)| page <= base + hi).any(|&(page, write)| write > self.pages[page - base])
    }

    /// The page indexes (`base`'s page is 0) of the part of `[a, e)` that is
    /// in the copy.
    fn span(&self, base: usize, a: usize, e: usize) -> Option<(usize, usize)> {
        if a >= e {
            return None;
        }
        let first = (a / PAGE).max(base);
        let last_excl = e.div_ceil(PAGE).min(base.saturating_add(self.pages.len()));
        (first < last_excl).then(|| (first - base, last_excl - 1 - base))
    }
}

pub(crate) mod elide;
#[cfg(test)]
mod ro_bar_tests;
mod ro_windows;
/// For `crate::residency::drop` (`VEXPORT_DROP_REBUILDABLE`).
pub(crate) mod rebuild;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// What was copied when ([`CopiedState`]).
    copied: RwLock<CopiedState>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Whether `pending` holds a range: written under its lock, read without
    /// ([`Shadow::may_pend`]).
    has_pending: std::sync::atomic::AtomicBool,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether a draw's ask ([`find_any`]) ever took the window: such asks
    /// take the longest window in their cell that holds them, and one let go
    /// for a larger window that begins below the cell would be made again
    /// ([`let_go_for_larger`]).
    asked_any: std::sync::atomic::AtomicBool,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// Whether shaders' writes are left out of the copy-back: watching, promoted, or demoted for good
    /// (`elide`, `VEXPORT_COPYBACK_ELIDE`).
    elide: AtomicU8,
    /// What the watching has seen of uploads and fetches.
    elide_track: Mutex<elide::Tracker>,
    /// Whether its title memory is write-combined ([`Shadow::write_combined`],
    /// `VEXPORT_WC_NO_BACK`): 0 not known yet, 1 no, 2 yes, 3 yes and said.
    wc: AtomicU8,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// With `crate::policy::Strategy::GpuReadOnlyInBar`: a title buffer copy wholly in GPU read-only memory whose
    /// one buffer lies in card memory the CPU maps ([`ro_bar_for`]): `data` is that mapping, only ever written, and
    /// there is no CPU side. Shader writes declared over it are left out ([`Shadow::gpu_writes`]).
    ro_bar: bool,
    /// With `crate::policy::Strategy::GpuReadOnlyWindowAlias`: a window wholly in GPU read-only memory that is no copy
    /// of its own. Its buffer is placed over the memory of this larger window, which holds it, at its offset there
    /// (`data` points into that window's mapping): refreshes and the asks about them are the larger window's
    /// ([`ro_windows`]); shader writes declared over it are left out. Held for as long as this copy lives.
    alias: Option<Arc<Shadow>>,
    /// Of a window made with `crate::policy::Strategy::GpuReadOnlyWindowAlias` on: the heap of ours `buffer` is placed
    /// in and where it begins there, so that windows inside it may be placed over it ([`ro_windows`]).
    heap: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// With [`slot_move`]: the copy of the larger window holding this one
    /// that its views move to. Once set, every refresh of this copy and every
    /// write declared on it is also one of that copy ([`Shadow::refresh`],
    /// [`Shadow::gpu_writes`]), for as long as this copy lives; never another.
    forward: std::sync::OnceLock<Arc<Shadow>>,
    /// Whether views of this copy may be made on `forward` now ([`Move`]).
    forward_ready: std::sync::atomic::AtomicBool,
    /// The console's class of the title memory at `start`, looked up once
    /// when the copy is made: its slot in `crate::memclass`'s sync cost by
    /// class (with diagnostics; `memclass::NO_CLASS` without). A copy that
    /// spans classes counts in the one at its start.
    class: u8,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<crate::hashslab::Hashes>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// Whether `dirty` holds a range: written under its lock, read without
    /// (`VEXPORT_REFRESH_DIRTY`). Unlike `touched` it goes down only after
    /// `sent` and `has_sent` hold what `dirty` held, so one that finds it
    /// down and then `has_sent` up misses no range on its way from the one
    /// to the other.
    has_dirty: std::sync::atomic::AtomicBool,
    /// Whether `sent` holds a send: written under its lock, read without.
    has_sent: std::sync::atomic::AtomicBool,
    /// With `crate::policy::Strategy::CardCompare4K`: the hashes of each 4 KiB page of the card side, as `before`
    /// holds those of each 64 KiB piece. Made at the first compare at that grain.
    fine: Mutex<Option<crate::hashslab::Hashes>>,
    /// Which of the two holds the hashes of the card side as it was last sent up (or hashed whole): the grain's
    /// shift (16 for `before`, 12 for `fine`), 0 before either was filled. Only the grain a submission compares at
    /// is hashed again after a send, so the other goes stale, and a copy is hashed whole at the grain of the first
    /// compare that finds this another (`crate::host`'s `card_before`, under its lock).
    hashed: std::sync::atomic::AtomicU32,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// With `crate::policy::Strategy::WriteCombinedInBar`: the card's side is in card memory the CPU maps, and this
    /// is its mapping ([`Bar`]).
    bar: Option<Bar>,
}

/// Of a copy whose card side lies in card memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`,
/// `crate::policy::Strategy::WriteCombinedInBar`, [`card_bar_for`]).
///
/// What the refresh takes of title memory goes into the CPU's side as before and from there straight into the
/// card's side through the mapping ([`Shadow::card_took_runs`]): no copy on the card in `Host::card_before`, which
/// only hashes those pieces again (they are noted in `Card::dirty` for that, and for what the landing leaves out,
/// `Card::skip`). The CPU's side stays: it is what every merge, take and check reads, and the mapping is never read
/// (uncached: a bus round trip each few bytes).
///
/// Not straight, but sent up on the card as before (`queued`): bytes that are not the title's CPU's own writes, which
/// must reach the card in the order of the queue and not under submissions still in the air: what lands or merges
/// ([`Shadow::card_merge`], [`Shadow::merge_under_writes`]), what goes up again ([`Shadow::resend`]), and title memory
/// that our own steps wrote when they were prepared (the title's buffer copies, [`send_copied`], copies at their place,
/// copies of memory to memory: [`ours_wrote`]), whose 64 KiB pages go that way for as long as the copy lives (`ours`).
/// The title's CPU does not write what submissions in the air still read (as `windows_own` says of the windows in
/// such memory); our steps stand for the title's GPU, whose writes come in the order of its queue.
struct Bar {
    /// The mapping of the card's side (written only).
    at: usize,
    /// Offsets whose bytes go up by a copy on the card (`Card::dirty` holds them too), taken with `Card::dirty`.
    queued: Mutex<Vec<(usize, usize)>>,
    /// A bit per 64 KiB page of title memory (from the one the copy starts in): written by our own steps once, and
    /// so sent up on the card from then on.
    ours: Mutex<Vec<u64>>,
    /// Whether any bit of `ours` is set.
    any_ours: std::sync::atomic::AtomicBool,
}

impl Bar {
    fn new(at: usize) -> Bar {
        Bar {
            at,
            queued: Mutex::default(),
            ours: Mutex::default(),
            any_ours: Default::default(),
        }
    }
}

impl Card {
    /// The ranges of offsets `[from, to)` whose bytes a fetch sent after
    /// `fetched_after` did not see: those not gone up yet (`dirty`) and those
    /// sent after it (`sent`).
    ///
    /// With `VEXPORT_REFRESH_DIRTY`, a copy with neither is told without
    /// either lock: `has_dirty` is read first, and `Shadow::card_take` puts
    /// `has_sent` up before it takes `has_dirty` down, so that one that finds
    /// them both down saw no range in the move from the one to the other
    /// (the order of TaynanGT/Vice-Tay db28bb8, c289a95).
    fn skip(&self, from: usize, to: usize, fetched_after: u64) -> Vec<(usize, usize)> {
        let fast = refresh_dirty();
        if fast && !self.has_dirty.load(Ordering::Acquire) && !self.has_sent.load(Ordering::Acquire) {
            return Vec::new();
        }
        let dirty = self.dirty.lock().unwrap_or_else(|e| e.into_inner());
        let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        if !fast || self.has_sent.load(Ordering::Acquire) {
            let sent = self.sent.lock().unwrap_or_else(|e| e.into_inner());
            sent.near(fetched_after, from, to, &mut skip);
        }
        skip
    }
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VEXPORT_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
///
/// Not on an integrated GPU (`crate::placement`): its "card memory" is the PC's, so a second side would double the
/// bytes in the same memory and add a copy between them.
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_CARD_BUFFERS").is_none_or(|v| v != "0"))
        && crate::placement::separate_card_memory()
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, 512)
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VEXPORT_CARD_BUFFERS_MIN_MB` /
/// `VEXPORT_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VEXPORT_CARD_BUFFERS_MIN_MB` and `VEXPORT_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("VEXPORT_CARD_BUFFERS_MIN_MB"),
            explicit_card_buffers_mb(),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VEXPORT_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// `VEXPORT_CARD_BUFFERS_MB` as [`card_limits`] reads it, if it is set to a
/// number: the same reading for what copies may take and for what the
/// texture queue keeps for them ([`card_room_kept`]).
fn explicit_card_buffers_mb() -> Option<u64> {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| std::env::var("VEXPORT_CARD_BUFFERS_MB").ok().and_then(|v| v.trim().parse().ok()))
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VEXPORT_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VEXPORT_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    // (`reservation_limits`: that cap, unless the budgets are kept in full.)
    let (buffers, windows) =
        reservation_limits(card_limits().1, explicit_card_buffers_mb().is_some(), window_card_most(), reserve_card_budgets());
    remaining_card_room(
        buffers,
        CARD_BYTES[0].load(Ordering::Relaxed),
        CARD_REFUSED[1].load(Ordering::Relaxed),
        windows,
        WINDOW_CARD_BYTES.load(Ordering::Relaxed),
    )
}

/// Whether the texture queue keeps the card room of the budgets as they are
/// set, and windows go to the card up to the line title buffers do
/// (`VEXPORT_CARD_RESERVE_BUDGETS=1`; off by default: unset or anything else
/// is as before).
///
/// Without it the queue keeps at most 1 GiB for the copies of title buffers
/// ([`card_room_kept`]), whatever `VEXPORT_CARD_BUFFERS_MB` says (the NVIDIA
/// launcher says 1,536), and nothing for the windows outside buffers
/// (`VEXPORT_CARD_WINDOWS_MB`, [`window_card_most`]), which are turned down
/// from eight tenths of the card's budget on ([`window_room_for`]). The
/// queue fills the card to its own line above that, so only the windows of
/// the first minute in the world got a side on the card and every later one
/// stayed in the PC's memory, where each draw that takes its vertices,
/// indices or constants from it has the card fetch them over the bus.
///
/// With it the queue counts as used: the whole of a buffer budget that is
/// set (the default one still at most 1 GiB), and what the windows' budget
/// has left; and a window is made up to 97 hundredths of the card's budget,
/// as a title buffer's copy is (its room was kept). What it costs is the
/// textures' share of the card, by the budgets at most.
///
/// Ported from TaynanGT/Vice-Tay f3dfb5b (GPL-3.0-or-later), whose NVIDIA
/// presets for cards of 10 to 19 GB set it together with 1,024 MB of
/// windows (`docs/rtx4070-performance.md` there). That later windows stay
/// in the PC's memory was also measured in fxceless/victory-fork f299fba
/// (`VICTORY_WINDOWS_LATE`), from which the count of windows by where they
/// were made is ([`window_line`]).
fn reserve_card_budgets() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_CARD_RESERVE_BUDGETS").is_some_and(|v| v == "1"))
}

/// The bytes the texture queue keeps room for: of title buffers' copies
/// (`buffers`: [`card_limits`]' second number, `explicit_buffers`: set by
/// `VEXPORT_CARD_BUFFERS_MB`) and of windows' card sides (`windows`:
/// [`window_card_most`]). With `reserve` ([`reserve_card_budgets`]) a
/// buffer budget that is set is kept in full and the windows' too; without,
/// at most 1 GiB for the buffers and nothing for the windows, as before.
fn reservation_limits(buffers: u64, explicit_buffers: bool, windows: u64, reserve: bool) -> (u64, u64) {
    const SEEN: u64 = 1 << 30;
    if reserve {
        (if explicit_buffers { buffers } else { buffers.min(SEEN) }, windows)
    } else {
        (buffers.min(SEEN), 0)
    }
}

/// What is left to keep of [`reservation_limits`]: the buffers' part less
/// the copies made and those turned down, the windows' less the card sides
/// alive.
fn remaining_card_room(buffers: u64, used: u64, refused: u64, windows: u64, window_used: u64) -> u64 {
    buffers.saturating_sub(used.saturating_add(refused)).saturating_add(windows.saturating_sub(window_used))
}

/// The bytes of the card's budget in use up to which a window outside
/// buffers gets a side on the card: eight tenths, or 97 hundredths when its
/// room was kept (`reserved`: [`reserve_card_budgets`] with
/// [`card_room_kept_on`]).
fn window_usage_limit(budget: u64, reserved: bool) -> u64 {
    if reserved { budget / 100 * 97 } else { budget / 10 * 8 }
}

/// Since the start, how many and their bytes: windows outside buffers made
/// with a side in the card's memory, in card memory the CPU maps, and in the
/// PC's memory alone; then the asks for a card side turned down because the
/// card was filled to the windows' line ([`window_usage_limit`]), and for
/// want of room under [`window_card_most`].
static WINDOWS_MADE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn window_made(which: usize, size: u64) {
    WINDOWS_MADE[2 * which].fetch_add(1, Ordering::Relaxed);
    WINDOWS_MADE[2 * which + 1].fetch_add(size, Ordering::Relaxed);
}

/// Title buffers turned down for a card copy because the copies made had
/// taken `VEXPORT_CARD_BUFFERS_MB`, since the start, and their bytes: no
/// line said so (the one of [`CARD_REFUSED`] is for a full card), and a
/// buffer turned down is read over the bus for as long as the title keeps
/// it. In DoubleGhosty/cool_fox 42ac562 (`docs/buffer-admission-performance.md`
/// there, an RTX 4060 with 8 GB) one such buffer of 20 MiB cost a dispatch
/// 63 ms where it took 0.3 ms from the card's memory: with a least size of
/// 64 KiB every title buffer has a copy of 64 KiB or more ([`lookup`] rounds
/// up), and thousands of small ones had filled the budget before it came.
static CARD_FULL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frame line of [`WINDOWS_MADE`] and [`CARD_FULL`]: where what shaders
/// read of title memory lies. Nothing is said while there is nothing to say.
pub(crate) fn window_line() {
    let ro = ro_bar_text();
    if !ro.is_empty() {
        tracing::info!("{ro}");
    }
    let windows = ro_windows::text();
    if !windows.is_empty() {
        tracing::info!("{windows}");
    }
    let n = |i: usize| WINDOWS_MADE[i].load(Ordering::Relaxed);
    let full = [0, 1].map(|i| CARD_FULL[i].load(Ordering::Relaxed));
    if n(0) + n(2) + n(4) + full[0] == 0 {
        return;
    }
    tracing::info!(
        "windows of title memory outside buffers made since the start: {} with a side in the card's memory ({} MB), {} in card \
         memory the CPU maps ({} MB), {} in the PC's memory alone ({} MB: the card reads those over the bus); a card side was \
         not given {} times ({} MB) because the card was filled to the windows' line ({} hundredths of its budget; \
         VEXPORT_CARD_RESERVE_BUDGETS=1: 97, with room kept) and {} times ({} MB) for want of room under {} MB \
         (VEXPORT_CARD_WINDOWS_MB); title buffers turned down for a card copy with VEXPORT_CARD_BUFFERS_MB used up: {} ({} MB)",
        n(0),
        n(1) >> 20,
        n(2),
        n(3) >> 20,
        n(4),
        n(5) >> 20,
        n(6),
        n(7) >> 20,
        window_usage_limit(100, reserve_card_budgets() && card_room_kept_on()),
        n(8),
        n(9) >> 20,
        window_card_most() >> 20,
        full[0],
        full[1] >> 20
    );
}

/// The copies in the card's memory, by the copy's address (no other copy has
/// it while the entry is here: the entry keeps the allocation).
static CARDED: Mutex<BTreeMap<usize, std::sync::Weak<Shadow>>> = Mutex::new(BTreeMap::new());

/// Of [`CARDED`], the copies whose CPU side changed since [`card_dirty`] last
/// took their ranges, by address: a copy is put here when `Card::touched`
/// goes up ([`Shadow::card_changed_runs`]).
static CARD_QUEUE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Whether [`card_dirty`] takes the copies that changed from that queue
/// (`VEXPORT_CARD_QUEUE=0`: it goes through every copy in the card's memory,
/// as before).
///
/// Every submission asks which copies changed, some thirty a frame, and each
/// time every copy kept in the card's memory was looked at (a weak reference
/// made strong and let go, its mark read) to find the few that had. With the
/// title's buffers of a megabyte and more on the card that is a hundred
/// copies; with the small ones too (`VEXPORT_CARD_BUFFERS_MIN_KB=64`) it was
/// 3,540 copies times 29 submissions, 2.4 ms a frame of the submitting
/// thread in the fork's run int-m-kb. The same ranges go to the card, in the
/// same submissions; the copies come in the order they first changed, not
/// the order they were made in.
/// (After Fayberr/Victory-United 31b0f323, from proneonn/Vertex 11924ce6.)
fn card_queue() -> bool {
    crate::toggled!("VEXPORT_CARD_QUEUE")
}

/// Notes a new copy in the card's memory. The entries of copies that are
/// gone are dropped when they may be half of the entries ([`card_dirty`]
/// drops them too where it goes through all of them).
fn note_carded(shadow: &Arc<Shadow>) {
    static SWEPT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded.insert(Arc::as_ptr(shadow) as usize, Arc::downgrade(shadow));
    if carded.len() >= 2 * SWEPT.load(Ordering::Relaxed) + 64 {
        carded.retain(|_, weak| weak.strong_count() > 0);
        SWEPT.store(carded.len(), Ordering::Relaxed);
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).values().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// The grains the card's compare cuts copies in, as shifts: 64 KiB pieces, and 4 KiB pages
/// (`crate::policy::Strategy::CardCompare4K`).
pub(crate) const PIECE_SHIFT: u32 = 16;
pub(crate) const FINE_SHIFT: u32 = 12;

/// [`card_hash_bytes`] at the grain of `shift`: 16 bytes for each piece of that grain.
pub(crate) fn card_hash_bytes_at(size: u64, shift: u32) -> u64 {
    ((size >> shift) + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
///
/// `bar`: the copy may have its card side in card memory the CPU maps ([`card_bar_for`]); then the mapping comes
/// with it, if it is there.
fn card_for(size: u64, bar: bool) -> Option<(ID3D12Resource, Option<usize>)> {
    let there = card_room_for(size, bar);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some((buffer, None))
}

/// Whether a title buffer copy made now of `[start, start + len)` is to have its card side in card memory the CPU
/// maps (`crate::policy::Strategy::WriteCombinedInBar`, `VEXPORT_WC_IN_BAR`): the strategy is on now, all of the
/// memory is write-combined (`crate::memclass`), and the card has such memory (`Host::mapped_card_memory`, which
/// asks for `GPUUploadHeapSupported`: a resizable BAR) apart from the PC's (`crate::placement`: not an integrated
/// GPU, where it would be the PC's memory again).
///
/// Decided once, when the copy is made: a copy keeps its kind for as long as it lives, so switching the strategy
/// by turns (`VEXPORT_AB`) changes only the copies made after the switch. Those made before keep sending up on the
/// card, or keep writing straight, and both are right at any time.
fn wants_bar(start: u64, len: u64) -> bool {
    crate::policy::on(crate::policy::Strategy::WriteCombinedInBar)
        && crate::placement::separate_card_memory()
        && is_write_combined(start, len)
        && host().is_some_and(|h| h.mapped_card_memory())
}

/// The most bytes of card sides in card memory the CPU maps for write-combined copies (`VEXPORT_WC_IN_BAR_MB`;
/// unset or 0: no cap of their own). They are counted with every other card side of a title buffer
/// (`VEXPORT_CARD_BUFFERS_MB`, [`card_limits`]) and made only under the same line of the card's budget
/// ([`card_room_for`]): such a side takes the place of one in the card's own memory, of the same size, so the card
/// holds what it held and the textures keep their room. This number keeps some of them where they were, with their
/// copy on the card, to measure the two kinds side by side.
fn wc_bar_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| match std::env::var("VEXPORT_WC_IN_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        None | Some(0) => u64::MAX,
        Some(mb) => mb << 20,
    })
}

/// Bytes alive of card sides in card memory the CPU maps ([`wc_bar_most`]).
static WC_BAR_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether a card side of `size` bytes in card memory the CPU maps fits under `most` with `alive` bytes of them
/// already; if it does, `alive` counts it.
fn bar_room(alive: &AtomicU64, size: u64, most: u64) -> bool {
    if alive.fetch_add(size, Ordering::Relaxed).saturating_add(size) > most {
        alive.fetch_sub(size, Ordering::Relaxed);
        return false;
    }
    true
}

/// A card side of `size` bytes in card memory the CPU maps, with its mapping, for a copy [`card_room_for`] gave
/// room on the card ([`wants_bar`]); `None` (counted back) if the cap is reached or it cannot be made, and the
/// caller makes one in the card's own memory instead, as before.
fn card_bar_for(host: &crate::host::Host, size: u64) -> Option<(ID3D12Resource, usize)> {
    if !bar_room(&WC_BAR_BYTES, size, wc_bar_most()) {
        return None;
    }
    match host.mapped_card_buffer(size, true) {
        Some((buffer, at)) if !at.is_null() => Some((buffer, at as usize)),
        _ => {
            WC_BAR_BYTES.fetch_sub(size, Ordering::Relaxed);
            None
        }
    }
}

/// Whether every title buffer's copy has two sides, however small
/// (`VEXPORT_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory; with `bar`, in card memory the CPU maps where it can be
/// ([`card_bar_for`]), with its mapping.
fn card_room_for(size: u64, bar: bool) -> Option<(ID3D12Resource, Option<usize>)> {
    let host = card_room(size)?;
    // (The same room on the card either way: such a side takes the place of one in the card's own memory.)
    if bar && let Some((buffer, at)) = card_bar_for(host, size) {
        return Some((buffer, Some(at)));
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer.map(|b| (b, None))
}

/// Room on the card for a side of a title buffer's copy of `size` bytes ([`card_room_for`]): the size is within
/// [`card_limits`], the card's budget has room under its line and the copies made are under their most; if so, the
/// bytes are counted in `CARD_BYTES` (the caller gives them back if it makes nothing) and the host is returned.
fn card_room(size: u64) -> Option<&'static crate::host::Host> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        // Counted for the frame line ([`window_line`]).
        CARD_FULL[0].fetch_add(1, Ordering::Relaxed);
        CARD_FULL[1].fetch_add(size, Ordering::Relaxed);
        return None;
    }
    Some(host)
}

/// Whether a title buffer copy of `[start, start + len)`, `size` bytes as made, is to be one buffer in card memory
/// the CPU maps ([`ro_bar_for`], `crate::policy::Strategy::GpuReadOnlyInBar`, `VEXPORT_GPU_READ_ONLY_IN_BAR`): the
/// strategy is on now, the card has such memory apart from the PC's, the copy would get a side in the card's memory
/// ([`cards`], [`card_limits`]' least size or more, or [`card_all`]), shader writes over GPU read-only memory are
/// left out of the copy-back now (`VEXPORT_GPU_READ_ONLY_NO_BACK`), and all of it is GPU read-only title memory
/// (`crate::memclass`). Decided once, when the copy is made: it keeps its kind for as long as it lives.
fn gpu_ro_bar_wanted(start: u64, len: u64, size: u64) -> bool {
    crate::policy::on(crate::policy::Strategy::GpuReadOnlyInBar)
        && ro_bar_fits(
            crate::placement::separate_card_memory(),
            cards(),
            size,
            card_limits().0,
            card_all(),
            gpu_ro_no_back(),
            crate::memclass::class_of(start, len),
        )
        && host().is_some_and(|h| h.mapped_card_memory())
}

/// [`gpu_ro_bar_wanted`] of what it asks, but the strategy and the card's answer: a card apart from the PC's memory
/// (`separate`), copies with card sides (`cards`), a copy of `size` bytes that would get one (at least `least`, or
/// every copy with `all`; under 1 GiB as [`card_room`] says), GPU read-only memory left out of the copy-back
/// (`no_back`), and the memory's `class` wholly GPU read-only.
fn ro_bar_fits(separate: bool, cards: bool, size: u64, least: u64, all: bool, no_back: bool, class: Option<crate::memclass::Class>) -> bool {
    separate && cards && (size >= least || all) && size < 1 << 30 && no_back && class == Some(crate::memclass::Class::GpuReadOnly)
}

/// The most bytes of GPU read-only title buffer copies in card memory the CPU maps
/// (`VEXPORT_GPU_READ_ONLY_IN_BAR_MB`; unset or 0: no cap of their own). They are counted with every other card side
/// of a title buffer (`VEXPORT_CARD_BUFFERS_MB`, [`card_room`]) and made only under the same line of the card's
/// budget: such a buffer takes the place of a side in the card's own memory, of the same size.
fn ro_bar_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| match std::env::var("VEXPORT_GPU_READ_ONLY_IN_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        None | Some(0) => u64::MAX,
        Some(mb) => mb << 20,
    })
}

/// Of [`ro_bar_for`] ([`ro_bar`] names the places): copies made since the start and their bytes, copies turned
/// down (no room under the cap, or the buffer could not be made), copies and bytes alive; and, since the last
/// [`window_line`], bytes refreshes wrote into such copies and in how many writes.
static RO_BAR: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The places of [`RO_BAR`].
mod ro_bar {
    pub(super) const MADE: usize = 0;
    pub(super) const MADE_BYTES: usize = 1;
    pub(super) const REFUSED: usize = 2;
    pub(super) const ALIVE: usize = 3;
    pub(super) const ALIVE_COPIES: usize = 4;
    pub(super) const WRITTEN: usize = 5;
    pub(super) const WRITES: usize = 6;
}

/// One buffer of `size` bytes in card memory the CPU maps for a GPU read-only title buffer copy
/// ([`gpu_ro_bar_wanted`]), with its mapping, made under the card room a card side would take ([`card_room`]) and
/// [`ro_bar_most`]; `None` (everything counted given back) where there is no room or it cannot be made: the caller
/// makes the copy as before.
fn ro_bar_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let host = card_room(size)?;
    if !bar_room(&RO_BAR[ro_bar::ALIVE], size, ro_bar_most()) {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        RO_BAR[ro_bar::REFUSED].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    match host.mapped_card_buffer(size, true) {
        Some((buffer, at)) if !at.is_null() => {
            RO_BAR[ro_bar::MADE].fetch_add(1, Ordering::Relaxed);
            RO_BAR[ro_bar::MADE_BYTES].fetch_add(size, Ordering::Relaxed);
            RO_BAR[ro_bar::ALIVE_COPIES].fetch_add(1, Ordering::Relaxed);
            Some((buffer, at))
        }
        _ => {
            CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
            RO_BAR[ro_bar::ALIVE].fetch_sub(size, Ordering::Relaxed);
            RO_BAR[ro_bar::REFUSED].fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

/// A copy [`ro_bar_for`] made, of `size` bytes, is gone.
fn ro_bar_gone(size: u64) {
    CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    RO_BAR[ro_bar::ALIVE].fetch_sub(size, Ordering::Relaxed);
    RO_BAR[ro_bar::ALIVE_COPIES].fetch_sub(1, Ordering::Relaxed);
}

/// A refresh wrote `bytes` straight into a copy [`ro_bar_for`] made.
fn ro_bar_written(bytes: u64) {
    RO_BAR[ro_bar::WRITTEN].fetch_add(bytes, Ordering::Relaxed);
    RO_BAR[ro_bar::WRITES].fetch_add(1, Ordering::Relaxed);
}

/// The frame line's part of [`RO_BAR`] (what is counted since the last line is taken): empty while no copy was
/// ever made so or turned down.
fn ro_bar_text() -> String {
    let n = |i: usize| RO_BAR[i].load(Ordering::Relaxed);
    let written = RO_BAR[ro_bar::WRITTEN].swap(0, Ordering::Relaxed);
    let writes = RO_BAR[ro_bar::WRITES].swap(0, Ordering::Relaxed);
    if n(ro_bar::MADE) + n(ro_bar::REFUSED) == 0 {
        return String::new();
    }
    format!(
        "GPU read-only title buffer copies in card memory the CPU maps (VEXPORT_GPU_READ_ONLY_IN_BAR): {} alive ({} MB), {} made \
         ({} MB) and {} turned down since the start; since the last line {:.1} MB written straight into them by refreshes \
         in {} writes (no CPU side, nothing sent up on the card)",
        n(ro_bar::ALIVE_COPIES),
        n(ro_bar::ALIVE) >> 20,
        n(ro_bar::MADE),
        n(ro_bar::MADE_BYTES) >> 20,
        n(ro_bar::REFUSED),
        written as f64 / 1e6,
        writes,
    )
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VEXPORT_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are (`VEXPORT_CARD_RESERVE_BUDGETS=1`,
/// [`reserve_card_budgets`]: the texture queue keeps this number's room and
/// windows go up to 97 hundredths). The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VEXPORT_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(start: u64, size: u64) -> Option<ID3D12Resource> {
    let there = window_room_for(start, size);
    if there.is_some() {
        window_made(0, size);
    }
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    window_made(2, size);
    Some(buffer)
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VEXPORT_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VEXPORT_WINDOWS_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// The share of the card's budget (percent) up to which windows go into card memory the CPU maps: 80, and while
/// the PC's memory is under pressure (`crate::residency::pressured`) up to 4 below the line textures stop at
/// (`VEXPORT_TEXTURE_ROOM_PERCENT`, 90), never below 80. A window not on the card is the PC's memory: driving fast
/// (session play-1130-163435), the card stood at 81 % of its budget, so the windows' 4.2 GB were the PC's, the PC
/// had 336 MB free at the least, and frames took up to 2 s, nearly all of it copies of title memory waiting for
/// pages Windows had put on disk. No texture waited for room in that session.
fn mapped_line_percent(pressured: bool, texture_room: u64) -> u64 {
    line_with(pressured, texture_room, mapped_line_asked())
}

/// [`mapped_line_percent`] with `VEXPORT_WINDOWS_BAR_LINE` (`asked`): while the PC's memory is under pressure, the
/// line is the percent asked for instead of 4 below the textures' line, never past the textures' line itself
/// (textures go first), nor below 80. Not set: as before.
///
/// Asked for on 2026-12-01 (resizable BAR, 16 GB BAR1 on an RTX 5070 Ti, GPU upload heaps supported): in session
/// play-1130-230012 the card stood at 12,342 of a 14,483 MB budget (85 %) while the PC's memory it uses grew from
/// 3,765 to 7,628 MB and the PC had 200 to 900 MB free; windows stopped going into the card's memory at 86 %, so
/// the rest of them were the PC's. A higher line moves windows from the PC's memory into the card's, through BAR.
fn line_with(pressured: bool, texture_room: u64, asked: Option<u64>) -> u64 {
    if !pressured {
        return 80;
    }
    match asked {
        Some(asked) => asked.min(texture_room).max(80),
        None => texture_room.saturating_sub(4).max(80),
    }
}

fn mapped_line_asked() -> Option<u64> {
    static ASKED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var("VEXPORT_WINDOWS_BAR_LINE").ok().and_then(|v| v.trim().parse::<u64>().ok()))
}

fn once_mapped_line(line: u64) {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        tracing::info!(
            percent = line,
            "the PC's memory is under pressure: windows of title memory may take the card's memory up to this share of its budget (VEXPORT_WINDOWS_BAR_MB)"
        );
    }
}

#[cfg(test)]
mod nesting_tests {
    use super::nesting;

    #[test]
    fn windows_inside_larger_ones_are_counted_and_those_that_share_a_start_apart() {
        const M: u64 = 1 << 20;
        // A 4 MiB cell with a 1 MiB window at its start, another 1 MiB window in its middle, and a tail of
        // 2 MiB from its middle; a lone window elsewhere.
        let windows = [(0, M), (0, 4 * M), (2 * M, M), (2 * M, 2 * M), (100 * M, M)];
        let [inside, same_start] = nesting(windows.into_iter());
        // At 0: the 1 MiB window shares the cell's start. At 2 MiB: the 1 MiB window shares the tail's start,
        // and the tail lies inside the cell. The lone window is in nothing.
        assert_eq!(same_start, 2 * M);
        assert_eq!(inside, 2 * M + 2 * M);
        assert_eq!(nesting(std::iter::empty()), [0, 0]);
    }
}

#[cfg(test)]
mod mapped_line_tests {
    use super::{line_with, mapped_line_percent};

    #[test]
    fn windows_take_more_of_the_card_only_while_the_pc_is_short_of_memory() {
        assert_eq!(mapped_line_percent(false, 90), 80);
        assert_eq!(mapped_line_percent(true, 90), 86);
        // Where textures stop earlier (80, with FSR frame generation), never below the old line.
        assert_eq!(mapped_line_percent(true, 80), 80);
        assert_eq!(mapped_line_percent(true, 97), 93);
    }

    /// `VEXPORT_WINDOWS_BAR_LINE`: the line asked for while the PC is short of memory, up to the textures' line.
    #[test]
    fn a_line_asked_for_stands_under_pressure_up_to_the_textures_line() {
        assert_eq!(line_with(false, 90, Some(89)), 80);
        assert_eq!(line_with(true, 90, Some(89)), 89);
        assert_eq!(line_with(true, 90, Some(95)), 90);
        assert_eq!(line_with(true, 90, Some(50)), 80);
        assert_eq!(line_with(true, 90, None), 86);
    }
}

/// A buffer for the window `[start, start + size)` in card memory the CPU maps, if it is to be there
/// ([`window_mapped_most`]); with `crate::policy::Strategy::GpuReadOnlyWindowAlias` on, placed in a heap of its own,
/// which comes with it ([`ro_windows`]). A window wholly in GPU read-only memory may take the line of windows under
/// pressure at all times (`crate::policy::Strategy::GpuReadOnlyWindowsInBar`, [`ro_windows::bar_line_wanted`]).
#[allow(clippy::type_complexity)]
fn window_mapped_for(start: u64, size: u64) -> Option<(ID3D12Resource, *mut u8, Option<windows::Win32::Graphics::Direct3D12::ID3D12Heap>)> {
    let most = window_mapped_most();
    // On an integrated GPU "card memory the CPU maps" is the PC's memory again (`crate::placement`).
    if most == 0 || !crate::placement::separate_card_memory() {
        return None;
    }
    let host = host()?;
    let pressured = crate::residency::pressured();
    let read_only = !pressured && ro_windows::bar_line_wanted(start, size);
    let room = crate::resource::room_percent();
    let line = mapped_line_percent(pressured || read_only, room);
    let mut beyond = false;
    if let Some([budget, used, ..]) = host.video_memory() {
        if used + size > budget / 100 * line {
            if read_only {
                ro_windows::bar_refused(size);
            }
            return None;
        }
        // Past the line other windows have now: there because it is GPU read-only.
        beyond = read_only && used + size > budget / 100 * mapped_line_percent(false, room);
    }
    if line > 80 && pressured {
        once_mapped_line(line);
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = if ro_windows::roots() && host.mapped_card_memory() {
        crate::placement::mapped_heap_buffer(&host.device, size).map(|(buffer, data, heap)| (buffer, data, Some(heap)))
    } else {
        None
    }
    .or_else(|| host.mapped_card_buffer(size, true).map(|(buffer, data)| (buffer, data, None)));
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    } else if beyond {
        ro_windows::bar_placed(size);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VEXPORT_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(start: u64, size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used.saturating_add(size) > window_usage_limit(budget, reserve_card_budgets() && card_room_kept_on())
    {
        window_made(3, size);
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        window_made(4, size);
        return None;
    }
    // At the title's own address (`VEXPORT_GPU_VA_SAME`): `Shadow::gpu` then gives each title address back.
    let buffer = host.uav_buffer_at(size, crate::gpuva::same_on().then_some(start));
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
///
/// Of a copy whose card side the CPU maps ([`Bar`]) only the ranges to be copied on the card are in the first list
/// (if any); all its changed ranges, most of them written straight already, are in the second, to be hashed again.
pub(crate) fn card_dirty(sent_as: u64) -> (Vec<(Arc<Shadow>, Vec<(usize, usize)>)>, Vec<(Arc<Shadow>, Vec<(usize, usize)>)>) {
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    let mut straight = Vec::new();
    let mut put = |out: &mut Vec<(Arc<Shadow>, Vec<(usize, usize)>)>, shadow: Arc<Shadow>, ranges: Vec<(usize, usize)>, sends: Option<Vec<(usize, usize)>>| {
        if ranges.is_empty() {
            return;
        }
        shadow.elide_uploaded(&ranges);
        match sends {
            None => out.push((shadow, ranges)),
            Some(sends) => {
                crate::memclass::bar_unsent(ranges.len().saturating_sub(sends.len()) as u64);
                if !sends.is_empty() {
                    out.push((shadow.clone(), sends));
                }
                straight.push((shadow, ranges));
            }
        }
    };
    // (Taken either way: what goes through every copy finds these too.)
    let queued = std::mem::take(&mut *CARD_QUEUE.lock().unwrap_or_else(|e| e.into_inner()));
    if card_queue() {
        let mut out = Vec::with_capacity(queued.len());
        // (An address with no entry is a copy that went, and was swept.)
        let copies: Vec<Arc<Shadow>> = {
            let carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
            queued.iter().filter_map(|at| carded.get(at).and_then(std::sync::Weak::upgrade)).collect()
        };
        for shadow in copies {
            let (ranges, sends) = shadow.card_take_with(sent_as, fetched, true);
            put(&mut out, shadow, ranges, sends);
        }
        return (out, straight);
    }
    let mut out = Vec::new();
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded.retain(|_, weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let (ranges, sends) = shadow.card_take_with(sent_as, fetched, false);
        put(&mut out, shadow, ranges, sends);
        true
    });
    drop(carded);
    (out, straight)
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.read().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.read().unwrap_or_else(|e| e.into_inner()).pages.clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            // (CPU-only blocks are left stale on purpose: `crate::memclass::cpu_only_unguarded`.)
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) || crate::memclass::left_stale(page) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.data.add(lo - start).cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory given to the kept threads and not waited for yet
/// ([`copy_all_beside`]). Dropped, it waits.
pub(crate) struct Beside(Option<Left>);

impl Beside {
    /// Returns when the copies are done; this thread runs what is left of
    /// the queue meanwhile. Done already, it returns at once: what else is
    /// queued is left to the threads that queued it (the thread that
    /// prepares submissions joins here, and the frame waits for it).
    pub(crate) fn join(&self) {
        let Some(left) = &self.0 else {
            return;
        };
        if *left.0.lock().unwrap_or_else(|e| e.into_inner()) == 0 {
            return;
        }
        wide_help(workers(), left);
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        self.join();
    }
}

/// Bytes from which [`copy_all_beside`] gives its copies to the kept
/// threads: less is copied by the caller, sooner than a thread is woken.
const BESIDE_LEAST: usize = 512 << 10;

/// [`copy_all`], not waited for: the copies go to the kept threads, all of
/// them (the caller helps only when it joins), and are done when what is
/// returned has been joined (or dropped). Until then the caller keeps both
/// sides of every copy as they are. (After ReZOnGithub/VIctory-lap 003e55a,
/// for the bytes a submission sends up: `crate::host`'s `send::take`.)
pub(crate) fn copy_all_beside(copies: Vec<(usize, usize, usize)>) -> Beside {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes < BESIDE_LEAST {
        for (src, dst, len) in copies {
            // SAFETY: the caller's ranges.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        }
        return Beside(None);
    }
    let jobs = copy_jobs(copies);
    let workers = workers();
    let _wide = crate::timeline::span("work given to threads, not waited for");
    let others = jobs.len();
    Beside(Some(wide_queue(workers, jobs, others)))
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            // (Sent up on the card, also for a copy whose card side the CPU maps: our step's bytes, not the title
            // CPU's, which submissions in the air ahead of this one must not see.)
            shadow.copy_as(a, b, false);
        }
    }
}

/// Of [`Bar`]: the copies whose card side lies in card memory the CPU maps, by (start, number), for
/// [`ours_wrote`]; and the longest of them, in bytes (never lowered).
static BARRED: Mutex<BTreeMap<(u64, u64), std::sync::Weak<Shadow>>> = Mutex::new(BTreeMap::new());
static BAR_LONGEST: AtomicU64 = AtomicU64::new(0);
/// Whether a copy was ever put in [`BARRED`]: until then [`ours_wrote`] takes no lock.
static ANY_BARRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Notes a new copy whose card side the CPU maps. Entries of copies that are gone are dropped when they may be
/// half of the entries.
fn note_barred(shadow: &Arc<Shadow>) {
    static SWEPT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut barred = BARRED.lock().unwrap_or_else(|e| e.into_inner());
    barred.insert((shadow.start, shadow.id), Arc::downgrade(shadow));
    BAR_LONGEST.fetch_max(shadow.len, Ordering::Relaxed);
    ANY_BARRED.store(true, Ordering::Release);
    if barred.len() >= 2 * SWEPT.load(Ordering::Relaxed) + 64 {
        barred.retain(|_, weak| weak.strong_count() > 0);
        SWEPT.store(barred.len(), Ordering::Relaxed);
    }
}

/// A step of ours wrote title memory `[at, at + len)` while a submission was prepared (a title buffer copy done on
/// the CPU, a copy at its place, a copy of memory to memory): the 64 KiB pages it holds of copies whose card side
/// the CPU maps go up on the card from now on, never straight ([`Bar`]). What our steps write stands for what the
/// title's GPU writes, in the order of its queue: written straight, a submission still in the air ahead of this one
/// would read it.
pub(crate) fn ours_wrote(at: usize, len: usize) {
    if len == 0 || !ANY_BARRED.load(Ordering::Acquire) {
        return;
    }
    let (from, to) = (at as u64, at as u64 + len as u64);
    let lowest = from.saturating_sub(BAR_LONGEST.load(Ordering::Relaxed));
    let copies: Vec<Arc<Shadow>> = BARRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range((lowest, 0)..(to, 0))
        .filter_map(|(_, weak)| weak.upgrade())
        .filter(|s| s.start + s.len > from)
        .collect();
    for shadow in copies {
        shadow.bar_ours(at, len);
    }
}

/// The runs `[from, to)` (offsets of a copy of title memory from `start` on) cut where 64 KiB pages marked in `ours`
/// (a bit per page, from the page `start` lies in) begin and end: each part, and whether its pages are marked.
fn cut_by_ours(start: usize, runs: &[(usize, usize)], ours: &[u64]) -> Vec<(usize, usize, bool)> {
    let first = start / PAGE;
    let marked = |page: usize| ours.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len());
    for &(from, to) in runs.iter().filter(|r| r.0 < r.1) {
        let mut at = from;
        while at < to {
            let page = (start + at) / PAGE - first;
            let next = ((start + at) / PAGE + 1) * PAGE - start;
            let next = next.min(to);
            let ours = marked(page);
            match out.last_mut() {
                Some(last) if last.1 == at && last.2 == ours => last.1 = next,
                _ => out.push((at, next, ours)),
            }
            at = next;
        }
    }
    out
}

/// Makes the CPU's writes through mappings of card memory visible before what follows (the card's lists): they are
/// write-combined, and wait in the processor's buffers until something drains them.
fn store_fence() {
    std::sync::atomic::fence(Ordering::SeqCst);
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).values().filter_map(std::sync::Weak::upgrade).collect()
}

/// Ranges in order, those that overlap or touch as one, joined in the
/// allocation they came in (ported from TaynanGT/Vice-Tay 876a02f, GPL-3.0).
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if ranges.len() < 2 {
        return ranges;
    }
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut last = 0;
    for index in 1..ranges.len() {
        let (from, to) = ranges[index];
        if from <= ranges[last].1 {
            ranges[last].1 = ranges[last].1.max(to);
        } else {
            last += 1;
            ranges[last] = (from, to);
        }
    }
    ranges.truncate(last + 1);
    ranges
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first piece (pieces are cut
/// at multiples of the grain of title memory, 64 KiB or with
/// `crate::policy::Strategy::CardCompare4K` 4 KiB; piece 0 holds offset 0),
/// how many pieces hold it, where the copy starts in piece 0, and the
/// grain's shift ([`PIECE_SHIFT`] or [`FINE_SHIFT`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
    pub(crate) shift: u32,
}

/// [`pieces_of`] at the grain of `shift`.
fn pieces_at_grain(start: usize, from: usize, to: usize, shift: u32) -> std::ops::Range<usize> {
    let first = start >> shift;
    ((start + from) >> shift) - first..((start + to - 1) >> shift) - first + 1
}

/// [`piece_at`] at the grain of `shift`.
fn piece_at_grain(start: usize, len: usize, piece: usize, shift: u32) -> (usize, usize) {
    let first = start >> shift;
    let lo = ((first + piece) << shift).saturating_sub(start);
    let hi = (((first + piece + 1) << shift) - start).min(len);
    (lo, hi)
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on, in pieces of the grain of `shift`.
fn card_span_of(start: usize, from: usize, to: usize, shift: u32) -> CardSpan {
    let pieces = pieces_at_grain(start, from, to, shift);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start & ((1 << shift) - 1)) as u32,
        shift,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at_grain(start, len, (span.first + i) as usize, span.shift);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize, shift: u32) -> (usize, usize) {
    let (lo, hi) = piece_at_grain(start, size, piece, shift);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{
        CardSpan, FINE_SHIFT, PIECE, PIECE_SHIFT, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs, piece_at,
        piece_at_grain, pieces_at_grain, pieces_of,
    };

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
            shift: 16,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs, its grain `1 << SHIFT`), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let grain = 1u32 << span.shift;
        let lo = piece * grain;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * grain - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours, at both grains.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for shift in [PIECE_SHIFT, FINE_SHIFT] {
            let grain = 1usize << shift;
            for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00, 0x1234_5f70] {
                let len = 5 * PIECE + 4096;
                for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                    let span = card_span_of(start, from, to, shift);
                    assert_eq!(span.shift, shift);
                    let mut at = from;
                    for i in 0..span.pieces {
                        let (lo, hi) = card_piece_of(start, len, &span, i);
                        assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                        assert!(hi > lo && hi - lo <= grain);
                        // Cut at multiples of the grain of title memory.
                        assert!(i == 0 || (start + lo) % grain == 0, "{start:#x} {from} {to} piece {i}");
                        assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                        at = hi;
                    }
                    assert_eq!(at, to, "{start:#x} {from} {to}");
                }
            }
        }
    }

    /// At 64 KiB the grain-generic cuts are those of [`pieces_of`] and
    /// [`piece_at`], which the rest of the copy's pieces use: the compare
    /// with the strategy off is the compare as it was.
    #[test]
    fn the_64_kib_grain_cuts_as_before() {
        for start in [0usize, 4096, PIECE - 16, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 7 * PIECE + 100;
            for (from, to) in [(0, len), (5, 6), (PIECE - 1, 3 * PIECE + 1)] {
                assert_eq!(pieces_at_grain(start, from, to, PIECE_SHIFT), pieces_of(start, from, to));
            }
            for piece in 0..8 {
                assert_eq!(piece_at_grain(start, len, piece, PIECE_SHIFT), piece_at(start, len, piece));
            }
        }
        assert_eq!(super::card_hash_bytes_at(5 << 16, PIECE_SHIFT), super::card_hash_bytes(5 << 16));
        assert_eq!(super::card_hash_bytes_at(5 << 16, FINE_SHIFT), (80 + 2) * 16);
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for shift in [PIECE_SHIFT, FINE_SHIFT] {
            let grain = 1u32 << shift;
            for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
                for size in [1usize << 16, 5 << 16, 0x20_0000] {
                    let span = card_span_of(start, 0, size, shift);
                    for i in 0..span.pieces {
                        // As `CARD_COMPARE` has it.
                        let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                        let lo = (piece * grain).saturating_sub(skew);
                        let hi = ((piece + 1) * grain - skew).min(size);
                        let shader = (lo & !15, (hi + 15) & !15);
                        let here = card_hashed_of(start, size as usize, piece as usize, shift);
                        assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                    }
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VEXPORT_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VEXPORT_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VEXPORT_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VEXPORT_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VEXPORT_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > KEPT {
            break;
        }
        kept += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VEXPORT_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VEXPORT_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VEXPORT_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
    thread_count: usize,
    /// How many jobs there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
}

/// Waits awake until `there` says so, `VEXPORT_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("VEXPORT_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// How many helper threads work for [`wide`] and [`wide_each`] on a PC of
/// `cores` logical processors: `fixed` if given (1 to 32), else half of them
/// with `half` (2 to 12), else a quarter (2 to 6, as before).
fn helpers_for(cores: usize, fixed: Option<usize>, half: bool) -> usize {
    match fixed {
        Some(n) => n.clamp(1, 32),
        None if half => (cores / 2).clamp(2, 12),
        None => (cores / 4).clamp(2, 6),
    }
}

/// The PC's logical processors, asked once.
fn logical_cores() -> usize {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| std::thread::available_parallelism().map_or(16, std::num::NonZero::get))
}

/// `VEXPORT_WIDE_THREADS=<n>`: that many helper threads, whatever the PC has.
fn wide_fixed() -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VEXPORT_WIDE_THREADS").ok().and_then(|v| v.trim().parse().ok()))
}

/// Whether half of the logical processors help with work spread over
/// threads, not a quarter of them (`VEXPORT_WIDE_HALF=1`; off by default;
/// `VEXPORT_AB` can name it: the threads are all kept then, and half of them
/// are left asleep while it is off).
///
/// The refreshes of a submission's host copies are most of what the
/// submitting thread does (14 to 28 ms of a frame here), and a quarter of 12
/// logical processors is 3 helpers.
///
/// After felicienradio/cold-project-vi 9069257 and dd9dffd (edupode,
/// GPL-3.0-or-later): `VICTORY_WIDE_THREADS`, and a launcher option that sets
/// it to half the logical processors (2 to 12). There: 9.4 of ~27 ms a frame
/// of the submitting thread in 7,435 refreshes on 6 helpers of a 24-thread
/// Core Ultra 9 275HX, and "+1 FPS on the author's PC" (22-26 fps, Series S
/// profile at 720p, RTX 5070 Ti laptop) with 12. Off here: that PC had the
/// processor as its limit and twice the threads; on 12, beside the title's
/// own, more helpers may only take turns. The bytes copied are the same.
fn wide_half() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VEXPORT_WIDE_HALF") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VEXPORT_WIDE_HALF"))
}

/// How many threads are kept for [`wide`]: as many as [`wide_threads`] may
/// come to say in this run.
fn wide_kept() -> usize {
    #[cfg(feature = "diagnostics")]
    let changes = crate::ab::bit("VEXPORT_WIDE_HALF").is_some();
    #[cfg(not(feature = "diagnostics"))]
    let changes = false;
    helpers_for(logical_cores(), wide_fixed(), changes || crate::switch::on("VEXPORT_WIDE_HALF"))
}

/// How many of the threads kept for [`wide`] work now.
fn wide_threads() -> usize {
    helpers_for(logical_cores(), wide_fixed(), wide_half())
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
        thread_count: wide_kept(),
        there: std::sync::atomic::AtomicUsize::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..workers.thread_count {
            let _ = std::thread::Builder::new().name(format!("vexport-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("vexport-wide");
                // (`VEXPORT_HELPER_PRIORITY`: the submitting thread waits for its jobs.)
                let mut priority = crate::cores::Priority::new();
                let workers = WORKERS.get().expect("made above");
                loop {
                    priority.keep();
                    let job = {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0);
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = jobs.pop_front() {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _working = crate::timeline::span("a job for another thread");
                    job();
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    // The calling thread runs only jobs of its own here, never another caller's from the shared queue: it may hold
    // locks its jobs were planned under (`copy_stale` holds its copy's page state for writing while `take_all`
    // spreads the copy), and another caller's job can want the same lock. A thread of the helpers that took a
    // refresh of a copy, copying under its page state, ran a refresh of the same copy here that asked for that state
    // and waited for itself: no frame for 30 s and the title's watchdog ended the game (play-1203-213016, four
    // stack dumps 8 s apart, `nothing_new_by` under `update_free` on one thread). The helpers take tickets that run
    // the next job of this call not taken yet; a ticket that finds none left does nothing.
    let n = jobs.len();
    let own: Arc<(Mutex<std::collections::VecDeque<Job>>, Mutex<usize>, std::sync::Condvar)> =
        Arc::new((Mutex::new(jobs.into_iter().collect()), Mutex::new(n), std::sync::Condvar::new()));
    let run_one = |own: &(Mutex<std::collections::VecDeque<Job>>, Mutex<usize>, std::sync::Condvar)| -> bool {
        let job = own.0.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        let Some(job) = job else { return false };
        job();
        let mut left = own.1.lock().unwrap_or_else(|e| e.into_inner());
        *left -= 1;
        if *left == 0 {
            own.2.notify_all();
        }
        true
    };
    let tickets: Vec<Job> = (0..n - 1)
        .map(|_| {
            let own = own.clone();
            Box::new(move || {
                run_one(&own);
            }) as Job
        })
        .collect();
    // (Its own count of the tickets is not waited for: a ticket that runs late finds no job and ends.)
    drop(wide_queue(workers, tickets, n - 1));
    while run_one(&own) {}
    spin(|| own.1.try_lock().is_ok_and(|left| *left == 0));
    let mut left = own.1.lock().unwrap_or_else(|e| e.into_inner());
    while *left > 0 {
        left = own.2.wait(left).unwrap_or_else(|e| e.into_inner());
    }
}

/// What is left of jobs given to the kept threads ([`wide_queue`]): how
/// many, and the word that none is.
type Left = Arc<(Mutex<usize>, std::sync::Condvar)>;

/// The first half of [`wide`]: `jobs` queued, each counting itself done in
/// what is returned, and kept threads woken for `others` of them (no more
/// of them than work now: `wide_half`).
fn wide_queue(workers: &'static Workers, jobs: Vec<Job>, others: usize) -> Left {
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back(Box::new(move || {
                job();
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    let helpers = others.min(wide_threads());
    if helpers >= workers.thread_count {
        workers.more.notify_all();
    } else {
        for _ in 0..helpers {
            workers.more.notify_one();
        }
    }
    left
}

/// The second half of [`wide`]: this thread runs queued jobs while there are
/// any, then waits until all of `left`'s are done.
fn wide_help(workers: &'static Workers, left: &Left) {
    loop {
        let job = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match job {
            Some(job) => {
                workers.there.fetch_sub(1, Ordering::AcqRel);
                job()
            }
            None => break,
        }
    }
    spin(|| left.0.try_lock().is_ok_and(|n| *n == 0));
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = wide_each_threads(n);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// How many threads [`wide_each`] of `n` pieces runs on, this one among them.
pub(crate) fn wide_each_threads(n: usize) -> usize {
    (wide_threads() + 1).min(n)
}

/// [`wide_each`] begun on the kept threads only: they are woken and take the numbers while this thread goes on
/// with other work; [`WideJoin::join`] (or dropping it) runs here what no kept thread took yet and waits for the
/// rest. Under two pieces, or with no kept thread, it is all done here, now. (host.rs `VEXPORT_FRONT_BESIDE`.)
pub(crate) fn wide_each_begin(n: usize, work: impl Fn(usize) + Send + Sync + 'static) -> WideJoin {
    let threads = wide_threads().min(n);
    if n < 2 || threads == 0 {
        (0..n).for_each(work);
        return WideJoin(None);
    }
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let jobs: Vec<Job> = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                }
            }) as Job
        })
        .collect();
    let workers = workers();
    WideJoin(Some(wide_queue(workers, jobs, threads)))
}

/// What [`wide_each_begin`] began, joined once.
pub(crate) struct WideJoin(Option<Left>);

impl WideJoin {
    /// Runs here what no kept thread took, and returns when all of it is done.
    pub(crate) fn join(mut self) {
        self.finish();
    }

    /// One with nothing to join.
    pub(crate) fn none() -> WideJoin {
        WideJoin(None)
    }

    fn finish(&mut self) {
        if let Some(left) = self.0.take() {
            let _wide = crate::timeline::span("work spread over threads: joined");
            wide_help(workers(), &left);
        }
    }
}

impl Drop for WideJoin {
    fn drop(&mut self) {
        self.finish();
    }
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VEXPORT_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VEXPORT_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{BESIDE_LEAST, Job, PIECE, WIDE_JOB, copy_all_beside, copy_jobs, find_pieces, helpers_for, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A quarter of the logical processors help, or half of them, or as
    /// many as were asked for.
    #[test]
    fn helpers_are_a_quarter_or_half_of_the_processors_or_as_asked() {
        assert_eq!(helpers_for(12, None, false), 3);
        assert_eq!(helpers_for(12, None, true), 6);
        assert_eq!(helpers_for(24, None, false), 6);
        assert_eq!(helpers_for(24, None, true), 12);
        assert_eq!(helpers_for(64, None, false), 6);
        assert_eq!(helpers_for(64, None, true), 12);
        assert_eq!(helpers_for(4, None, false), 2);
        assert_eq!(helpers_for(2, None, true), 2);
        for half in [false, true] {
            assert_eq!(helpers_for(12, Some(10), half), 10);
            assert_eq!(helpers_for(12, Some(0), half), 1);
            assert_eq!(helpers_for(12, Some(99), half), 32);
        }
    }

    /// A caller of `wide` that holds a lock never runs another caller's queued job that wants it (it waited for
    /// itself: play-1203-213016). Many rounds, so a helper is often asleep when the foreign job is queued.
    #[test]
    fn wide_never_runs_another_callers_job_on_the_calling_thread() {
        static LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());
        for _ in 0..200 {
            let held = LOCK.write().unwrap();
            // Queued as `wide_each_begin` queues its jobs, waking no helper for it.
            let foreign = super::wide_queue(super::workers(), vec![Box::new(|| drop(LOCK.read().unwrap())) as Job], 0);
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..4)
                .map(|_| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), 4);
            drop(held);
            super::wide_help(super::workers(), &foreign);
        }
    }

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// Copies given to the kept threads are all made once joined, joined
    /// again at once, and made as well when dropped unjoined; under
    /// [`BESIDE_LEAST`] before the call returns.
    #[test]
    fn copies_beside_are_made_when_joined_or_dropped() {
        let len = 2 * WIDE_JOB + 4321;
        let src: Vec<u8> = (0..len).map(|i| (i * 13 + i / 511) as u8).collect();
        let cuts = [0, 7, 4096, WIDE_JOB + 1, len];
        for join in [true, false] {
            let mut dst = vec![0u8; len];
            let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
            let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
            let beside = copy_all_beside(copies);
            if join {
                beside.join();
                beside.join();
            }
            drop(beside);
            assert!(src == dst, "joined: {join}");
        }
        let short = BESIDE_LEAST - 1;
        let mut dst = vec![0u8; short];
        let beside = copy_all_beside(vec![(src.as_ptr() as usize, dst.as_mut_ptr() as usize, short)]);
        assert!(src[..short] == dst[..]);
        drop(beside);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, Vexport f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VEXPORT_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VEXPORT_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

// Write-combined title memory without write-back (`VEXPORT_WC_NO_BACK`). Ported from
// trustno1-coder/VIctory-NVIDIA 50c15a1 and 2f81d0c (readmet3xt-lab, the foxhound base; GPL-3.0, as
// this); its mapped-copy half (VICTORY_WC_BAR) is not ported.

// Leonida: title memory the console has the GPU read only, and write-combined
// memory, are two of the console's memory classes, kept with the others in
// `crate::memclass` (the title's 32-bit graphics heap has three read-only parts:
// 10 MB, 1 MB and its 27 MB of command and argument memory).

/// The parts of `[start, end)` whose shader writes are left out of the
/// copy-back by their memory class, in order and cut to it: GPU read-only
/// memory with [`gpu_ro_no_back`], CPU-only memory with
/// `crate::memclass::cpu_only_no_back`. The first, and whether it is the
/// read-only kind (counted apart).
fn no_back_parts(start: u64, end: u64) -> Vec<(u64, u64, bool)> {
    use crate::memclass::Class;
    let (ro, cpu) = (gpu_ro_no_back(), crate::memclass::cpu_only_no_back());
    let mut parts = Vec::new();
    for (from, to) in crate::memclass::parts_where(start, end, |c| c == Class::GpuReadOnly) {
        parts.push((from, to, true, ro));
    }
    for (from, to) in crate::memclass::parts_where(start, end, |c| c == Class::CpuOnly) {
        parts.push((from, to, false, cpu));
    }
    parts.sort_unstable_by_key(|p| p.0);
    // Counted whether or not they are left out; returned only if they are.
    for &(from, to, read_only, _) in &parts {
        if read_only {
            GPU_RO_DECLARED[0].fetch_add(to - from, Ordering::Relaxed);
        }
    }
    parts.into_iter().filter(|p| p.3).map(|(from, to, read_only, _)| (from, to, read_only)).collect()
}

/// Whether shader writes declared over GPU read-only title memory are left out of the copy-back
/// (`VEXPORT_GPU_READ_ONLY_NO_BACK`, on unless `0`; `VEXPORT_AB` switches it by turns): the console
/// cannot have a shader write there, so those bytes are not kept, compared, fetched or landed. Standing
/// at the waterside (2026-11-29, RTX 4060 Ti): 1,340 MB a frame were declared written there (the views
/// bound for unordered access reach over the 32-bit heap's read-only parts), and in turns of 3 s (23
/// phases) the frame was 0.76 +-0.72 ms shorter with them left out (means 1.29 +-0.79). What it risks: the
/// title changing a part's protection later (`VirtualProtect` may change the GPU bits; the runtime does
/// not see it), after which writes there would not come back.
fn gpu_ro_no_back() -> bool {
    // The policy table decides it (crate::policy, one row per strategy).
    crate::policy::on(crate::policy::Strategy::GpuReadOnlyNoBack)
}

/// Since the last frame-rate line: bytes shaders were declared to write in GPU read-only title memory,
/// and of them those left out of the copy-back ([`gpu_ro_no_back`]).
pub(crate) static GPU_RO_DECLARED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether all of `[start, start + len)` lies in write-combined title memory
/// (`crate::memclass`; regions are hundreds of MB to GB).
fn is_write_combined(start: u64, len: u64) -> bool {
    crate::memclass::class_of(start, len) == Some(crate::memclass::Class::WriteCombined)
}

/// Whether what shaders write into copies in the card's memory of
/// write-combined title memory, of [`wc_no_back_min`] bytes or more, stays on
/// the card and is not compared, fetched and landed in title memory
/// (`VEXPORT_WC_NO_BACK=1`; off by default: it can change the picture.
/// `VEXPORT_AB=<s>,VEXPORT_WC_NO_BACK` turns it on and off while the title
/// runs).
///
/// The write-back of shader writes (`Shadow::gpu_writes`: hashes after sends,
/// compare passes after the lists, fetches of the pieces that differ and
/// their landing) keeps title memory the newest for the title's CPU. In the
/// source fork's gameplay frame seven of the eight largest compared ranges,
/// about 360 of 730 MB a frame, lay in the title's write-combined memory
/// (protection 0x2404: 2.2 and 3.2 GB), and 36 MB a frame of it came back.
/// Measured there (RTX 4070 SUPER, with `_MIN_KB=1024`, runs xd-base-b and
/// xd-wc1m): gameplay 38.3 -> 33.3 ms a frame, cutscene median 47.3 -> 36.3 ms,
/// p95 205 -> 142 ms, the title's busiest thread 57 -> 47 % of a core.
///
/// What it risks, and why it may hold:
/// - The title's CPU reading what shaders wrote there reads older bytes.
///   Write-combined memory is what the CPU writes and the GPU reads. With
///   every copy left on the card (no floor), cutscenes went near black: small
///   results the title reads back (exposure) came back stale; with the 1 MB
///   floor the fixed frames equalled those of the plain run.
/// - A page the CPU writes goes up whole from title memory and so takes back
///   what shaders wrote in the same page since.
/// - Another host copy of the same bytes (a texture placed there) does not
///   see what shaders wrote through title memory.
fn wc_no_back() -> bool {
    // The policy table decides it (crate::policy, one row per strategy).
    crate::policy::on(crate::policy::Strategy::WriteCombinedNoBack)
}

/// The smallest copy whose shader writes [`wc_no_back`] leaves on the card,
/// in bytes (`VEXPORT_WC_NO_BACK_MIN_KB`, 1024 unless set; 0: all). The
/// source's own default was 0, and its launcher set 1024 after the near-black
/// cutscenes of run xd-wcnoback (3,245 write-combined copies, median 4 KB, 82
/// of 1 MB or more, 7 of 16 MB or more, largest 90 MB; 16 MB measured 35.3 ms
/// where 1 MB measured 33.3).
fn wc_no_back_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VEXPORT_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1024) * 1024
    })
}

/// Bytes shaders were declared to write in write-combined copies and that
/// were left on the card ([`wc_no_back`]), since the last frame-rate line.
pub(crate) static WC_LEFT: AtomicU64 = AtomicU64::new(0);

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VEXPORT_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VEXPORT_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether a refresh of GPU read-only title memory (`crate::memclass`) into a
/// copy with a card side sends up the dwords that changed, and not the whole
/// 64 KiB blocks found written (`VEXPORT_GPU_READ_ONLY_SEND_CHANGED`, on unless
/// `0`; `VEXPORT_AB` switches it by turns). Pages the copy never took go up
/// whole, as before.
///
/// Measured per frame in gameplay (Series X profile, RTX 5070 Ti, 30-45 ms
/// frames; the memclass cost line): GPU read-only copies took 38-44 MB "up" in
/// 5.2-5.8 ms of all threads, with only ~100 guard faults (~6.5 MB of 64 KiB
/// blocks) and 8-9 MB made read-only. Such memory is view memory, watched by
/// the guards ([`crate::watch`]), which name a written block whole: a store of
/// four bytes, a block resting open after a fault (`VEXPORT_GUARD_REST`,
/// `VEXPORT_GUARD_HOT`: told written at every asking while it rests) or one
/// written beside its guard (`crate::titlewrite`) had all its 64 KiB copied
/// and sent up at every refresh of every copy over it.
///
/// What it rests on is what [`send_changed`] rests on, which is off for all
/// memory since run tile1-0 (the room lost its indirect light, geometry
/// exploded): the CPU's side holds what the card's side holds. That fails
/// where a shader writes the card's side and title memory never gets it (a
/// write through a view nobody declared, or one left on the card), and the
/// title then writes the value its CPU side still holds: nothing goes up and
/// the shader's value stays. The console's GPU cannot write GPU read-only
/// memory (it faults), so there no shader's write can be on the card's side
/// alone, which is why its declared writes are already left out of the
/// copy-back (`VEXPORT_GPU_READ_ONLY_NO_BACK`). Pages never taken go up whole
/// (nothing needs both sides to hold the same before a page is first taken).
///
/// What it risks: that of `VEXPORT_GPU_READ_ONLY_NO_BACK`, a title changing a
/// block's protection later (`VirtualProtect` of its own may give the GPU
/// write access; the class stays the one it asked for), after which a shader's
/// write there could stay over the title's write of the old value.
///
/// Off unless `VEXPORT_GPU_READ_ONLY_SEND_CHANGED=1` (2026-12-01): in its first run (on and off by turns of 10 s,
/// Series X profile, RTX 5070 Ti; 7 phases each before the window was closed) it compared 14.7 to 15.3 MB a frame
/// in 3.7 to 3.9 ms and sent 4.3 MB of it, 10.4 to 11.0 MB a frame less over the bus, with the frame the same
/// (median 38.6 ms on, 38.5 off; the submitting thread 29.0 against 29.7 ms). Most of the GPU read-only memory
/// refreshed (9.6 to 12.3 MB a frame) went into copies without a card side, which it does not touch. The compare
/// costs about what the whole copy did, and changes-only sending is what broke indirect light and geometry in
/// general (`send_changed`), so it waits for a measured gain.
pub(crate) fn gpu_ro_send_changed() -> bool {
    // The policy table decides it (crate::policy, one row per strategy).
    crate::policy::on(crate::policy::Strategy::GpuReadOnlySendChanged)
}

/// The most bytes that stay unchanged between two runs of changed dwords
/// [`Shadow::take_read_only`] sends as one: a copy on the card's queue costs
/// about as much as some KiB more of the bus.
const RO_JOIN: usize = 4096;

/// `runs` (offset, bytes; in order, apart) as `[from, to)`, joined where at
/// most `gap` bytes lie between one and the next.
fn joined_within(runs: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(runs.len().min(16));
    for &(at, n) in runs.iter().filter(|r| r.1 != 0) {
        match joined.last_mut() {
            Some(last) if at <= last.1 + gap => last.1 = last.1.max(at + n),
            _ => joined.push((at, at + n)),
        }
    }
    joined
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VEXPORT_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
/// Whether what shaders write into host copies is copied back into title memory at all (`VEXPORT_COPYBACK`, on
/// unless `0`; `VEXPORT_AB` can switch it by turns). Off, no shader write is declared: nothing is compared,
/// fetched or landed, and the title's CPU reads what was there before the card wrote it.
///
/// One switch for the whole copy-back, asked for on 2026-12-01: in a test run in the city (3840x1080, Series X
/// profile) the gap to the title's 30 fps cap was the copy-back, the title never read what it brought back
/// (a working-set detector: of 105 buffers it writes, 64 were never touched after the start, among them all that
/// carry the bulk of it), and with it off the city held 30 fps. The switches before this each leave out one
/// kind of memory (`VEXPORT_WC_NO_BACK`, `VEXPORT_GPU_READ_ONLY_NO_BACK`, `VEXPORT_CPU_ONLY_NO_BACK`,
/// `VEXPORT_COPYBACK_ELIDE`). What it risks: a result the title does read back (exposure, queries read through
/// memory, what streaming decides by) stays as it was.
pub(crate) fn copyback() -> bool {
    // The policy table decides it (crate::policy, one row per strategy).
    crate::policy::on(crate::policy::Strategy::CopyBack)
}

pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(at, title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// Compares `title` and `held` (title memory from `at` on) as [`dword_runs`]
/// does, 32 bytes at a time: an unaligned start and end are one run each,
/// cut at the dword the address lies in, as there. With `put`, `held` takes
/// `title`'s bytes where they differ.
///
/// # Safety
/// AVX2, and two slices of one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    // SAFETY: as the caller's; `held` is not written without `put`.
    unsafe { word_runs_avx2_in::<false>(at, title, held.as_ptr().cast_mut(), held.len()) }
}

/// # Safety
/// AVX2, and `held` valid for `held_len` bytes, not aliased by `title`;
/// `title.len() == held_len`. With `PUT` the bytes are written.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2_in<const PUT: bool>(at: usize, title: &[u8], held: *mut u8, held_len: usize) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    debug_assert_eq!(title.len(), held_len);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    // SAFETY (all of the reads and writes below): inside `title` and `held`,
    // whose lengths are `n`.
    let same_bytes = |from: usize, to: usize| unsafe { std::slice::from_raw_parts(held.add(from), to - from) == &title[from..to] };
    let put_bytes = |from: usize, to: usize| unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(from), held.add(from), to - from) };
    let prefix = ((4 - (at & 3)) & 3).min(n);
    if prefix > 0 && !same_bytes(0, prefix) {
        if PUT {
            put_bytes(0, prefix);
        }
        push(0, prefix);
    }
    let aligned_end = prefix + ((n - prefix) & !3);
    let mut i = prefix;
    while i + 256 <= aligned_end {
        let mut differ = 0u64;
        for k in 0..8 {
            let off = i + 32 * k;
            // SAFETY: inside both (`i + 256 <= aligned_end <= n`).
            unsafe {
                let now = _mm256_loadu_si256(title.as_ptr().add(off).cast());
                let old = _mm256_loadu_si256(held.add(off).cast_const().cast());
                let block = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(now, old))) as u8;
                if PUT && block != 0 {
                    _mm256_storeu_si256(held.add(off).cast(), now);
                }
                differ |= u64::from(block) << (8 * k);
            }
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 32 <= aligned_end {
        // SAFETY: inside both (`i + 32 <= aligned_end <= n`).
        let mut differ = unsafe {
            let now = _mm256_loadu_si256(title.as_ptr().add(i).cast());
            let old = _mm256_loadu_si256(held.add(i).cast_const().cast());
            let block = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(now, old))) as u8;
            if PUT && block != 0 {
                _mm256_storeu_si256(held.add(i).cast(), now);
            }
            block
        };
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 8 {
                break;
            }
            differ &= u8::MAX << (first + count);
        }
        i += 32;
    }
    while i + 4 <= aligned_end {
        if !same_bytes(i, i + 4) {
            if PUT {
                put_bytes(i, i + 4);
            }
            push(i, 4);
        }
        i += 4;
    }
    if aligned_end < n && !same_bytes(aligned_end, n) {
        if PUT {
            put_bytes(aligned_end, n);
        }
        push(aligned_end, n - aligned_end);
    }
    runs
}

/// [`word_runs`] of `title` and `held`, and `held` is `title` afterwards.
fn word_runs_put(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same; `held`
        // is a distinct slice.
        return unsafe { word_runs_avx2_in::<true>(at, title, held.as_mut_ptr(), held.len()) };
    }
    let runs = dword_runs(at, title, held, 0);
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
    }
    runs
}

/// One page chunk of [`Shadow::take`]: `held` takes the dwords of `title`
/// that differ (all of it if `whole`), and the runs that changed come back as
/// offsets in the chunk.
fn take_chunk(at: usize, title: &[u8], held: &mut [u8], whole: bool) -> Vec<(usize, usize)> {
    if whole {
        held.copy_from_slice(title);
        return if title.is_empty() { Vec::new() } else { vec![(0, title.len())] };
    }
    word_runs_put(at, title, held)
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VEXPORT_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VEXPORT_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    crate::watch::landing_cells_whole(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = dword_runs(at, title, merged, 0);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VEXPORT_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs};

    /// Changed dwords of GPU read-only memory go up joined over gaps of at
    /// most the gap given, as `[from, to)`; empty runs are none.
    #[test]
    fn read_only_runs_are_joined_over_small_gaps() {
        use super::joined_within;
        assert_eq!(joined_within(&[], 4096), []);
        assert_eq!(joined_within(&[(0, 4), (8, 4)], 0), [(0, 4), (8, 12)], "four bytes apart, none allowed");
        assert_eq!(joined_within(&[(0, 4), (4, 4)], 0), [(0, 8)], "touching");
        assert_eq!(joined_within(&[(0, 4), (8, 4)], 4), [(0, 12)]);
        assert_eq!(
            joined_within(&[(16, 4), (4100, 8), (9000, 4), (9000 + 4 + 4096, 4), (20_000, 0)], 4096),
            [(16, 4108), (9000, 13_104)],
            "4,080 bytes between the first two, 4,892 after them, 4,096 between the last two"
        );
    }

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`LIVE`], for the one-copy line (`crate::inplace::one_copy_line`), in every build.
pub(crate) fn live_copies() -> [u64; 2] {
    LIVE.each_ref().map(|n| n.load(Ordering::Relaxed))
}

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        if self.alias.is_some() {
            // Never counted with the copies (`ro_windows::alias_of`); the larger window goes with the last of its
            // holders, after this buffer (declared before it).
            self.elide_gone();
            ro_windows::alias_gone(self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        crate::memclass::copy_gone(self.class, self.len);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        self.elide_gone();
        let window = self.window;
        if self.mapped {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        if self.ro_bar {
            ro_bar_gone(self.len.next_multiple_of(PIECE as u64));
        }
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.bar.is_some() {
                WC_BAR_BYTES.fetch_sub(card.size, Ordering::Relaxed);
                crate::memclass::bar_gone(card.size);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
            if card.fine.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes_at(card.size, FINE_SHIFT), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VEXPORT_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VEXPORT_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VEXPORT_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VEXPORT_LATE_WAIT`/`VEXPORT_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod write_combined_tests {
    use super::is_write_combined;
    use crate::memclass::{freed, title_memory_class};

    /// A copy counts as write-combined only inside such memory, and not in
    /// what of it is let go (a part decommitted, or the whole allocation);
    /// the rest of a region a part of which went keeps its class.
    #[test]
    fn write_combined_regions() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f00_0000_0000usize;
        title_memory_class(base, 0x100_0000, 0x2404, 0x23, true);
        assert!(is_write_combined(base as u64, 0x1000));
        assert!(is_write_combined(base as u64 + 0xff_f000, 0x1000));
        assert!(!is_write_combined(base as u64 + 0xff_f000, 0x2000), "past its end");
        assert!(!is_write_combined(base as u64 - 0x1000, 0x2000), "before its start");
        freed(base + 0x10_0000, 0x1000);
        assert!(!is_write_combined(base as u64 + 0x10_0000, 0x1000), "the part decommitted");
        assert!(!is_write_combined(base as u64, 0x20_0000), "across it");
        assert!(is_write_combined(base as u64, 0x1000), "the rest");
        let other = base + 0x1000_0000;
        title_memory_class(other, 0x10_0000, 0x2404, 0x23, true);
        freed(other, 0);
        assert!(!is_write_combined(other as u64, 0x1000), "the allocation released");
        assert!(!is_write_combined(other as u64 + 0xf_f000, 0x1000), "all of it");
        freed(base, 0);
    }

    /// A declared range is cut into the parts that lie in GPU read-only title memory, in order and
    /// clipped to the range; none outside them, none once let go; shared memory beside them is
    /// not left out, nor CPU-only memory while its switch is off.
    #[test]
    fn gpu_read_only_parts_of_a_range() {
        use super::no_back_parts;
        let base = 0x7e00_0000_0000u64;
        title_memory_class(base as usize + 0x3000, 0x2000, 0x1004, 0x183, true);
        title_memory_class(base as usize, 0x1000, 0x1004, 0x183, true);
        title_memory_class(base as usize + 0x1000, 0x2000, 0x2004, 0x183, true);
        title_memory_class(base as usize + 0x5000, 0x1000, 0x4, 0x21, true);
        assert_eq!(
            no_back_parts(base + 0x800, base + 0x4000),
            [(base + 0x800, base + 0x1000, true), (base + 0x3000, base + 0x4000, true)]
        );
        assert_eq!(no_back_parts(base + 0x1000, base + 0x3000), [], "between them");
        assert_eq!(no_back_parts(base + 0x4000, base + 0x4000), [], "an empty range");
        assert_eq!(no_back_parts(base + 0x5000, base + 0x6000), [], "CPU-only, switch off");
        freed(base as usize + 0x3000, 0);
        assert_eq!(no_back_parts(base, base + 0x8000), [(base, base + 0x1000, true)], "the second let go");
        for at in [0, 0x1000, 0x5000] {
            freed(base as usize + at, 0);
        }
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    /// The compare after a submission (`Shadow::differing`) cuts a range of
    /// 32 MiB or more into slices on several threads, each cut on a piece of
    /// title memory. A copy that starts 32 KiB into a piece, compared from
    /// its first byte: the first cut lay below the copy's start, so the
    /// subtraction wrapped (and panicked with overflow checks), and in a
    /// release build the first slice was never compared. Every changed byte
    /// is found now, in the first slice too, and no unchanged piece.
    #[test]
    fn a_big_compare_finds_changes_in_its_first_slice() {
        const LEN: usize = 48 << 20;
        let before = vec![0u8; LEN];
        let mut copy = before.clone();
        let changed = [0usize, 100, (64 << 10) - 1, (64 << 10) + 5, 3 << 20, 20 << 20, 40 << 20, LEN - 1];
        for &at in &changed {
            copy[at] = 1;
        }
        // A title address 32 KiB into a 64 KiB piece (never read: the
        // compare reads the copy's own bytes).
        let start = 0x0012_3456_8000u64;
        let shadow = Shadow::unbacked(start, copy.as_mut_ptr(), LEN as u64, false);
        let found = shadow.differing(0, LEN, &before);
        for &at in &changed {
            assert!(found.iter().any(|&(a, n)| (a..a + n).contains(&at)), "the change at {at:#x} was not found: {found:x?}");
        }
        for &(a, n) in &found {
            assert!(changed.iter().any(|&at| (a..a + n).contains(&at)), "an unchanged piece at {a:#x}+{n:#x}");
            // Cut on pieces of title memory: each ends on a piece or at the range's end.
            assert!((start as usize + a + n).is_multiple_of(PIECE) || a + n == LEN, "{a:#x}+{n:#x}");
        }
    }

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line's rates (`crate::residency::budget`), without a lock: bytes of title memory the host copies
/// alive copy now ([`LIVE`]), and bytes of the windows let go as idle since the start ([`LET_GO`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn copies_and_let_go_bytes() -> [u64; 2] {
    [LIVE[1].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed)]
}

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.read().unwrap_or_else(|e| e.into_inner());
        let pages = copied.copied_count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = loose_taking();
        if map.is_empty() {
            return;
        }
        // Windows inside a larger one that nothing holds go first, idle or
        // not ([`share`]); their names now stand for the larger one.
        let mode = share();
        let mut early = if mode == SHARE_OFF { Vec::new() } else { let_go_for_larger(&mut map, mode == SHARE_HOLDER) };
        if !early.is_empty() {
            let (went, bytes) = (early.len(), early.iter().map(|s| s.len).sum::<u64>());
            crate::host::trail(|| {
                format!(
                    "sweep: {went} host copies of windows of title memory let go for a larger window that holds them ({} KiB), held by no list and no slot",
                    bytes >> 10
                )
            });
        }
        // Windows that slots show move to the larger one's copy, and go
        // once no slot shows them ([`slot_move`]).
        let moved = if slot_moves_on() { move_slots(&mut map, mode == SHARE_HOLDER) } else { Vec::new() };
        if !moved.is_empty() {
            let (went, bytes) = (moved.len(), moved.iter().map(|s| s.len).sum::<u64>());
            crate::host::trail(|| {
                format!(
                    "sweep: {went} host copies of windows of title memory let go once their slots showed a larger window's copy ({} KiB)",
                    bytes >> 10
                )
            });
            early.extend(moved);
        }
        let usual_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        // Sooner under pressure with `VEXPORT_PC_BUDGET` (`crate::residency::budget`): what a list or slot holds
        // stays all the same (below), and what goes waits for the bury lag ([`crate::host::retire`]).
        let idle_ms = crate::residency::budget::idle_ms(usual_ms);
        // (A name that stands for a copy holds it as its own key does.)
        let names = names_of(&map.shared);
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                held_by_table_alone(s, &names)
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        let gone: Vec<Arc<Shadow>> = idle.into_iter().filter_map(|key| map.remove(&key)).collect();
        if !names.is_empty() && !gone.is_empty() {
            let went: std::collections::HashSet<usize> = gone.iter().map(|s| Arc::as_ptr(s) as usize).collect();
            map.shared.retain(|_, s| !went.contains(&(Arc::as_ptr(s) as usize)));
        }
        drop(map);
        for shadow in early {
            // As below, but not counted with the idle ones.
            crate::host::retire(shadow);
        }
        if idle_ms < usual_ms {
            for s in &gone {
                if !crate::host::long_ago(s.used.load(Ordering::Relaxed), usual_ms, IDLE_FRAMES) {
                    crate::residency::budget::let_go_sooner(crate::residency::budget::SOONER_WINDOWS, s.len);
                }
            }
        }
        gone
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        // (Read: only summed. The write lock held every recording thread's ask for a window meanwhile.)
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        // (A window placed over a larger one's memory takes none of its own: `ro_windows`.)
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .filter(|s| s.alias.is_none())
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        if let Some(root) = &self.alias {
            return root.unwatched();
        }
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        if let Some(root) = &self.alias {
            return root.asked_ahead();
        }
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// Of a refresh of `[from, to)`: the part of it in the copy, if the copy was watched by the guards when last
    /// asked about (so its refresh is likely to ask them again) and is no title memory in place
    /// (`crate::policy::Strategy::ReguardRuns`, `crate::host`'s `reguard`). Only a hint: what the refresh asks is
    /// decided by the asking, as always.
    pub(crate) fn guarded_part(&self, from: usize, to: usize) -> Option<(usize, usize)> {
        if let Some(root) = &self.alias {
            // (Its range lies inside the larger window's.)
            return root.guarded_part(from.max(self.start as usize), to.min((self.start + self.len) as usize));
        }
        if self.place.is_some() || self.watched.load(Ordering::Relaxed) != GUARDED {
            return None;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        (from < to).then_some((from, to))
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        crate::memclass::copy_gone(shadow.class, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
        // The larger copy its views move to has the same bytes brought up to
        // date ([`slot_move`]): a slot moved there is read in its place.
        if let Some(to) = self.forward.get() {
            to.refresh(list, address, len);
        }
    }

    /// [`slot_move`]: the copies this one's refreshes and declared writes go
    /// to as well, nearest first (each holds the one before it).
    pub(crate) fn forwards(&self) -> impl Iterator<Item = &Arc<Shadow>> {
        std::iter::successors(self.forward.get(), |s| s.forward.get())
    }

    /// [`slot_move`]: whether views of this copy may be made on a larger
    /// window's copy now (cheap: one load).
    pub(crate) fn moving(&self) -> bool {
        self.forward_ready.load(Ordering::Acquire)
    }

    /// [`slot_move`]: the copy views of this one are made on now, past every
    /// move that may be made (the farthest copy reached by moves that are
    /// ready, one after the other), and how many bytes below this copy's
    /// start it begins. `None`: views of this copy stay on it.
    pub(crate) fn moved_to(&self) -> Option<(Arc<Shadow>, u64)> {
        let mut at = self;
        let mut to = None;
        while at.forward_ready.load(Ordering::Acquire)
            && let Some(next) = at.forward.get()
        {
            to = Some(next);
            at = next;
        }
        to.map(|to| (to.clone(), self.start - to.start))
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        let class = crate::memclass::copy_slot(start);
        crate::memclass::copy_made(class, len);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: RwLock::new(CopiedState::new(pages as usize)),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            has_pending: Default::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            asked_any: Default::default(),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            elide: AtomicU8::new(elide::OBSERVING),
            elide_track: Mutex::default(),
            wc: AtomicU8::new(0),
            mapped: false,
            ro_bar: false,
            alias: None,
            heap: None,
            place: None,
            forward: std::sync::OnceLock::new(),
            forward_ready: std::sync::atomic::AtomicBool::new(false),
            class,
        }
    }

    /// The copy's slot in `crate::memclass`'s sync cost by class.
    pub(crate) fn class_slot(&self) -> u8 {
        self.class
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // A slot of this copy's moved to the larger copy may be the view
        // written through ([`slot_move`]): what is written there is looked
        // for there too.
        if let Some(to) = self.forward.get() {
            to.gpu_writes(list, address, len.min(self.left(address)));
        }
        // (For indirect batches that end by what was written, `VEXPORT_INDIRECT_BATCH=3` and `4`:
        // the list keeps every range its shaders may write, whatever is done about copying it back.)
        if crate::draw::batch_spans() {
            list.shaders_write(address, len.min(self.left(address)));
        }
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        // Counted by the console's class of the memory under it (`crate::memclass`).
        crate::memclass::declared(address, len);
        // Wholly GPU read-only memory in card memory the CPU maps (`VEXPORT_GPU_READ_ONLY_IN_BAR`): the console's
        // shaders cannot write it, and the mapping is never read, so nothing of it is kept, compared or copied back.
        // So a window wholly in GPU read-only memory placed over a larger one's (`VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS`,
        // made only with `VEXPORT_GPU_READ_ONLY_NO_BACK` on): nothing of it is snapshot, compared or copied back.
        if self.ro_bar || self.alias.is_some() {
            GPU_RO_DECLARED[0].fetch_add(len, Ordering::Relaxed);
            GPU_RO_DECLARED[1].fetch_add(len, Ordering::Relaxed);
            return;
        }
        // The whole copy-back, off (`VEXPORT_COPYBACK=0`, [`copyback`]).
        if !copyback() {
            return;
        }
        // Write-combined title memory, which the title's CPU does not read
        // (`VEXPORT_WC_NO_BACK`, trustno1-coder/VIctory-NVIDIA 50c15a1, GPL-3.0):
        // what shaders write in a big copy with a card side stays on the card.
        if self.card.is_some() && self.len >= wc_no_back_min() && wc_no_back() && self.write_combined() {
            WC_LEFT.fetch_add(len, Ordering::Relaxed);
            return;
        }
        // Ported from maren-halv/VIctory-DXR dd83629 (GPL-3.0): a copy nothing but shaders has written for a
        // while is not declared, so not compared, fetched or landed (`elide`, `VEXPORT_COPYBACK_ELIDE`).
        if self.elide_skip() {
            self.elide_skipped(len);
            return;
        }
        // Leonida: parts the console has the GPU read only cannot have been written there
        // (`VEXPORT_GPU_READ_ONLY_NO_BACK`), nor parts it does not map for the GPU at all
        // (`VEXPORT_CPU_ONLY_NO_BACK`): by their class (`crate::memclass`), counted, and left out
        // with the switches.
        let left_out = no_back_parts(address, address + len);
        if !left_out.is_empty() {
            let mut at = address;
            for (from, to, read_only) in left_out {
                if read_only {
                    GPU_RO_DECLARED[1].fetch_add(to - from, Ordering::Relaxed);
                }
                if from > at {
                    list.defer_gpu_write(self, at as usize, (from - at) as usize);
                }
                at = at.max(to);
            }
            if at < address + len {
                list.defer_gpu_write(self, at as usize, (address + len - at) as usize);
            }
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// Whether all of the copy's title memory was asked for write-combined
    /// (`crate::memclass`); found once (`VEXPORT_WC_NO_BACK`).
    fn write_combined(&self) -> bool {
        // (2: found by `wc_memory`, not said yet; 3: said.)
        if self.wc.load(Ordering::Relaxed) == 3 {
            return true;
        }
        let wc = self.wc_memory();
        if wc && self.wc.swap(3, Ordering::Relaxed) != 3 {
            tracing::info!(
                start = format_args!("{:#x}", self.start),
                len = format_args!("{:#x}", self.len),
                "write-combined title memory: what shaders write in its copy is not copied back (VEXPORT_WC_NO_BACK)"
            );
        }
        wc
    }

    /// Whether all of the copy's title memory was asked for write-combined
    /// (`crate::memclass`), found once and said nothing of: for
    /// `crate::host`'s `VEXPORT_WC_ASK_RANGES`, which asks about such a
    /// copy's refreshed ranges and not their span.
    pub(crate) fn wc_memory(&self) -> bool {
        match self.wc.load(Ordering::Relaxed) {
            1 => false,
            0 => {
                let wc = is_write_combined(self.start, self.len);
                // (Not over a 3 another thread stored meanwhile.)
                let _ = self.wc.compare_exchange(0, if wc { 2 } else { 1 }, Ordering::Relaxed, Ordering::Relaxed);
                wc
            }
            _ => true,
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        // (A copy in card memory the CPU maps of GPU read-only memory: its writes are left out, `Shadow::gpu_writes`.)
        if self.place.is_some() || self.ro_bar || self.alias.is_some() {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            self.has_pending.store(true, Ordering::Release);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        self.has_pending.store(true, Ordering::Release);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            // (saturating: near the copy's start, the piece `at` lies in may
            // begin before the copy does)
            at.saturating_sub((start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        if pending.is_empty() {
            self.has_pending.store(false, Ordering::Release);
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        if pending_fast() {
            return self.has_pending.load(Ordering::Acquire);
        }
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// `false` if `pending` holds no range, told without its lock
    /// ([`pending_fast`]); `true` if it may hold one: the list says.
    fn may_pend(&self) -> bool {
        !pending_fast() || self.has_pending.load(Ordering::Acquire)
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.may_pend() && self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        if !self.may_pend() {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) if refresh_dirty() => copied.has_stale_in(base, a, e, &written),
            Some((_, written)) => !stale_pages_in(base, &copied.pages, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        if !self.may_pend() {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
                if refresh_dirty() {
                    copied.stale_pages_in(base, a, e, &written)
                } else {
                    stale_pages_in(base, &copied.pages, a, e, &written)
                }
            };
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                self.data as usize
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            *runs_left = left.into_inner().max(0) as usize;
            let mut taken = Vec::new();
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                MERGED[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
                MERGED[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                self.card_changed_runs(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            drop(before);
            drop(merging);
            {
                let mut copied = self.copied.write().unwrap_or_else(|e| e.into_inner());
                for page in taken {
                    copied.set(page - base, now);
                }
            }
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                let runs = if crate::host::words_under() { word_runs(lo, title, held) } else { changed_runs(title, held) };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        // Placed over a larger window's memory: its refresh is that window's, of the same bytes
        // (`VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS`).
        if let Some(root) = &self.alias {
            let (start, end) = (self.start as usize, (self.start + self.len) as usize);
            let (from, to) = (address.max(start), (address + len).min(end));
            if from >= to {
                return 0;
            }
            let copied = root.update(from, to - from);
            ro_windows::forwarded(copied);
            return copied;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        if self.may_pend() {
            let mut busy: Vec<(usize, usize)> = self
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, e)| a < to && e > from)
                .collect();
            if !busy.is_empty() {
                // Around ranges shaders are writing: the gaps, each as below
                // (in the world most submissions have such ranges; copying the
                // gaps whole cost ~1 s per frame).
                busy.sort_unstable();
                let (mut at, mut bytes) = (from, 0);
                for (a, e) in busy {
                    if a > at {
                        bytes += self.update_free(at, a);
                    }
                    at = at.max(e);
                }
                if at < to {
                    bytes += self.update_free(at, to);
                }
                return bytes;
            }
        }
        self.update_free(from, to)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        self.nothing_new_by(address, len, false)
    }

    /// [`Shadow::nothing_new`] by a quick look (`crate::policy::Strategy::RefreshEarly`): of the journal's notes
    /// only the region summary (`crate::watch::nothing_new_quick`), so its cost does not grow with what was
    /// written. `true` only where [`Shadow::nothing_new`] says `true` too; `false` also where it would have to walk
    /// notes, and then that one decides.
    pub(crate) fn nothing_new_quick(&self, address: usize, len: usize) -> bool {
        self.nothing_new_by(address, len, true)
    }

    fn nothing_new_by(&self, address: usize, len: usize, quick: bool) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if let Some(root) = &self.alias {
            return root.nothing_new_by(from, to - from, quick);
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        // Around ranges shaders are writing the refresh asks gap by gap.
        if self.may_pend() && self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from) {
            return false;
        }
        let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
        let ranged = copied.ranged(from, to);
        let base = start / PAGE;
        // A page never copied says no, and the bitmask finds one without
        // `watch::nothing_new` looking at every page.
        let same = (!refresh_dirty() || ranged != 0 || copied.range_all_copied(from / PAGE - base, (to - 1) / PAGE - base))
            && if quick {
                crate::watch::nothing_new_quick(from, to, base, &copied.pages, ranged)
            } else {
                crate::watch::nothing_new(from, to, base, &copied.pages, ranged)
            };
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        // With xmem's held runs (`VEXPORT_PAGES_WATCHED`), memory once found unwatchable may be watchable again (a
        // run moved back, a move that is over): one refresh in 64 of such ranges asks again, which watches it again
        // if it can. (The asking reports what was written since the write watch or the guards last answered; the
        // whole copies between kept the copy current.)
        let retry = || {
            static TICK: AtomicU64 = AtomicU64::new(0);
            HELD_HOOK.get().is_some() && TICK.fetch_add(1, Ordering::Relaxed) % 64 == 0
        };
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED || retry() {
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();
            let asked = crate::watch::writes(from, to, true).or_else(|| writes_in_parts(from, to));
            #[cfg(feature = "diagnostics")]
            crate::watch::part_since(crate::watch::rp::ASK_NS, asking);
            if let Some((now, written)) = asked {
                // (A range whose blocks rest after a write has no guard now.)
                let guarded = crate::watch::guarded(from, to) || self.watched.load(Ordering::Relaxed) == GUARDED;
                self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
                let copied = self.copy_stale(from, to, now, &written);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            // Runs of it xmem holds as write-watched memory make it neither all views (the guards) nor one
            // allocation (the kernel's write watch): they go back to being views, and the range is asked again
            // next time instead of being copied whole for good (play-1203-165247: the title's 174 MB heap, 1.85 GB
            // a frame, 1.2 fps).
            if !held_given_back(from, to) {
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
                UNWATCHED_BYTES.fetch_add((to - from) as u64, Ordering::Relaxed);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        crate::memclass::cpu_only_taken(from, to, crate::memclass::left::WHOLE, self.window);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VEXPORT_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VEXPORT_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            // (CPU-only blocks are left stale on purpose: `crate::memclass::cpu_only_unguarded`.)
            if !crate::memclass::left_stale(at / PAGE) && crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VEXPORT_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        #[cfg(feature = "diagnostics")]
        let planning = std::time::Instant::now();
        let base = self.start as usize / PAGE;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        // The page state stays locked until the planned copies are done and
        // the range is noted (a refresh that began later waits for the bytes
        // it would skip).
        let mut copied = self.copied.write().unwrap_or_else(|e| e.into_inner());
        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let ranged = if crate::watch::light() { copied.ranged(from, to) } else { 0 };
        let (runs, again_at) = if refresh_dirty() {
            // The pages never copied and those written, not every page.
            copied.plan_stale(base, start, end, from, to, now, ranged, written)
        } else {
            let mut writes = written.iter().peekable();
            let (mut runs, mut run) = (Vec::new(), None::<(usize, bool)>);
            // Pages taken before and written since: in the order of their runs.
            let mut again_at: Vec<(usize, u64)> = Vec::new();
            let last = (to - 1) / PAGE;
            for page in from / PAGE..=last {
                let write = match writes.peek() {
                    Some(&&(p, w)) if p == page => {
                        writes.next();
                        w
                    }
                    _ => 0,
                };
                let taken = copied.pages[page - base].max(ranged);
                if taken == 0 || write > taken {
                    // A page only partly in the range is copied in part: it
                    // stays stale for the rest.
                    if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                        copied.set(page - base, now);
                    }
                    // Cut where pages taken before meet pages never taken.
                    let again = taken != 0;
                    if again {
                        again_at.push((page, taken));
                    }
                    if let Some((first, known)) = run
                        && known != again
                    {
                        runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                        run = None;
                    }
                    run.get_or_insert((page, again));
                } else if let Some((first, known)) = run.take() {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                }
            }
            // Cut to the range: next to it shaders may be writing the copy.
            if let Some((first, known)) = run {
                runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
            }
            (runs, again_at)
        };
        let runs = if runs.is_empty() || again_at.is_empty() {
            runs
        } else {
            by_parts(runs, &again_at, &crate::watch::parts_written(&again_at))
        };
        #[cfg(feature = "diagnostics")]
        let taking = std::time::Instant::now();
        let bytes = self.take_all(runs);
        #[cfg(feature = "diagnostics")]
        let took = taking.elapsed().as_nanos() as u64;
        if crate::watch::light() {
            // All of the range is in the copy as of this asking.
            copied.ranged[0] = (from, to, now);
            if to - from >= copied.ranged[1].1 - copied.ranged[1].0 {
                copied.ranged[1] = (from, to, now);
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::watch::{part, rp};
            part(rp::COPY_NS, took);
            part(rp::COPY_BYTES, bytes as u64);
            part(rp::PLAN_NS, (planning.elapsed().as_nanos() as u64).saturating_sub(took));
        }
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> usize {
        const LONG: usize = 1 << 20;
        const PART: usize = 256 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            for (from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            this.take(from, to, known);
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), next - at) };
                    if title == held {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        held.copy_from_slice(title);
                        self.changed(at - start, next - start);
                        self.card_took(at - start, next - start);
                    }
                    at = next;
                }
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        // What of CPU-only memory refreshes take, by address (`crate::memclass::cpu_only_unguarded`).
        #[cfg(feature = "diagnostics")]
        {
            use crate::memclass::left;
            crate::memclass::cpu_only_taken(from, to, if known { left::TAKEN } else { left::TAKEN_NEW }, self.window);
        }
        // Which blocks copies take, for the blocks kept open (`crate::watch::keep`, GPU read-only "upload once").
        crate::watch::keep::taken(from, to, known);
        let Some(card) = self.card.as_ref().filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed()) else {
            // GPU read-only title memory goes up by what changed
            // ([`gpu_ro_send_changed`]), and so do its blocks kept open
            // ([`Shadow::take_kept`]); with diagnostics it is cut out to be
            // counted, switch or not.
            if cfg!(feature = "diagnostics")
                || (known && self.card.is_some() && gpu_ro_send_changed())
                || (known && crate::watch::keep::any())
            {
                self.take_by_class(from, to, known, &TITLE);
                return to - from;
            }
            return self.take_as_before(from, to, known);
        };
        let whole = !known && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let start = self.start as usize;
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                let runs = if refresh_dirty() {
                    // Compared and put in one pass, with AVX2 from any address.
                    take_chunk(at, title, held, whole)
                } else {
                    let runs = if whole { vec![(0, n)] } else { dword_runs(at, held, title, 0) };
                    for &(a, len) in &runs {
                        held[a..a + len].copy_from_slice(&title[a..a + len]);
                    }
                    runs
                };
                for &(a, len) in &runs {
                    self.changed(at - start + a, at - start + a + len);
                }
                if known && crate::watch::keep::any() && crate::watch::keep::kept(at / PAGE) {
                    // A block kept open, compared here as any other of this copy.
                    let sent: usize = runs.iter().map(|r| r.1).sum();
                    crate::watch::keep::compared(at / PAGE, n as u64, sent as u64, 0, !runs.is_empty());
                }
                self.card_took_runs(runs.iter().map(|&(a, len)| (at - start + a, at - start + a + len)));
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                SEND[0].fetch_add(n as u64, Ordering::Relaxed);
                if runs.is_empty() {
                    SEND[1].fetch_add(n as u64, Ordering::Relaxed);
                }
                SEND[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                SEND[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                at += n;
            }
        });
        to - from
    }

    /// [`Shadow::take`] of `[from, to)` where only what changed goes up for
    /// none of it: what lands beside, or the whole range.
    fn take_as_before(&self, from: usize, to: usize, known: bool) -> usize {
        if known && self.card.is_some() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
            return self.take_landed(from, to);
        }
        self.copy(from, to)
    }

    /// [`Shadow::take`] of `[from, to)`, cut where the console's class of the
    /// memory changes (`crate::memclass::stretch_at`, cached per thread): the
    /// GPU read-only parts the copy held before, of a copy with a card side,
    /// by what changed ([`Shadow::take_read_only`], with
    /// [`gpu_ro_send_changed`]); all else as before. What is taken of GPU
    /// read-only memory is counted ([`crate::memclass::ro`]).
    fn take_by_class(&self, from: usize, to: usize, known: bool, title: &'static std::thread::LocalKey<std::cell::RefCell<Vec<u8>>>) {
        use crate::memclass::{ro, ro_taken};
        let mut at = from;
        while at < to {
            let (_, end, slot) = crate::memclass::stretch_at(at as u64);
            // (The stretch holds `at`: it ends past it.)
            let next = usize::try_from(end).unwrap_or(usize::MAX).clamp(at + 1, to);
            let bytes = (next - at) as u64;
            let read_only = slot == crate::memclass::Class::GpuReadOnly as u8;
            if read_only && self.window {
                ro_taken(ro::IN_WINDOWS, bytes);
            }
            if !read_only {
                self.take_as_before(at, next, known);
                at = next;
                continue;
            }
            // Blocks kept open are compared (`crate::watch::keep`); the rest of the stretch as before.
            // (Not in a copy in card memory the CPU maps: the compare reads the copy, and such a mapping is never read.)
            let rest = if known && crate::watch::keep::any() && !self.ro_bar { self.take_kept(at, next, title) } else { vec![(at, next)] };
            for (at, next) in rest {
                let bytes = (next - at) as u64;
                if self.card.is_none() {
                    ro_taken(ro::NO_CARD, bytes);
                    self.take_as_before(at, next, known);
                } else if !known {
                    // Never taken: up whole (nothing says both sides hold the same yet).
                    ro_taken(ro::NEVER, bytes);
                    self.take_as_before(at, next, known);
                } else {
                    let began = crate::memclass::clock();
                    let ns = || began.map_or(0, |b| b.elapsed().as_nanos() as u64);
                    if gpu_ro_send_changed() {
                        let (sent, runs) = title.with_borrow_mut(|title| self.take_read_only(at, next, title));
                        ro_taken(ro::COMPARED, bytes);
                        ro_taken(ro::SENT, sent);
                        ro_taken(ro::RUNS, runs);
                        ro_taken(ro::COMPARE_NS, ns());
                    } else {
                        self.take_as_before(at, next, known);
                        ro_taken(ro::WHOLE, bytes);
                        ro_taken(ro::WHOLE_NS, ns());
                    }
                }
            }
            at = next;
        }
    }

    /// Of `[from, to)`, GPU read-only title memory this copy held before: the parts in blocks kept open
    /// (`crate::watch::keep`, `VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE`) are taken by what changed
    /// ([`Shadow::take_read_only`]: title memory compared with the CPU's side, only the dwords that differ put in
    /// and, with a card side, sent up), with a card side or without; each block's compare is told to the guards,
    /// which keep a block open while compares find it changing. The parts in other blocks come back, in order, to
    /// be taken as before.
    fn take_kept(&self, from: usize, to: usize, title: &'static std::thread::LocalKey<std::cell::RefCell<Vec<u8>>>) -> Vec<(usize, usize)> {
        let mut rest: Vec<(usize, usize)> = Vec::new();
        let mut at = from;
        while at < to {
            let block = at / PAGE;
            let next = ((block + 1) * PAGE).min(to);
            if crate::watch::keep::kept(block) {
                let began = crate::memclass::clock();
                let (sent, _) = title.with_borrow_mut(|title| self.take_read_only(at, next, title));
                let ns = began.map_or(0, |b| b.elapsed().as_nanos() as u64);
                crate::watch::keep::compared(block, (next - at) as u64, sent, ns, sent != 0);
            } else {
                match rest.last_mut() {
                    Some(last) if last.1 == at => last.1 = next,
                    _ => rest.push((at, next)),
                }
            }
            at = next;
        }
        rest
    }

    /// [`Shadow::take`] of `[from, to)`, GPU read-only title memory that this
    /// copy, which has a card side, held before ([`gpu_ro_send_changed`]): the
    /// dwords title memory holds otherwise than the CPU's side go into it, and
    /// only they go up, joined within a 64 KiB block where at most
    /// [`RO_JOIN`] bytes lie between (those are the same on both sides). The
    /// bytes sent up and the runs they go in.
    fn take_read_only(&self, from: usize, to: usize, title: &mut Vec<u8>) -> (u64, u64) {
        let start = self.start as usize;
        let (mut sent, mut count) = (0u64, 0u64);
        title.resize(PAGE, 0);
        let mut at = from;
        while at < to {
            let n = (PAGE - at % PAGE).min(to - at);
            let title = &mut title[..n];
            // (Pages that are not there read as zeros.)
            crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
            // SAFETY: inside the mapping of the copy's CPU side, which nothing
            // else reads or writes there (the card copies from it): no
            // shader's range holds it, and the parts of a refresh lie apart.
            let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
            let was = crate::host::upcheck::on().then(|| held.to_vec());
            let runs = joined_within(&word_runs_put(at, title, held), RO_JOIN);
            for &(a, b) in &runs {
                self.changed(at - start + a, at - start + b);
            }
            self.card_took_runs(runs.iter().map(|&(a, b)| (at - start + a, at - start + b)));
            if let Some(was) = was {
                crate::host::upcheck::note(self.id, at - start, &was, held);
            }
            sent += runs.iter().map(|&(a, b)| (b - a) as u64).sum::<u64>();
            count += runs.len() as u64;
            at += n;
        }
        (sent, count)
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy: a refresh, which takes what the title's
    /// CPU wrote (straight into a card side the CPU maps, [`Shadow::card_took_runs`]).
    fn copy(&self, from: usize, to: usize) -> usize {
        self.copy_as(from, to, true)
    }

    /// [`Shadow::copy`]; `straight`: the bytes may go straight into a card side the CPU maps (a refresh), else they
    /// go up on the card in the order of the queue (what our own steps wrote, [`send_copied`]).
    fn copy_as(&self, from: usize, to: usize, straight: bool) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        if self.ro_bar && from < to {
            // Written straight into card memory the CPU maps: out of the processor's write-combining buffers before
            // the submission that reads them.
            store_fence();
            ro_bar_written((to - from) as u64);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        if straight {
            self.card_took(from - start, to - start);
        } else {
            self.card_changed(from - start, to - start);
        }
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`: copied to the card's side on the card, in the order of the queue
    /// (`Host::card_before`), also where the card's side is mapped ([`Bar`]).
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        self.card_note(runs, true);
    }

    /// A refresh took what the title's CPU wrote at offsets `[from, to)` into the CPU's side ([`Shadow::card_took_runs`]).
    fn card_took(&self, from: usize, to: usize) {
        self.card_took_runs(std::iter::once((from, to)));
    }

    /// A refresh took what the title's CPU wrote at each of `runs` (offsets) into the CPU's side. Where the card's
    /// side is in card memory the CPU maps ([`Bar`]), the runs go straight into it from the CPU's side (which is
    /// read; the mapping is only written) and are noted only to be hashed again and for the landing
    /// (`Card::dirty`): nothing is copied on the card for them. Runs in pages our own steps wrote go up on the card
    /// as before. Elsewhere this is [`Shadow::card_changed_runs`].
    fn card_took_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(bar) = self.card.as_ref().and_then(|c| c.bar.as_ref()) else {
            self.card_changed_runs(runs);
            return;
        };
        let runs: Vec<(usize, usize)> = runs.filter(|r| r.0 < r.1).collect();
        if runs.is_empty() {
            return;
        }
        let straight: Vec<(usize, usize)> = if bar.any_ours.load(Ordering::Acquire) {
            let ours = bar.ours.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let parts = cut_by_ours(self.start as usize, &runs, &ours);
            let queued: Vec<(usize, usize)> = parts.iter().filter(|p| p.2).map(|p| (p.0, p.1)).collect();
            if !queued.is_empty() {
                crate::memclass::bar_queued(queued.iter().map(|r| (r.1 - r.0) as u64).sum());
                self.card_changed_runs(queued.into_iter());
            }
            parts.into_iter().filter(|p| !p.2).map(|p| (p.0, p.1)).collect()
        } else {
            runs
        };
        if straight.is_empty() {
            return;
        }
        // Noted before they are written, as the runs of a copy with two sides are noted before they are sent: a
        // landing that finds them noted leaves them out (`Card::skip`), whether the fetch it lands saw them or not.
        // (Landings are of declared ranges, which no refresh writes: `Shadow::update` leaves them out.)
        self.card_note(straight.iter().copied(), false);
        let len = self.len as usize;
        let mut bytes = 0usize;
        for &(from, to) in &straight {
            let to = to.min(len);
            if from >= to {
                continue;
            }
            // SAFETY: both mappings hold the copy's bytes (`Card::size` is its length rounded up); the CPU's side is
            // read, the card's only written. No other refresh writes these bytes now (the parts of a refresh lie
            // apart), and no shader's declared range holds them (`Shadow::update` leaves those out).
            unsafe { std::ptr::copy_nonoverlapping(self.data.add(from).cast_const(), (bar.at as *mut u8).add(from), to - from) };
            bytes += to - from;
        }
        store_fence();
        crate::memclass::bar_written(bytes as u64, straight.len() as u64);
    }

    /// `runs` changed on the CPU's side: noted in `Card::dirty` (to be hashed again, and for the landing), and with
    /// `send` to be copied to the card's side on the card (where it is mapped, `Bar::queued` says which).
    fn card_note(&self, runs: impl Iterator<Item = (usize, usize)>, send: bool) {
        let Some(card) = &self.card else {
            return;
        };
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        // (Locked inside `dirty`'s lock, as `card_take` takes it.)
        let mut queued = card.bar.as_ref().filter(|_| send).map(|bar| bar.queued.lock().unwrap_or_else(|e| e.into_inner()));
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
            if let Some(queued) = queued.as_mut() {
                match queued.last_mut() {
                    Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                    _ => queued.push((from, to)),
                }
            }
        }
        drop(queued);
        card.has_dirty.store(true, Ordering::Release);
        // (Under the lock: what takes the list sees it or finds it set. And
        // in the queue from when it goes up until the list is taken.)
        if !card.touched.swap(true, Ordering::AcqRel) {
            CARD_QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push(std::ptr::from_ref(self) as usize);
        }
    }

    /// [`card_dirty`] for this copy: the changed offsets, joined, taken;
    /// none if nothing changed since they were last taken. `queued`: the
    /// copy came out of [`CARD_QUEUE`], and its mark goes down under the
    /// list's lock, so that a change after this puts it there again; else
    /// the mark is looked at first, as before.
    ///
    /// With them, of a copy whose card side the CPU maps ([`Bar`]), the ranges of them to be copied on the card
    /// (`Bar::queued`, taken under the same lock); `None` for any other copy, whose ranges all are.
    fn card_take_with(&self, sent_as: u64, fetched: u64, queued: bool) -> (Vec<(usize, usize)>, Option<Vec<(usize, usize)>>) {
        let Some(c) = self.card.as_ref() else {
            return (Vec::new(), None);
        };
        if !queued && !c.touched.swap(false, Ordering::AcqRel) {
            return (Vec::new(), None);
        }
        let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
        if queued {
            c.touched.store(false, Ordering::Release);
        }
        let ranges = joined(std::mem::take(&mut *dirty));
        let sends = c.bar.as_ref().map(|bar| joined(std::mem::take(&mut *bar.queued.lock().unwrap_or_else(|e| e.into_inner()))));
        if relay() {
            let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
            sent.forget(fetched);
            sent.note_joined(sent_as, ranges.clone());
            // Before `has_dirty` goes down: a reader that finds that down
            // finds this up.
            c.has_sent.store(!sent.is_empty(), Ordering::Release);
        }
        c.has_dirty.store(false, Ordering::Release);
        (ranges, sends)
    }

    /// [`Shadow::card_take_with`]'s changed ranges alone.
    #[cfg(test)]
    fn card_take(&self, sent_as: u64, fetched: u64, queued: bool) -> Vec<(usize, usize)> {
        self.card_take_with(sent_as, fetched, queued).0
    }

    /// Whether the copy's card side lies in card memory the CPU maps ([`Bar`]).
    pub(crate) fn in_bar(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.bar.is_some())
    }

    /// Of a copy whose card side the CPU maps: title memory `[at, at + len)` was written by a step of ours
    /// ([`ours_wrote`]); its 64 KiB pages go up on the card from now on.
    fn bar_ours(&self, at: usize, len: usize) {
        let Some(bar) = self.card.as_ref().and_then(|c| c.bar.as_ref()) else {
            return;
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (at.max(start), at.saturating_add(len).min(end));
        if from >= to {
            return;
        }
        let first = start / PAGE;
        let mut ours = bar.ours.lock().unwrap_or_else(|e| e.into_inner());
        if ours.is_empty() {
            ours.resize((end.div_ceil(PAGE) - first).div_ceil(64), 0);
        }
        for page in from / PAGE - first..(to - 1) / PAGE - first + 1 {
            ours[page / 64] |= 1 << (page % 64);
        }
        bar.any_ours.store(true, Ordering::Release);
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| {
            if refresh_dirty() && !c.has_dirty.load(Ordering::Acquire) {
                return Vec::new();
            }
            c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone()
        })
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<u64>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(crate::hashslab::Hashes::va);
        Some((&card.staging, before, card.size))
    }

    /// Of a copy in the card's memory: the hashes kept on the card at the
    /// grain of `shift` ([`PIECE_SHIFT`]: those of `card_sides`; [`FINE_SHIFT`]:
    /// those of each 4 KiB page), if made yet.
    pub(crate) fn card_hashes(&self, shift: u32) -> Option<u64> {
        let card = self.card.as_ref()?;
        let hashes = if shift == FINE_SHIFT { &card.fine } else { &card.before };
        hashes.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(crate::hashslab::Hashes::va)
    }

    /// Of a copy in the card's memory: makes its hashes of 4 KiB pages with
    /// `make` (bytes to buffer) if it has none. Whether it has them now.
    /// What they hold is the caller's to set (a hashing whole, and
    /// [`Shadow::card_set_hashed_grain`]).
    pub(crate) fn card_make_fine(&self, make: impl FnOnce(u64) -> Option<crate::hashslab::Hashes>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut fine = card.fine.lock().unwrap_or_else(|e| e.into_inner());
        if fine.is_none() {
            let bytes = card_hash_bytes_at(card.size, FINE_SHIFT);
            *fine = make(bytes);
            if fine.is_some() {
                CARD_BYTES[1].fetch_add(bytes, Ordering::Relaxed);
            }
        }
        fine.is_some()
    }

    /// The grain whose hashes hold the card side as last sent up (its shift),
    /// 0 if neither does yet.
    pub(crate) fn card_hashed_grain(&self) -> u32 {
        self.card.as_ref().map_or(0, |c| c.hashed.load(Ordering::Acquire))
    }

    /// The hashes of the grain of `shift` are made whole and kept from here on.
    pub(crate) fn card_set_hashed_grain(&self, shift: u32) {
        if let Some(card) = &self.card {
            card.hashed.store(shift, Ordering::Release);
        }
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<crate::hashslab::Hashes>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    /// In pieces of the grain of `shift`.
    pub(crate) fn card_span(&self, address: usize, end: usize, shift: u32) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to, shift))
    }

    /// The pieces (of the grain of `shift`) that hold offsets `[from, to)`
    /// of the copy (cut to it), as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize, shift: u32) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to, shift)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece (of the grain of `shift`) that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize, shift: u32) -> u32 {
        pieces_at_grain(self.start as usize, at, at + 1, shift).start as u32
    }

    /// The offsets of the copy that piece `piece` (of the grain of `shift`)
    /// holds.
    pub(crate) fn card_piece_whole(&self, piece: u32, shift: u32) -> (usize, usize) {
        piece_at_grain(self.start as usize, self.len as usize, piece as usize, shift)
    }

    /// The offsets the compare on the card hashes of a piece (of the grain
    /// of `shift`): what lies of it in the card's buffer (which may be
    /// longer than the copy), widened to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32, shift: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize, shift)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VEXPORT_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VEXPORT_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        // Every piece fetched from a copy in the card's memory comes here
        // once, landed or merged (`crate::memclass`'s sync cost by class).
        crate::memclass::fetched(self.class, fetched as u64, written as u64);
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip = card.skip(at, at + n, fetched_after);
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                staging: none(),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                has_dirty: Default::default(),
                has_sent: Default::default(),
                fine: Mutex::default(),
                hashed: Default::default(),
                size: len.next_multiple_of(PIECE as u64),
                bar: None,
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// A copy of GPU read-only title memory `[start, start + len)` made as [`ro_bar_for`] makes one
    /// (`VEXPORT_GPU_READ_ONLY_IN_BAR`): one buffer, `data` its mapping, no CPU side. With `buffer` (`None`: `data` is
    /// plain memory of the caller's and the copy is never let go) it is counted as a made one is, and let go.
    pub(crate) fn ro_bar_for_test(start: u64, len: u64, buffer: Option<ID3D12Resource>, data: *mut u8) -> Arc<Shadow> {
        let backed = buffer.is_some();
        // SAFETY: an interface pointer nothing calls (only without a buffer).
        let buffer = buffer.unwrap_or_else(|| unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) });
        // SAFETY: a live buffer, if there is one.
        let gpu = if backed { unsafe { buffer.GetGPUVirtualAddress() } } else { 0 };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.ro_bar = true;
        let shadow = Arc::new(shadow);
        if backed {
            let size = len.next_multiple_of(PIECE as u64);
            CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
            RO_BAR[ro_bar::ALIVE].fetch_add(size, Ordering::Relaxed);
            RO_BAR[ro_bar::ALIVE_COPIES].fetch_add(1, Ordering::Relaxed);
        } else {
            std::mem::forget(shadow.clone());
        }
        shadow
    }

    /// Whether the copy is one [`ro_bar_for`] makes.
    pub(crate) fn ro_bar_for_tests(&self) -> bool {
        self.ro_bar
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// A copy of title memory `[start, start + len)` whose card side lies in card memory the CPU maps
    /// (`VEXPORT_WC_IN_BAR`): `buffer` is the card's side, `bar` its mapping, `staging` and `data` the CPU's side.
    /// With no buffers behind it (`None`), `data` and `bar` are plain memory of the caller's, and it is never let go.
    pub(crate) fn with_bar(
        start: u64,
        len: u64,
        buffers: Option<(ID3D12Resource, ID3D12Resource)>,
        data: *mut u8,
        bar: *mut u8,
    ) -> Arc<Shadow> {
        let backed = buffers.is_some();
        // SAFETY: an interface pointer nothing calls (only without buffers).
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let (buffer, staging) = buffers.unwrap_or_else(|| (none(), none()));
        // SAFETY: a live buffer, if there is one.
        let gpu = if backed { unsafe { buffer.GetGPUVirtualAddress() } } else { 0 };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.card = Some(Card {
            staging,
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            has_dirty: Default::default(),
            has_sent: Default::default(),
            fine: Mutex::default(),
            hashed: Default::default(),
            size: len.next_multiple_of(PIECE as u64),
            bar: Some(Bar::new(bar as usize)),
        });
        let shadow = Arc::new(shadow);
        if !backed {
            std::mem::forget(shadow.clone());
        }
        shadow
    }

    /// [`Shadow::card_take_with`] as `crate::host`'s `card_before` takes it: what changed, and what of it goes up
    /// on the card.
    pub(crate) fn take_for_test(&self, sent_as: u64) -> (Vec<(usize, usize)>, Option<Vec<(usize, usize)>>) {
        self.card_take_with(sent_as, 0, false)
    }

    /// A refresh of title memory `[from, to)` (addresses), whole, as [`Shadow::update`] makes one where the memory
    /// is not write-watched.
    pub(crate) fn refresh_whole_for_test(&self, from: usize, to: usize) {
        self.copy(from, to);
    }

    /// How often the copy stands in the queue of changed copies.
    fn card_queued(&self) -> usize {
        let at = std::ptr::from_ref(self) as usize;
        CARD_QUEUE.lock().unwrap().iter().filter(|&&queued| queued == at).count()
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        card.has_sent.store(!sent.is_empty(), Ordering::Release);
        card.has_dirty.store(false, Ordering::Release);
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        card.has_dirty.store(false, Ordering::Release);
        ranges
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip = card.skip(from, to, fetched_after);
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            let near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
            let parts: Vec<(usize, usize)> = outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merging = crate::memclass::clock();
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.data.add(lo), &parts, true, notes, self) };
            crate::memclass::merged(self.class, merging);
            // What the merge found in it, for why it was fetched (`crate::memclass`).
            #[cfg(feature = "diagnostics")]
            crate::memclass::looked(self.class, crate::land::looked());
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.note_landing(lo, hi);
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        unsafe { crate::land::piece(self.start as usize + at, self.data.add(at), held.add(at), &[(0, n)], false, notes, self) }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.write().unwrap_or_else(|e| e.into_inner());
        let Some(&at) = copied.pages.get(page) else {
            return false;
        };
        let held = at != 0 && at >= before && crate::watch::block_published(block);
        if held {
            copied.set(page, at.max(now));
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            staging: buffer,
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
                touched: Default::default(),
                has_dirty: Default::default(),
                has_sent: Default::default(),
                fine: Mutex::default(),
                hashed: Default::default(),
            size: len as u64,
            bar: None,
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    card.has_dirty.store(!dirty.is_empty(), Ordering::Release);
                    let sent_runs = super::SentRuns::of(&sent);
                    card.has_sent.store(!sent_runs.0.is_empty(), Ordering::Release);
                    *card.sent.lock().unwrap() = sent_runs;
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        shadow.has_pending.store(true, Ordering::Release);
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                    card.has_sent.store(!sent.0.is_empty(), Ordering::Release);
                    card.has_dirty.store(false, Ordering::Release);
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| (*b as u32 * 5 + round) % 3 != 0) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// Answers a thread remembers.
const FOUND_MOST: usize = 1024;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VEXPORT_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VEXPORT_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize % FOUND_MOST
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

/// Whether a thread also remembers what its asks for memory outside buffers
/// found (`VEXPORT_QUICK_FIND_WINDOWS=1`; off by default, and only on the
/// 4 MiB grid without tails: with finer windows the answer depends on the
/// other windows).
///
/// Ported from gmanka/victory 32be36d (fork PR #1237), which remembers the
/// asks of windows as well as of buffers: 89 % of its 540,000 asks a frame
/// were answered without a lock, and the measured gain was about 14 ms a
/// frame on a discrete card. [`FOUND`] holds buffers only; an ask outside
/// every buffer still walks up to 64 buffers under their lock, then the
/// windows' lock. Here the answer is kept while neither table has changed
/// ([`BUFFERS_CHANGED`], [`LOOSE_CHANGED`]), by the same rule.
/// Measure it with `VEXPORT_AB=<seconds>,VEXPORT_QUICK_FIND_WINDOWS`.
fn quick_windows() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VEXPORT_QUICK_FIND_WINDOWS") {
        return on && !fine();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_QUICK_FIND_WINDOWS").is_some_and(|v| v == "1")) && !fine()
}

/// How often [`LOOSE`] was taken to lose a window (before it is looked at).
static LOOSE_CHANGED: AtomicU64 = AtomicU64::new(1);

/// [`LOOSE`] to take a window out of. As [`buffers`]: the count goes up once
/// the lock is held and before anything is looked at, so a thread that took
/// an answer out of its memory and finds the count as it was has an answer
/// from before the window was counted as held by nobody else.
fn loose_taking() -> std::sync::RwLockWriteGuard<'static, Windows> {
    let map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// What a thread remembers of its asks: (address, bytes), the two counts
/// they were answered at, and the answer, held weakly.
struct Memory<T>(Vec<(u64, u64, (u64, u64), std::sync::Weak<T>)>);

impl<T> Memory<T> {
    const fn new() -> Self {
        Memory(Vec::new())
    }

    fn slot(address: u64, len: u64) -> usize {
        let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h >> 54) as usize % FOUND_MOST
    }

    fn get(&self, address: u64, len: u64, counts: (u64, u64)) -> Option<Arc<T>> {
        let (a, n, at, answer) = self.0.get(Self::slot(address, len))?;
        ((*a, *n, *at) == (address, len, counts)).then(|| answer.upgrade()).flatten()
    }

    fn put(&mut self, address: u64, len: u64, counts: (u64, u64), answer: &Arc<T>) {
        if self.0.is_empty() {
            self.0.resize_with(FOUND_MOST, || (0, 0, (0, 0), std::sync::Weak::new()));
        }
        self.0[Self::slot(address, len)] = (address, len, counts, Arc::downgrade(answer));
    }
}

thread_local! {
    /// The answers of [`lookup`] that were windows ([`quick_windows`]).
    static FOUND_WINDOWS: std::cell::RefCell<Memory<Shadow>> = const { std::cell::RefCell::new(Memory::new()) };
}

/// The two counts: of [`BUFFERS`] and of [`LOOSE`].
fn table_counts() -> (u64, u64) {
    (BUFFERS_CHANGED.load(Ordering::SeqCst), LOOSE_CHANGED.load(Ordering::SeqCst))
}

/// What this thread remembers of an ask of memory outside buffers, if
/// neither table changed since `counts` (read before the ask was looked at).
fn found_window(address: u64, len: u64, counts: (u64, u64)) -> Option<Arc<Shadow>> {
    let shadow = FOUND_WINDOWS.with(|f| f.borrow().get(address, len, counts))?;
    // As `found`: whoever takes a map to let a copy go that nobody holds
    // finds it held now, or had counted before.
    std::sync::atomic::fence(Ordering::SeqCst);
    if table_counts() != counts {
        return None;
    }
    // As `loose` notes an ask of a window it hands out.
    note_ask(&shadow, address, address.saturating_add(len.max(1)), len <= 1);
    Some(shadow)
}

/// `loose`, and a window it gives is remembered ([`quick_windows`]) at
/// `counts`, which were read before the tables were looked at.
fn loose_remembered(address: u64, len: u64, end: u64, any: bool, counts: Option<(u64, u64)>) -> Option<Arc<Shadow>> {
    let shadow = loose(address, end, len <= 1, any)?;
    if let Some(counts) = counts.filter(|_| shadow.window) {
        FOUND_WINDOWS.with(|f| f.borrow_mut().put(address, len, counts, &shadow));
    }
    Some(shadow)
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = loose_taking();
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
        // (No name is given a copy in place, `share`; should one be, it goes
        // with the copy.)
        if !gone.is_empty() && !map.shared.is_empty() {
            map.shared.retain(|_, s| !gone.iter().any(|g| Arc::ptr_eq(g, s)));
        }
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// What xmem gives the GPU side for its pages held as write-watched memory (`VEXPORT_PAGES_WATCHED`): told a
/// range, it sends the held runs in it back to being views and says whether there were any.
static HELD_HOOK: std::sync::OnceLock<fn(usize, usize) -> bool> = std::sync::OnceLock::new();

/// Sets xmem's [`HELD_HOOK`] (once).
pub fn title_memory_held_hook(hook: fn(usize, usize) -> bool) {
    let _ = HELD_HOOK.set(hook);
}

/// What xmem gives the GPU side to find its held runs (`VEXPORT_PAGES_WATCHED`): those in a range, as (address,
/// bytes) in address order.
static HELD_RUNS_HOOK: std::sync::OnceLock<fn(usize, usize) -> Vec<(usize, usize)>> = std::sync::OnceLock::new();

/// Sets xmem's [`HELD_RUNS_HOOK`] (once).
pub fn title_memory_held_runs_hook(hook: fn(usize, usize) -> Vec<(usize, usize)>) {
    let _ = HELD_RUNS_HOOK.set(hook);
}

/// [`crate::watch::writes`] of `[from, to)` where it refused the range because xmem holds runs of it as private
/// write-watched memory beside views: each held run asked of the kernel's write watch, each part between of the
/// guards, and the answers joined. The number that stands is the lowest of the parts' (a page noted at a higher one
/// is copied again next time: never one too few). None if a part is refused as well.
fn writes_in_parts(from: usize, to: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let runs = HELD_RUNS_HOOK.get()?(from, to);
    if runs.is_empty() {
        return None;
    }
    let mut parts = Vec::with_capacity(2 * runs.len() + 1);
    let mut at = from;
    for (base, len) in runs {
        let (start, end) = (base.max(from), base.saturating_add(len).min(to));
        if start >= end {
            continue;
        }
        if at < start {
            parts.push((at, start));
        }
        parts.push((start, end));
        at = end;
    }
    if at < to {
        parts.push((at, to));
    }
    let mut now = u64::MAX;
    let mut written = Vec::new();
    for (start, end) in parts {
        let (n, w) = crate::watch::writes(start, end, true)?;
        now = now.min(n);
        written.extend(w);
    }
    written.sort_unstable_by_key(|&(page, _)| page);
    written.dedup_by_key(|&mut (page, _)| page);
    PARTS_ASKED.fetch_add(1, Ordering::Relaxed);
    Some((now, written))
}

/// Bytes of ranges marked not watched for good ([`Shadow::update_free`]).
pub static UNWATCHED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Ranges [`writes_in_parts`] answered.
pub static PARTS_ASKED: AtomicU64 = AtomicU64::new(0);

/// Asks xmem to give back held runs in `[from, to)` ([`HELD_HOOK`]); whether there were any.
fn held_given_back(from: usize, to: usize) -> bool {
    HELD_HOOK.get().is_some_and(|hook| hook(from, to))
}

/// Whether a title buffer the GPU side knows overlaps `[at, at + len)` and reaches past it: a run there held as
/// write-watched memory would leave that buffer's range neither all views nor one allocation, which nothing can watch
/// ([`held_given_back`]). Looks at the 4096 buffers starting nearest before the range's end.
pub fn title_memory_buffer_straddles(at: usize, len: usize) -> bool {
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    buffers_read()
        .range(..(end, 0))
        .rev()
        .take(4096)
        .any(|((from, _), e)| e.end > start && (*from < start || e.end > end))
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    // Read before either table is (a change since makes the answer old).
    let counts = (quick && quick_windows()).then(table_counts);
    if let Some(counts) = counts
        && let Some(shadow) = found_window(address, len, counts)
    {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((_, Entry { shadow: Some(shadow), .. })) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, BUFFERS_CHANGED.load(Ordering::SeqCst), shadow);
                }
                return Some(shadow.clone());
            }
            Some(_) => {}
            None => {
                drop(map);
                return loose_remembered(address, len, end, any, counts);
            }
        }
    }
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose_remembered(address, len, end, any, counts);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        let big = cards() && (size >= card_limits().0 || card_all());
        // Renderer port 1 (`crate::port`, `VEXPORT_PORT_CONSTANTS=1`): the
        // title's 32-bit graphics heap in place, big or not.
        if let Some(placed) = crate::port::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        // GPU read-only, with `VEXPORT_TITLE_ONE_COPY`: in place through its committed section, no copy at all
        // (inplace/one_copy.rs says which; big ones only at 2).
        if let Some(placed) = crate::inplace::one_copy_for(key.0, len, false, big) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        // GPU read-only, with `VEXPORT_GPU_READ_ONLY_IN_BAR`: one buffer in card memory the CPU maps, no CPU side.
        if gpu_ro_bar_wanted(key.0, len, size)
            && let Some((buffer, data)) = ro_bar_for(size)
        {
            crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x} GPU read-only, mapped on the card (VEXPORT_GPU_READ_ONLY_IN_BAR)", key.0));
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "a GPU read-only buffer's host copy is in card memory the CPU maps"
            );
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
            shadow.ro_bar = true;
            let shadow = Arc::new(shadow);
            entry.shadow = Some(shadow.clone());
            drop(map);
            elide::made(&shadow);
            return Some(shadow);
        }
        // With `VEXPORT_CARD_FIRST`, a copy no CPU reads in card memory the CPU maps while the card has room.
        let one_sided = !cards() || size < card_limits().0;
        let unread = crate::memclass::card_first_shared_wanted(key.0, len, false, one_sided);
        let (buffer, data) = crate::pool::small::card_first_shared(host()?, size, unread)?;
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        // Write-combined, with `VEXPORT_WC_IN_BAR`: the card's side in card memory the CPU maps, if it can be.
        let (buffer, card) = match card_for(size, wants_bar(key.0, len)) {
            Some((on_card, bar)) => {
                crate::host::name(&on_card, || match bar {
                    Some(_) => format!("title buffer {:#x}+{len:#x} on the card, mapped (VEXPORT_WC_IN_BAR)", key.0),
                    None => format!("title buffer {:#x}+{len:#x} on the card", key.0),
                });
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    mapped = bar.is_some(),
                    "a buffer's host copy is in the card's memory"
                );
                if bar.is_some() {
                    crate::memclass::bar_made(size);
                }
                let card = Card {
                    staging: buffer,
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                touched: Default::default(),
                has_dirty: Default::default(),
                has_sent: Default::default(),
                fine: Mutex::default(),
                hashed: Default::default(),
                    size,
                    bar: bar.map(Bar::new),
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            note_carded(&shadow);
            shadow.elide_note_bounds();
            elide::watch(&shadow);
        }
        if shadow.in_bar() {
            note_barred(&shadow);
        }
        entry.shadow = Some(shadow.clone());
        // Copies of the same memory that are left out of the copy-back are not any more
        // (not under the lock: it looks at the tables).
        drop(map);
        elide::made(&shadow);
        return Some(shadow);
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VEXPORT_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VEXPORT_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VEXPORT_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VEXPORT_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// [`share`]: every window has a copy of its own, as before.
const SHARE_OFF: u8 = 0;
/// [`share`]: a window shares the copy of a larger one that begins where it
/// begins (the default).
const SHARE_START: u8 = 1;
/// [`share`]: also the copy of a larger one that begins lower.
const SHARE_HOLDER: u8 = 2;

/// How far below a window a larger one that holds it is looked for: the
/// windows of asks with a length reach past their cell only as far as the
/// ask does.
const SHARE_REACH: u64 = 64 << 20;

/// Whether a window of title memory outside buffers takes the copy of a
/// larger window that holds it instead of a copy of its own
/// (`VEXPORT_WINDOW_SHARE`). Measured in a gameplay log of 2026-11-30 on a
/// 32 GB PC that sat at 150-600 MB free, the title page-faulting 6,000 to
/// 16,000 times a frame: 5,668 MB of windows lay over 3,105 MB of title
/// memory; 2,090 MB of them in windows wholly inside a larger one, 807 MB
/// of those beginning where it begins (`VEXPORT_WINDOW_KB=1024`,
/// `VEXPORT_WINDOW_TAILS=1`). Every one of those bytes is the PC's memory,
/// and copied once for each window.
///
/// Why they were there, by the code: an ask by the range alone ([`find`]:
/// every descriptor's view of such memory, and the pass that brings a
/// slot's copy up to date) names its window by the ask and makes it,
/// whatever larger window holds it, because a slot must find the same copy
/// at every ask; views of the same memory whose ranges end in another MiB
/// then make windows that begin together. They stay while any slot shows
/// them and while asked for, which a slot of a ring is every frame:
/// [`let_go_idle`] waits for no slot and no list to hold a window and for
/// it to be idle 2 to 10 s. Draws ([`find_any`]) already take the longest
/// window that holds them, and asks without a length the longest tail;
/// what they leave behind is held by nobody for long and goes when idle.
///
/// `1` (the default): a name an ask by the range alone makes is given the
/// copy of a larger window that begins where it begins, if there is one;
/// and at the sweep before each submission a window that begins where a
/// larger one begins, that nothing holds (no list, no slot, as
/// [`let_go_idle`] asks) and that no ask without a length took, goes at
/// once and its name is given the larger one's copy. Every offset into the
/// copy is the same as in its own, so nothing that makes views of it,
/// brings it up to date, guards it or copies back what shaders wrote sees
/// a difference: they all take the one copy (`Shadow::gpu` counts from the
/// copy's own start). A name stays with the copy it was given until that
/// copy is let go ([`Windows::shared`]), so a slot and the pass that brings
/// it up to date never disagree.
/// `2`: also a larger window that begins lower. Every offset then counts
/// from the larger window's start: a view whose bytes begin off 16 bytes
/// may then be on or off its elements where it was not
/// (`descriptor/host.rs` `view_home`: such a view then gets a copy of its
/// own bytes, `exact`). A window a draw took is not let go for one
/// beginning lower (the draw's next ask would not find that one, and would
/// make it again).
/// `0`: every window its own copy, as before.
fn share() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| share_mode(std::env::var("VEXPORT_WINDOW_SHARE").ok().as_deref()))
}

/// [`share`] for a setting: `0` and `2` as they say, anything else `1`.
fn share_mode(setting: Option<&str>) -> u8 {
    match setting.map(str::trim) {
        Some("0") => SHARE_OFF,
        Some("2") => SHARE_HOLDER,
        _ => SHARE_START,
    }
}

/// Since the start: names given a larger window's copy when asked for, and
/// the bytes their own copies would have had; windows let go for a larger
/// one at the sweep, and their bytes ([`share`]).
static SHARE_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Since the start, the bytes of windows made inside a larger one, by the
/// ask that made them: by the range alone ([`find`]), by a draw
/// ([`find_any`]), without a length (a root view). For the memory line.
#[cfg(feature = "diagnostics")]
static MADE_INSIDE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Of `windows` (start, bytes), the one whose copy the window `(start,
/// len)` takes ([`share`]): the longest other that holds it, which begins
/// where it begins unless `lower`.
fn share_of(windows: impl Iterator<Item = (u64, u64)>, (start, len): (u64, u64), lower: bool) -> Option<(u64, u64)> {
    let others = windows.filter(|&(s, bytes)| (s, bytes) != (start, len) && bytes > len && (lower || s == start));
    holder(others, start, start + len)
}

/// For each of `windows` (start, bytes, whether its copy may be taken; in
/// order of start, then bytes, as the table has them), the window it would
/// be let go for at the sweep ([`let_go_for_larger`]): the longest that
/// begins where it begins, is longer and may be taken; or else, with
/// `lower`, the one reaching farthest of those that begin below it (the
/// longest of them where several reach as far), if it holds it.
fn holders_of(windows: &[(u64, u64, bool)], lower: bool) -> Vec<Option<usize>> {
    let n = windows.len();
    let mut out = vec![None; n];
    // Of the windows that begin before the group looked at and may be
    // taken: (end, index) of the one reaching farthest.
    let mut reach: Option<(u64, usize)> = None;
    let mut i = 0;
    while i < n {
        let start = windows[i].0;
        let mut j = i;
        while j < n && windows[j].0 == start {
            j += 1;
        }
        // Sorted by length within the group: the last that may be taken is
        // the longest.
        let longest = (i..j).rev().find(|&k| windows[k].2);
        for k in i..j {
            let end = start + windows[k].1;
            out[k] = longest.filter(|&l| windows[l].1 > windows[k].1);
            if out[k].is_none()
                && lower
                && let Some((reached, r)) = reach
                && reached >= end
            {
                out[k] = Some(r);
            }
        }
        if let Some(l) = longest {
            let end = start + windows[l].1;
            if reach.is_none_or(|(reached, _)| end > reached) {
                reach = Some((end, l));
            }
        }
        i = j;
    }
    out
}

/// The windows that go at the sweep ([`let_go_for_larger`]): those that may
/// (`free`) and have a holder ([`holders_of`]), each with the window its
/// name is given, past holders that go as well (a holder is always larger,
/// so the chain ends).
fn moves(holders: &[Option<usize>], free: &[bool]) -> Vec<(usize, usize)> {
    let goes = |i: usize| free[i] && holders[i].is_some();
    (0..holders.len())
        .filter(|&i| goes(i))
        .map(|i| {
            let mut to = holders[i].unwrap_or(i);
            while goes(to)
                && let Some(next) = holders[to]
            {
                to = next;
            }
            (i, to)
        })
        .collect()
}

/// For each of `windows` (start, bytes; in order of start, then length),
/// whether it lies wholly inside a larger one (as [`nesting`] counts them).
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn inside_larger(windows: &[(u64, u64)]) -> Vec<bool> {
    let mut out = vec![false; windows.len()];
    let mut before_end = 0;
    let mut i = 0;
    while i < windows.len() {
        let start = windows[i].0;
        let mut j = i;
        while j < windows.len() && windows[j].0 == start {
            j += 1;
        }
        let longest = start + windows[j - 1].1;
        for k in i..j {
            let end = start + windows[k].1;
            out[k] = end < longest || before_end >= end;
        }
        before_end = before_end.max(longest);
        i = j;
    }
    out
}

/// At the sweep ([`let_go_idle`], `map` held): the windows that lie in a
/// larger one whose copy they may share ([`share`]) and that nothing holds
/// go now, idle or not, and their names (and the names that stood for
/// them) are given the larger one's copy. Nothing holds them: no list not
/// yet reset, no pass over the heap, no submission comparing them, no
/// descriptor slot; no ask without a length took them (such an ask takes
/// the longest tail, which a name is not, and would make the window
/// again). Returns the copies let go, for [`crate::host::retire`].
fn let_go_for_larger(map: &mut Windows, lower: bool) -> Vec<Arc<Shadow>> {
    let names = names_of(&map.shared);
    let windows: Vec<(u64, u64, bool)> = map.own.iter().map(|(&(start, len), s)| (start, len, s.place.is_none())).collect();
    let holders = holders_of(&windows, lower);
    // (The cheap tests first: a slot is asked of the buffer last.)
    let free: Vec<bool> = map
        .own
        .values()
        .zip(&holders)
        .map(|(s, holder)| {
            holder.is_some_and(|h| windows[h].0 == s.start || !s.asked_any.load(Ordering::Relaxed))
                && s.place.is_none()
                && s.unsized_asks.load(Ordering::Relaxed) == 0
                // (One whose views move goes for the copy they move to:
                // [`move_slots`].)
                && s.forward.get().is_none()
                && held_by_table_alone(s, &names)
                && crate::host::references(&s.buffer) == 1
        })
        .collect();
    let moved = moves(&holders, &free);
    if moved.is_empty() {
        return Vec::new();
    }
    let mut gone = Vec::with_capacity(moved.len());
    for (from, to) in moved {
        let (from, to) = ((windows[from].0, windows[from].1), (windows[to].0, windows[to].1));
        let (Some(larger), Some(shadow)) = (map.own.get(&to).cloned(), map.own.remove(&from)) else {
            continue;
        };
        // A name that stands for another copy already keeps it.
        map.shared.entry(from).or_insert_with(|| larger.clone());
        for name in map.shared.values_mut() {
            if Arc::ptr_eq(name, &shadow) {
                *name = larger.clone();
            }
        }
        SHARE_STATS[2].fetch_add(1, Ordering::Relaxed);
        SHARE_STATS[3].fetch_add(shadow.len, Ordering::Relaxed);
        gone.push(shadow);
    }
    gone
}

/// Whether the slots that show a window lying in a larger one whose copy it
/// may share ([`share`]) are moved to the larger one's copy, so that the
/// window's own copy can go (`VEXPORT_WINDOW_SLOT_MOVE`; on unless `0`, and
/// only with [`share`] on: beginning where the larger begins, or with
/// `VEXPORT_WINDOW_SHARE=2` lower too).
///
/// Measured in a gameplay log of 2026-12-01 with [`share`] on: "the 4142 MB
/// of windows lie over 2589 MB of title memory; 1205 MB of them in windows
/// that lie wholly inside a larger one, 440 MB of those beginning where it
/// begins; since the start 735 asks took a larger window's copy (795 MB) and
/// 1521 windows held by nothing went for a larger one at once (1639 MB); ...
/// inside a larger one now: 1203 MB shown by slots, 0 MB held by lists, 0 MB
/// asked for without a length, 2 MB held by nothing". The PC sat at 400-900
/// MB free and the title's CPU frame stalled 150 ms to 3.3 s on page faults:
/// the 1.2 GB left are windows that a descriptor slot shows the whole time,
/// which [`let_go_for_larger`] cannot let go because the slot keeps their
/// buffer. Of them up to 440 MB begin where their larger window begins (the
/// default moves those), the rest lower (`VEXPORT_WINDOW_SHARE=2`).
///
/// A window W goes for the larger window L whose copy its name would be
/// given ([`holders_of`], as [`let_go_for_larger`] picks it, past moves under
/// way from L), in steps at the sweeps ([`move_slots`]), so that every slot
/// shows bytes as new as before and nothing the card may read is freed:
///
/// 1. From the sweep the move begins at, every refresh of W and every write
///    declared on it is one of L as well (`Shadow::forward`): every list
///    recorded from then on brings L's bytes of W's ranges up to date where
///    it brings W's.
/// 2. Once [`MOVE_FRAMES`] frames have begun since, and every submission
///    begun or queued then has finished, every list still to run was
///    recorded in step 1 (the title records and submits a list within a
///    frame or two; a list held longer than that and run later would read
///    L's bytes as the lists of step 1 last brought them up). From then on
///    a view of W is made on L instead (`descriptor/host.rs` `buffer_srv`,
///    `buffer_uav`, `constant_view`): when the title writes a slot again,
///    and when the pass over the heap's buffer views looks at a slot that
///    shows W (`HostHeap::move_to_larger`; a slot of a constant buffer view
///    it does not look at moves only when written again, and keeps W till
///    then). The view shows the same bytes: its
///    offset counts from L's start, and it is moved only where that changes
///    nothing of how it is made (W lies at a multiple of 256 bytes and of
///    the view's elements in L: always, where both begin together; else the
///    view stays on W, and so does W). The pass that brings it up to date
///    still finds W by the view's name, and brings L up to date with it
///    (step 1). The slot lets go of W's buffer as a slot does: after the
///    bury lag (`crate::host::retire_resource`).
/// 3. At the first sweep that finds no slot or list holding W's buffer, W
///    leaves the table and its names stand for L, as [`let_go_for_larger`]
///    gives them; W goes once nothing holds it (the lists that hold it are
///    reset, the heap pass looks at its slots again), with the bury lag.
///
/// Not moved: a window shaders were ever declared to write (its views and
/// the larger one's would then see each other's writes only by way of title
/// memory: views that move would stop seeing writes through views still on
/// it), one in place, one asked for without a length, one a draw took where
/// L begins lower ([`let_go_for_larger`] says why), one shaders may write
/// whose L they may not. A window some slot keeps showing (one the pass
/// does not look at and the title does not write again, a view not made the
/// same way on L) stays, its refreshes made twice, in both copies.
/// `0`: none of this; a slot keeps the window it shows, as before.
///
/// Off unless `VEXPORT_WINDOW_SLOT_MOVE=1` (2026-12-01). Measured on the title, the same save with nobody at the
/// controls: it did what it is for (windows inside a larger one that begins where they begin, 471 MB in session
/// play-1130-220331, 25 MB in play-1130-223312), but windows went on being made and moved: 5,067 began to move in
/// 5 minutes (5,939 MB), 78,512 slots moved, windows made inside a larger one by views 4,649 MB against 1,445 MB,
/// and the frame paid for it: the guards' waits 1.0 to 17.3 ms a frame, page faults 1,337 to 4,587 a frame, the
/// world's median 25.8 to 19.7 fps. Each move refreshes both copies for three frames and guards the larger copy's
/// memory again. Worth trying again only with what keeps the same windows from being made and moved over and
/// over.
fn slot_move() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| slot_move_mode(std::env::var("VEXPORT_WINDOW_SLOT_MOVE").ok().as_deref()))
}

/// [`slot_move`] for a setting: off unless given and not `0`.
fn slot_move_mode(setting: Option<&str>) -> bool {
    setting.map(str::trim).is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether [`slot_move`] is on (with [`share`]).
pub(crate) fn slot_moves_on() -> bool {
    share() != SHARE_OFF && slot_move()
}

/// [`slot_move`] step 2: frames that begin after a move began before the
/// submissions begun or queued then are waited for.
const MOVE_FRAMES: u64 = 3;

/// A window whose views move to a larger window's copy ([`slot_move`]).
struct Move {
    from: Arc<Shadow>,
    /// The copy they move to (`from.forward`).
    to: Arc<Shadow>,
    /// The frame the move began in.
    frame: u64,
    /// Once [`MOVE_FRAMES`] frames have begun since: the number of the last
    /// submission begun or queued then.
    after: Option<u64>,
}

/// [`slot_move`] step 2 for a move begun in frame `began` (with `after` as
/// [`Move::after`]), at frame `frame`, with `begun` the last submission
/// begun or queued and `finished` the last of which all before it finished:
/// the move's `after`, and whether its views may move now.
fn move_ready(began: u64, after: Option<u64>, frame: u64, begun: u64, finished: u64) -> (Option<u64>, bool) {
    let after = after.or_else(|| (frame >= began.saturating_add(MOVE_FRAMES)).then_some(begun));
    (after, after.is_some_and(|after| finished >= after))
}

/// Since the start ([`slot_move`]): windows whose views began to move, and
/// their bytes; slots the heap pass moved; views made on a larger window's
/// copy in a window's stead (those included); windows that went once no
/// slot showed them, and their bytes.
static MOVE_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A view was made on a larger window's copy in a window's stead
/// ([`slot_move`]); `by_pass`: the heap pass moved a slot so.
pub(crate) fn slot_moved(by_pass: bool) {
    MOVE_STATS[if by_pass { 2 } else { 3 }].fetch_add(1, Ordering::Relaxed);
}

/// The copy `to` stands as in the table: itself, or where it went if a move
/// of its own took it out ([`slot_move`] step 3).
fn standing(map: &Windows, mut to: Arc<Shadow>) -> Arc<Shadow> {
    loop {
        if map.own.get(&(to.start, to.len)).is_some_and(|s| Arc::ptr_eq(s, &to)) {
            return to;
        }
        match to.forward.get() {
            Some(next) => to = next.clone(),
            None => return to,
        }
    }
}

/// At the sweep ([`let_go_idle`], `map` held, after [`let_go_for_larger`]):
/// [`slot_move`]'s steps. Moves under way become ready (step 2) or end
/// (step 3); windows that a slot or a list holds and that lie in a larger
/// one they may share the copy of begin to move (step 1). Returns the
/// copies let go, for [`crate::host::retire`].
fn move_slots(map: &mut Windows, lower: bool) -> Vec<Arc<Shadow>> {
    let frame = crate::frame::current();
    let (started, finished) = crate::host::submissions();
    let begun = started + crate::queue::queued();
    let mut gone = Vec::new();
    let mut i = 0;
    while i < map.moving.len() {
        let m = &mut map.moving[i];
        if !m.from.forward_ready.load(Ordering::Relaxed) {
            // (Ready at this sweep: it ends at a later one at the soonest.)
            let (after, ready) = move_ready(m.frame, m.after, frame, begun, finished);
            m.after = after;
            if ready {
                m.from.forward_ready.store(true, Ordering::Release);
            }
            i += 1;
            continue;
        }
        // Still shown by a slot, or kept by a list (`LOOSE_CHANGED` was
        // counted up before this look: a view made on W meanwhile is made
        // again, `still_found`).
        if crate::host::references(&m.from.buffer) > 1 {
            i += 1;
            continue;
        }
        let m = map.moving.swap_remove(i);
        let key = (m.from.start, m.from.len);
        if map.own.get(&key).is_some_and(|s| Arc::ptr_eq(s, &m.from)) {
            map.own.remove(&key);
        }
        let to = standing(map, m.to);
        // A name that stands for another copy already keeps it.
        map.shared.entry(key).or_insert_with(|| to.clone());
        for name in map.shared.values_mut() {
            if Arc::ptr_eq(name, &m.from) {
                *name = to.clone();
            }
        }
        MOVE_STATS[4].fetch_add(1, Ordering::Relaxed);
        MOVE_STATS[5].fetch_add(m.from.len, Ordering::Relaxed);
        gone.push(m.from);
    }
    let windows: Vec<(u64, u64, bool)> = map.own.iter().map(|(&(start, len), s)| (start, len, s.place.is_none())).collect();
    let holders = holders_of(&windows, lower);
    // (The cheap tests first: the buffer is asked last.)
    let movable: Vec<bool> = map
        .own
        .values()
        .zip(&holders)
        .map(|(s, holder)| {
            holder.is_some_and(|h| windows[h].0 == s.start || !s.asked_any.load(Ordering::Relaxed))
                && s.window
                && s.place.is_none()
                && s.forward.get().is_none()
                && !s.written.load(Ordering::Relaxed)
                && s.unsized_asks.load(Ordering::Relaxed) == 0
                && crate::host::references(&s.buffer) > 1
        })
        .collect();
    let pairs = moves(&holders, &movable);
    if pairs.is_empty() {
        return gone;
    }
    let shadows: Vec<Arc<Shadow>> = map.own.values().cloned().collect();
    for (from, to) in pairs {
        let from = shadows[from].clone();
        // Past the moves under way from the larger one.
        let to = shadows[to].forwards().last().cloned().unwrap_or_else(|| shadows[to].clone());
        // Unordered access views move too: not to a copy shaders may not
        // write where they may write this one.
        let write = crate::descriptor::host::shaders_write;
        if (write(&from.buffer) && !write(&to.buffer)) || from.forward.set(to.clone()).is_err() {
            continue;
        }
        MOVE_STATS[0].fetch_add(1, Ordering::Relaxed);
        MOVE_STATS[1].fetch_add(from.len, Ordering::Relaxed);
        map.moving.push(Move { from, to, frame, after: None });
    }
    gone
}

/// [`slot_move`]: a number for the maker of a view to read before it asks for
/// a copy, and to compare after ([`still_found`]).
pub(crate) fn table_epoch() -> u64 {
    LOOSE_CHANGED.load(Ordering::SeqCst)
}

/// [`slot_move`]: whether `found`, the copy [`find`] gave for `[address,
/// address + len)` after `epoch` ([`table_epoch`]) was read, still stands
/// for it, now that the view made on it (or in its stead) holds its buffer.
/// `false`: the view is to be made again. The sweep counts [`LOOSE_CHANGED`]
/// up before it looks whether anything holds a window's buffer ([`move_slots`]
/// step 3), so a maker that took the buffer and then finds the count as it
/// was was seen holding it; one that finds it changed asks again, and is
/// given the copy the window's names stand for now.
pub(crate) fn still_found(epoch: u64, found: &Arc<Shadow>, address: u64, len: u64) -> bool {
    if !found.window || !slot_moves_on() {
        return true;
    }
    std::sync::atomic::fence(Ordering::SeqCst);
    table_epoch() == epoch || find(address, len).is_some_and(|again| Arc::ptr_eq(&again, found))
}

/// For the memory line, what [`slot_move`] did: since the start, windows
/// whose views began to move and their bytes, slots the heap pass moved,
/// views made on a larger window's copy in a window's stead, windows that
/// went once no slot showed them and their bytes; and the moves under way
/// now and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_moves() -> [u64; 8] {
    let mut out = [0u64; 8];
    for (i, n) in MOVE_STATS.iter().enumerate() {
        out[i] = n.load(Ordering::Relaxed);
    }
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    out[6] = loose.moving.len() as u64;
    out[7] = loose.moving.iter().map(|m| m.from.len).sum();
    out
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// For the memory line: of the windows alive, the bytes of those that lie
/// wholly inside a larger one, and of those, the bytes of those that begin
/// where a longer one begins ([`nesting`]). Asked for on 2026-12-01: the
/// windows held 4,200 MB over 2,502 MB of title memory (1.7 GB more than
/// once), and a window could share the buffer of a larger one it lies in.
/// One that begins where the larger begins has every offset in the buffer
/// as the larger has it, so nothing that makes views, copies or fetches of
/// a copy would need to know it shares: measured first, to know whether
/// that much of it is worth the change.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_nesting() -> [u64; 2] {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    nesting(loose.keys().copied())
}

/// For the memory line, what [`share`] did: names that stand for a larger
/// window's copy now and the bytes their own copies would have; since the
/// start, names given a larger window's copy when asked for and their
/// bytes, windows let go for a larger one at the sweep and their bytes; the
/// bytes of windows made inside a larger one since the start, by the ask
/// that made them (by the range alone, by a draw, without a length); and of
/// the windows inside a larger one now, the bytes of those a descriptor
/// slot shows, of the others those a list holds, of the others those asked
/// for without a length, and of the rest (held by nothing: they wait to be
/// idle).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_sharing() -> [u64; 13] {
    let mut out = [0u64; 13];
    for (i, n) in SHARE_STATS.iter().enumerate() {
        out[2 + i] = n.load(Ordering::Relaxed);
    }
    for (i, n) in MADE_INSIDE.iter().enumerate() {
        out[6 + i] = n.load(Ordering::Relaxed);
    }
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    out[0] = loose.shared.len() as u64;
    out[1] = loose.shared.keys().map(|&(_, bytes)| bytes).sum();
    let names = names_of(&loose.shared);
    let keys: Vec<(u64, u64)> = loose.keys().copied().collect();
    for (s, inside) in loose.values().zip(inside_larger(&keys)) {
        if !inside {
            continue;
        }
        let why = if crate::host::references(&s.buffer) > 1 {
            0
        } else if !held_by_table_alone(s, &names) {
            1
        } else if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            2
        } else {
            3
        };
        out[9 + why] += s.len;
    }
    out
}

/// See [`window_nesting`]: `windows` (start, bytes) in order of start, then
/// length.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn nesting(windows: impl Iterator<Item = (u64, u64)>) -> [u64; 2] {
    let windows: Vec<(u64, u64)> = windows.collect();
    let (mut inside, mut same_start) = (0, 0);
    // The farthest end of the windows that begin before the group looked at.
    let mut before_end = 0;
    let mut i = 0;
    while i < windows.len() {
        let start = windows[i].0;
        let mut j = i;
        while j < windows.len() && windows[j].0 == start {
            j += 1;
        }
        // Sorted by length within the group: the last is the longest.
        let longest = start + windows[j - 1].1;
        for &(_, bytes) in &windows[i..j] {
            let end = start + bytes;
            if end < longest {
                same_start += bytes;
                inside += bytes;
            } else if before_end >= end {
                inside += bytes;
            }
        }
        before_end = before_end.max(longest);
        i = j;
    }
    [inside, same_start]
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VEXPORT_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VEXPORT_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    let (staging, data) = host.shared_buffer(len)?;
    let on_card = if room && USED.fetch_add(len, Ordering::Relaxed) + len <= most {
        host.uav_buffer(len)
    } else {
        None
    };
    let buffer = match on_card {
        Some(buffer) => buffer,
        None => host.shared_buffer(len)?.0,
    };
    crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        has_dirty: Default::default(),
        has_sent: Default::default(),
        fine: Mutex::default(),
        hashed: Default::default(),
        size: len,
        bar: None,
    });
    let shadow = Arc::new(shadow);
    note_carded(&shadow);
    elide::made(&shadow);
    Some(shadow)
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<Windows> = std::sync::RwLock::new(Windows::new());

/// The windows of title memory outside buffers ([`LOOSE`]): each its own
/// copy, by (start, bytes), which is what the table derefs to and all that
/// counts, lets go or chooses among windows looks at; and the names of
/// windows that stand for the copy of a larger window holding them
/// ([`share`]), which only asks by the range alone look at.
struct Windows {
    own: BTreeMap<(u64, u64), Arc<Shadow>>,
    /// (start, bytes) of a window an ask by the range alone names, and the
    /// larger window's copy it was given. Looked at before `own`: once a
    /// descriptor slot shows the copy a name was given, every later ask of
    /// the name (and the pass that brings the slot's copy up to date) finds
    /// that copy, even if a window of the same name is made meanwhile by an
    /// ask that may take any window or gives no length. A name goes with
    /// the copy it stands for.
    shared: BTreeMap<(u64, u64), Arc<Shadow>>,
    /// The windows of `own` whose views are moving to a larger window's copy
    /// ([`slot_move`]), until they go.
    moving: Vec<Move>,
}

impl Windows {
    const fn new() -> Self {
        Windows {
            own: BTreeMap::new(),
            shared: BTreeMap::new(),
            moving: Vec::new(),
        }
    }
}

impl std::ops::Deref for Windows {
    type Target = BTreeMap<(u64, u64), Arc<Shadow>>;
    fn deref(&self) -> &Self::Target {
        &self.own
    }
}

impl std::ops::DerefMut for Windows {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.own
    }
}

/// How many names of [`Windows::shared`] stand for each copy, by the
/// copy's address: they hold it as the table does.
fn names_of(shared: &BTreeMap<(u64, u64), Arc<Shadow>>) -> std::collections::HashMap<usize, usize> {
    let mut names = std::collections::HashMap::new();
    for shadow in shared.values() {
        *names.entry(Arc::as_ptr(shadow) as usize).or_insert(0) += 1;
    }
    names
}

/// Whether only the table holds `shadow`: its own key and the names that
/// stand for it (`names`, [`names_of`]).
fn held_by_table_alone(shadow: &Arc<Shadow>, names: &std::collections::HashMap<usize, usize>) -> bool {
    Arc::strong_count(shadow) == 1 + names.get(&(Arc::as_ptr(shadow) as usize)).copied().unwrap_or(0)
}

/// An ask of `[address, end)` was answered with a window: it was used now,
/// and what was asked of it is noted.
fn note_ask(shadow: &Shadow, address: u64, end: u64, unsized_ask: bool) {
    // (Read first: the lines are shared by all recording threads.)
    let now = crate::host::moment();
    if shadow.used.load(Ordering::Relaxed) != now {
        shadow.used.store(now, Ordering::Relaxed);
    }
    if shadow.asked[0].load(Ordering::Relaxed) > address {
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
    }
    if shadow.asked[1].load(Ordering::Relaxed) < end {
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
    }
    if unsized_ask {
        shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
    }
}

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    // An ask by the range alone that gives a length (a descriptor's view):
    // the only kind that takes a name given a larger window's copy
    // ([`share`]), and the only kind given one.
    let by_name = !unsized_ask && !(any && fine());
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        note_ask(shadow, address, end, unsized_ask);
        if any && fine() && !unsized_ask && !shadow.asked_any.load(Ordering::Relaxed) {
            shadow.asked_any.store(true, Ordering::Relaxed);
        }
    };
    // An ask with a length whose window is not one run may have a window cut to the run it lies in, read where it
    // lies (`VEXPORT_TITLE_ONE_COPY_TRIM`, inplace/one_copy.rs `trim`): looked for when the whole window is not there.
    let trimmable = by_name && crate::inplace::one_copy_trim();
    // The window is there already (nearly always): readers share the lock.
    if !(unsized_ask && tails()) && !(any && fine() && !unsized_ask) {
        {
            let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
            let shared = if by_name { map.shared.get(&named) } else { None };
            if let Some(shadow) = shared.or_else(|| map.get(&named)) {
                note(shadow);
                return Some(shadow.clone());
            }
        }
        // (The views are looked at with no lock of the windows held.)
        if trimmable && let Some(cut) = crate::inplace::run_within(address, end, named.0, named.0 + named.1) {
            let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
            if let Some(shadow) = map.get(&cut) {
                note(shadow);
                return Some(shadow.clone());
            }
        }
    }
    // The two asks that choose among the windows there (a tail, a holder): looked for under the shared lock first,
    // as the others are above. Under the write lock every time they were most of the translating threads' time,
    // waiting for each other (profile of play-1203-212232: 2,732 of 3,168 samples in here in the lock's waits).
    if (unsized_ask && tails()) || (any && fine() && !unsized_ask) {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        let key = if unsized_ask && tails() { longest_tail(there, address, end) } else { holder(there, address, end) };
        if let Some(key) = key {
            let shared = if by_name { map.shared.get(&key) } else { None };
            if let Some(shadow) = shared.or_else(|| map.get(&key)) {
                note(shadow);
                return Some(shadow.clone());
            }
        }
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    let (start, len) = if unsized_ask && tails() {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    let shared = if by_name { map.shared.get(&(start, len)) } else { None };
    if let Some(shadow) = shared.or_else(|| map.get(&(start, len))) {
        note(shadow);
        return Some(shadow.clone());
    }
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::port::place_for(start, len, true)
        .or_else(|| crate::inplace::place_for(start, len, true))
        .or_else(|| crate::inplace::one_copy_for(start, len, true, false))
    {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        note(&shadow);
        map.insert((start, len), shadow.clone());
        drop(map);
        elide::made(&shadow);
        return Some(shadow);
    }
    // Not one run as a whole: the run the ask lies in, cut to the window, read where it lies. (The windows' lock is
    // held while the views are looked at, as `one_copy_for` above does.)
    if trimmable
        && (start, len) == named
        && let Some(cut) = crate::inplace::run_within(address, end, start, start + len)
        && cut != (start, len)
    {
        if let Some(shadow) = map.get(&cut) {
            note(shadow);
            return Some(shadow.clone());
        }
        if let Some(placed) = crate::inplace::one_copy_trimmed(cut.0, cut.1, len) {
            let shadow = Arc::new(Shadow::placed(placed, cut.0, cut.1, true));
            note(&shadow);
            map.insert(cut, shadow.clone());
            drop(map);
            elide::made(&shadow);
            return Some(shadow);
        }
    }
    // For the memory line: why windows lie in larger ones (made inside one,
    // by which kind of ask; counted before `share` takes any of them).
    #[cfg(feature = "diagnostics")]
    {
        let there = map.range((start.saturating_sub(SHARE_REACH), 0)..=(start, u64::MAX)).map(|(key, _)| *key);
        if holder(there, start, start + len).is_some() {
            let kind = if unsized_ask { 2 } else if by_name { 0 } else { 1 };
            MADE_INSIDE[kind].fetch_add(len, Ordering::Relaxed);
        }
    }
    // The copy of a larger window that holds it, instead of a copy of its
    // own ([`share`]): for an ask by the range alone, of a name nothing
    // stands under yet.
    let mode = share();
    if by_name && mode != SHARE_OFF {
        let lower = mode == SHARE_HOLDER;
        let from = if lower { (start.saturating_sub(SHARE_REACH), 0) } else { (start, len.saturating_add(1)) };
        let there = map.range(from..=(start, u64::MAX)).filter(|(_, s)| s.place.is_none()).map(|(key, _)| *key);
        if let Some(key) = share_of(there, (start, len), lower)
            && let Some(larger) = map.get(&key).cloned()
        {
            note(&larger);
            map.shared.insert((start, len), larger.clone());
            SHARE_STATS[0].fetch_add(1, Ordering::Relaxed);
            SHARE_STATS[1].fetch_add(len, Ordering::Relaxed);
            return Some(larger);
        }
    }
    // Wholly GPU read-only and inside a window made earlier: a buffer placed over that window's memory, no copy of
    // its own (`VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS`).
    if let Some(shadow) = ro_windows::alias_in(&map, start, len) {
        let shadow = Arc::new(shadow);
        note(&shadow);
        map.insert((start, len), shadow.clone());
        drop(map);
        elide::made(&shadow);
        return Some(shadow);
    }
    // A new window: its buffer is made with the lock let go. Made under it, every ask of the translating threads
    // waited while the driver placed the buffer and made it resident (profile of play-1203-214112: 2,733 of 3,232
    // samples of `loose` in the lock's waits behind it, 315 of them the making itself). Another thread may make the
    // same window meanwhile: the one in the table when the lock is taken again is the one used, and this one goes
    // (never seen by a list; its counts are given back as it drops).
    drop(map);
    // Wholly GPU read-only with no larger window to be placed over: one made for its whole cell first, and this one
    // placed over it, so the windows asked for in the cell later are too (`VEXPORT_GPU_READ_ONLY_WINDOW_CELLS`).
    if let Some((root_start, root_len)) = ro_windows::cell_root(start, len, WINDOW)
        && let Some(shadow) = cell_rooted(start, len, root_start, root_len, by_name)
    {
        note(&shadow);
        return Some(shadow);
    }
    let made = (|| -> Option<Shadow> {
        // One buffer in the card's memory, filled by the CPU through the bus.
        if let Some((buffer, data, heap)) = window_mapped_for(start, len) {
            crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(buffer, data, gpu, start, len);
            shadow.window = true;
            shadow.mapped = true;
            shadow.heap = heap.map(|heap| (heap, 0));
            window_made(1, len);
            return Some(shadow);
        }
        // In a block of shared buffers, which windows made later inside it may be placed over (`ro_windows`).
        // (With `VEXPORT_CARD_FIRST`, in card memory the CPU maps while the card has room: no CPU reads a window.)
        let card_first = crate::memclass::card_first_shared_wanted(start, len, true, true);
        let placed = if ro_windows::roots() {
            host().and_then(|h| crate::pool::small::card_first_shared_in_block(&h.device, len, card_first))
        } else {
            None
        };
        let (buffer, data, heap) = match placed {
            Some((buffer, data, heap, offset)) => (buffer, data, Some((heap, offset))),
            None => {
                let (buffer, data) = crate::pool::small::card_first_shared(host()?, len, card_first)?;
                (buffer, data, None)
            }
        };
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
        // With room for windows on the card (`window_card_most`): shaders get a
        // buffer there, and the one just made is the CPU's side.
        let (buffer, card) = match window_card_for(start, len) {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
                let card = Card {
                    staging: buffer,
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    touched: Default::default(),
                    has_dirty: Default::default(),
                    has_sent: Default::default(),
                    fine: Mutex::default(),
                    hashed: Default::default(),
                    size: len,
                    bar: None,
                };
                // (Counted where it was made: `window_card_for`.)
                (on_card, Some(card))
            }
            None => {
                window_made(2, len);
                (buffer, None)
            }
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "loose memory copied to the host"
        );
        // Made again after `VEXPORT_DROP_REBUILDABLE` let it go: counted (`crate::residency::drop`).
        crate::residency::drop::window_made(start, len);
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        // (Only a window of one side, whose buffer is the one placed: what windows inside it would be placed over.)
        shadow.heap = if card.is_none() { heap } else { None };
        shadow.card = card;
        Some(shadow)
    })()?;
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    let shared = if by_name { map.shared.get(&(start, len)) } else { None };
    if let Some(shadow) = shared.or_else(|| map.get(&(start, len))) {
        note(shadow);
        return Some(shadow.clone());
    }
    let shadow = Arc::new(made);
    if shadow.card.is_some() {
        note_carded(&shadow);
    }
    note(&shadow);
    map.insert((start, len), shadow.clone());
    drop(map);
    elide::made(&shadow);
    Some(shadow)
}

/// The window `[start, start + len)` placed over a window made for `[root_start, root_start + root_len)`, its cell
/// (`ro_windows::cell_root`): that one made first in card memory the CPU maps, in a heap of its own, and put in the
/// table (unless another thread put it there meanwhile). `None` where it cannot be (no such memory or room for it, or
/// the device refused the placement): the caller makes a window of its own, as before. Called with the table's lock
/// let go; `by_name` as in [`loose`].
fn cell_rooted(start: u64, len: u64, root_start: u64, root_len: u64, by_name: bool) -> Option<Arc<Shadow>> {
    let (buffer, data, heap) = window_mapped_for(root_start, root_len)?;
    crate::host::name(&buffer, || format!("title memory {root_start:#x}+{root_len:#x} mapped on the card, a cell"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut root = Shadow::new(buffer, data, gpu, root_start, root_len);
    root.window = true;
    // (Set before anything can drop it: its room is given back as it drops.)
    root.mapped = true;
    // Only a buffer in a heap of its own can be placed over.
    root.heap = Some((heap?, 0));
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    let shared = if by_name { map.shared.get(&(start, len)) } else { None };
    if let Some(shadow) = shared.or_else(|| map.get(&(start, len))) {
        return Some(shadow.clone());
    }
    let new_root = if map.get(&(root_start, root_len)).is_some() {
        None
    } else {
        let root = Arc::new(root);
        map.insert((root_start, root_len), root.clone());
        window_made(1, root_len);
        ro_windows::cell_made(root_len);
        Some(root)
    };
    let placed = ro_windows::alias_in(&map, start, len).map(Arc::new);
    if let Some(shadow) = &placed {
        map.insert((start, len), shadow.clone());
    }
    drop(map);
    if let Some(root) = &new_root {
        elide::made(root);
    }
    if let Some(shadow) = &placed {
        elide::made(shadow);
    }
    placed
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    // Leonida: the map's lock is held for the look alone. Since structured
    // views off 16 bytes come here too (hosts without raw twins,
    // `descriptor/host.rs` `off_elements`) a frame asks 3,500 times and
    // makes 270 copies, where it was one ask a frame; with a buffer made
    // and the idle ones looked for and let go under the lock at every one
    // of those, the eight threads that translate lists stood in line here
    // for 94 % of their waiting, and the title ran at 4 fps where it had
    // run at 14 (run p1, profile p1-prof).
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    let now = {
        let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
        let (tick, map) = &mut *guard;
        *tick += 1;
        let now = *tick;
        if let Some((shadow, used)) = map.get_mut(&(address, len)) {
            *used = now;
            shadow.used.store(crate::host::moment(), Ordering::Relaxed);
            return Some(shadow.clone());
        }
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately: looked for at one miss
        // in thirty-two, not at each.
        if map.len() >= MANY && now.is_multiple_of(32) {
            map.retain(|_, (shadow, used)| {
                let keep = Arc::strong_count(shadow) > 1
                    || crate::host::references(&shadow.buffer) > 1
                    || *used + LATELY > now;
                if !keep {
                    gone.push(shadow.clone());
                }
                keep
            });
        }
        now
    };
    // The buffers of those let go are kept for the next copies of their
    // width (the title's ring gives the same few sizes at new places every
    // frame): making a buffer and letting one go are a call into the kernel
    // each, and were most of what these threads ran.
    let width = len.next_multiple_of(256);
    let spare = {
        let mut spare = EXACT_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let mut kept: u64 = spare.iter().map(|(w, ..)| *w).sum();
        for shadow in gone.drain(..) {
            let w = shadow.width();
            if spare.len() < SPARE_MOST && kept + w <= spare_bytes() && shadow.place.is_none() {
                spare.push((w, shadow.buffer.clone(), shadow.data as usize));
                kept += w;
            }
        }
        spare.iter().position(|(w, ..)| *w == width).map(|i| spare.swap_remove(i))
    };
    let (buffer, data) = match spare {
        Some((_, buffer, data)) => (buffer, data as *mut u8),
        None => host()?.shared_buffer(width)?,
    };
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    // (Another thread may have made it meanwhile: its copy is the one.)
    if let Some((there, used)) = guard.1.get_mut(&(address, len)) {
        *used = now;
        return Some(there.clone());
    }
    guard.1.insert((address, len), (shadow.clone(), now));
    drop(guard);
    elide::made(&shadow);
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// Leonida: buffers of copies [`exact`] let go, with their widths and where
/// they are mapped, for its next copies of the same width.
static EXACT_SPARE: Mutex<Vec<(u64, ID3D12Resource, usize)>> = Mutex::new(Vec::new());
/// At most so many are kept (what comes after goes, as before).
const SPARE_MOST: usize = 1024;

/// And at most so many bytes of them, all widths together: the count alone let 1,024 buffers of up to 64 MiB each
/// (64 GiB) wait for a width that may not come back. `VEXPORT_EXACT_SPARE_MB` (default 256; 0 keeps none). The title's
/// ring views are small, so the few widths it reuses every frame fit well inside the default.
fn spare_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("VEXPORT_EXACT_SPARE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VEXPORT_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{
        MOVE_FRAMES, SHARE_HOLDER, SHARE_OFF, SHARE_START, WINDOW, cover, default_card_limits_mb, grid, holder,
        holders_of, inside_larger, longest_tail, move_ready, moves, nesting, resolve_card_limits, share_mode, share_of,
        slot_move_mode, tail_of, window_of,
    };

    const M: u64 = 1 << 20;

    /// `VEXPORT_WINDOW_SLOT_MOVE`: on unless `0`.
    #[test]
    fn slot_moves_are_off_unless_turned_on() {
        assert!(!slot_move_mode(None));
        assert!(!slot_move_mode(Some("")));
        assert!(slot_move_mode(Some("1")));
        assert!(slot_move_mode(Some("2")));
        assert!(!slot_move_mode(Some("0")));
        assert!(!slot_move_mode(Some(" 0 ")));
    }

    /// A move's views may move only once `MOVE_FRAMES` frames have begun
    /// since it began and every submission begun or queued then has
    /// finished; the submissions waited for are those of that moment, not
    /// of a later one.
    #[test]
    fn views_move_once_what_ran_before_the_move_has_finished() {
        let began = 100;
        // Too soon, whatever has finished.
        assert_eq!(move_ready(began, None, began, 50, 50), (None, false));
        assert_eq!(move_ready(began, None, began + MOVE_FRAMES - 1, 50, 50), (None, false));
        // The frames are there: wait for the submissions of now.
        assert_eq!(move_ready(began, None, began + MOVE_FRAMES, 60, 55), (Some(60), false));
        // Later sweeps wait for those, not for the newer ones.
        assert_eq!(move_ready(began, Some(60), began + 9, 90, 59), (Some(60), false));
        assert_eq!(move_ready(began, Some(60), began + 9, 90, 60), (Some(60), true));
        // Nothing running when the frames are there: at once.
        assert_eq!(move_ready(began, None, began + MOVE_FRAMES + 5, 70, 70), (Some(70), true));
        // (No overflow at the end of the frame count.)
        assert_eq!(move_ready(u64::MAX - 1, None, u64::MAX - 1, 1, 1), (None, false));
    }

    /// The windows whose views move are those that may and lie in a larger
    /// one, each going for the larger window its name would be given, past
    /// one that moves as well.
    #[test]
    fn windows_whose_slots_move_go_for_the_window_their_names_would_take() {
        // (0, 1 MiB) and (0, 2 MiB) in (0, 4 MiB); (1 MiB, 1 MiB) in
        // (1 MiB, 2 MiB); (8 MiB, 1 MiB) alone.
        let windows = [
            (0, M, true),
            (0, 2 * M, true),
            (0, 4 * M, true),
            (M, M, true),
            (M, 2 * M, true),
            (8 * M, M, true),
        ];
        let holders = holders_of(&windows, false);
        assert_eq!(holders, [Some(2), Some(2), None, Some(4), None, None]);
        // Every window a slot shows that may move.
        let movable = [true, true, true, true, true, true];
        assert_eq!(moves(&holders, &movable), [(0, 2), (1, 2), (3, 4)]);
        // (0, 2 MiB) written by shaders: not moved; the others as before.
        let movable = [true, false, true, true, true, true];
        assert_eq!(moves(&holders, &movable), [(0, 2), (3, 4)]);
        // With `lower`, (1 MiB, 1 MiB) takes the longer window of its start
        // first.
        assert_eq!(holders_of(&windows, true)[3], Some(4));
    }

    /// `VEXPORT_WINDOW_SHARE`: on (beginning where the larger begins)
    /// unless `0`; `2` takes larger windows that begin lower too.
    #[test]
    fn window_sharing_is_on_unless_turned_off() {
        assert_eq!(share_mode(None), SHARE_START);
        assert_eq!(share_mode(Some("1")), SHARE_START);
        assert_eq!(share_mode(Some(" 0 ")), SHARE_OFF);
        assert_eq!(share_mode(Some("2")), SHARE_HOLDER);
        assert_eq!(share_mode(Some("yes")), SHARE_START);
    }

    /// A name takes the longest larger window that holds it: beginning where
    /// it begins, or with `lower` anywhere below; never itself, never one
    /// that does not hold all of it, never one of the same size.
    #[test]
    fn a_window_takes_the_longest_larger_one_that_holds_it() {
        // A cell's 1 MiB window at its start, its 2 MiB and 4 MiB windows
        // beginning there too, a tail from 256 KiB, and a window from 3 MiB
        // reaching into the next cell.
        let windows = [(0, M), (0, 2 * M), (0, 4 * M), (M / 4, 4 * M - M / 4), (3 * M, 3 * M)];
        let all = || windows.into_iter();
        assert_eq!(share_of(all(), (0, M), false), Some((0, 4 * M)));
        assert_eq!(share_of(all(), (0, 2 * M), false), Some((0, 4 * M)));
        // The longest of its start: nothing to share.
        assert_eq!(share_of(all(), (0, 4 * M), false), None);
        assert_eq!(share_of(all(), (0, 4 * M), true), None);
        // A window in the middle shares only with `lower`.
        assert_eq!(share_of(all(), (M, M), false), None);
        assert_eq!(share_of(all(), (M, M), true), Some((0, 4 * M)));
        // Across the cell's end: only the window from 3 MiB holds it.
        assert_eq!(share_of(all(), (3 * M, 2 * M), false), Some((3 * M, 3 * M)));
        assert_eq!(share_of(all(), (2 * M, 2 * M), true), Some((0, 4 * M)));
        // Reaching past every window: held by none.
        assert_eq!(share_of(all(), (2 * M, 3 * M), true), None);
        // A window that is there already is not its own holder.
        assert_eq!(share_of([(5 * M, M)].into_iter(), (5 * M, M), true), None);
    }

    /// At the sweep: a window goes for the longest of its start that may be
    /// taken, or with `lower` for the one reaching farthest from below; a
    /// window in place (may not be taken) is passed over.
    #[test]
    fn the_sweep_finds_the_window_each_goes_for() {
        let windows = [
            (0, M, true),
            (0, 2 * M, true),
            (0, 4 * M, false), // in place: not taken
            (M, M, true),
            (M, 2 * M, true),
            (3 * M, M, true),
            (8 * M, M, true),
        ];
        let same = holders_of(&windows, false);
        assert_eq!(same, [Some(1), None, None, Some(4), None, None, None]);
        let lower = holders_of(&windows, true);
        // (1 MiB, 1 MiB) takes the longer window of its own start first;
        // (0, 2 MiB) reaches farthest of what may be taken below 1 MiB, short
        // of (1 MiB, 2 MiB)'s end; (1 MiB, 2 MiB) reaches 3 MiB, short of
        // (3 MiB, 1 MiB)'s end.
        assert_eq!(lower, [Some(1), None, None, Some(4), None, None, None]);
        let reaching = [(0, 4 * M, true), (M, M, true), (M, 3 * M, true), (2 * M, M, true), (5 * M, M, true)];
        assert_eq!(holders_of(&reaching, false), [None, Some(2), None, None, None]);
        assert_eq!(holders_of(&reaching, true), [None, Some(2), Some(0), Some(0), None]);
        // Of two that reach as far the longest is taken.
        let tie = [(0, 4 * M, true), (M, 3 * M, true), (2 * M, M, true)];
        assert_eq!(holders_of(&tie, true), [None, Some(0), Some(0)]);
        assert!(holders_of(&[], true).is_empty());
    }

    /// A window that goes is given the holder its own holder goes for, if
    /// that one goes too; one that may not go, or has no holder, stays.
    #[test]
    fn windows_go_for_a_holder_that_stays() {
        // 0 in 1 in 2; 3 in nothing.
        let holders = [Some(1), Some(2), None, None];
        assert_eq!(moves(&holders, &[true, true, true, true]), [(0, 2), (1, 2)]);
        assert_eq!(moves(&holders, &[true, false, false, false]), [(0, 1)]);
        assert_eq!(moves(&holders, &[false, true, false, false]), [(1, 2)]);
        assert!(moves(&holders, &[false; 4]).is_empty());
    }

    /// What the memory line counts inside a larger window, window by window,
    /// is what `nesting` sums.
    #[test]
    fn windows_inside_larger_ones_are_those_nesting_counts() {
        let windows = [(0, M), (0, 4 * M), (2 * M, M), (2 * M, 2 * M), (100 * M, M)];
        let inside = inside_larger(&windows);
        assert_eq!(inside, [true, false, true, true, false]);
        let bytes: u64 = windows.iter().zip(&inside).filter(|(_, i)| **i).map(|(w, _)| w.1).sum();
        assert_eq!(bytes, nesting(windows.into_iter())[0]);
        assert!(inside_larger(&[]).is_empty());
    }

    /// A name given a larger window's copy reads every byte at the same
    /// offset from the copy's start as its own copy would, when the two
    /// begin together; a view's offset counts from the copy it was given.
    #[test]
    fn a_shared_copy_keeps_offsets_from_its_own_start() {
        let (named, larger) = ((0x40_0000u64, M), (0x40_0000u64, 3 * M));
        let held = share_of([larger].into_iter(), named, false).unwrap();
        for address in [named.0, named.0 + 0x1234, named.0 + named.1 - 4] {
            assert_eq!(address - held.0, address - named.0);
            assert!(address < held.0 + held.1);
        }
    }

    /// `VEXPORT_CARD_RESERVE_BUDGETS` (after TaynanGT/Vice-Tay f3dfb5b): off, the texture queue
    /// keeps at most 1 GiB for buffers and nothing for windows, which stop at eight tenths of
    /// the card's budget; on, a buffer budget that is set and the windows' are kept in full
    /// and windows go to 97 hundredths.
    #[test]
    fn card_budgets_are_kept_in_full_only_when_asked() {
        use super::{remaining_card_room, reservation_limits, window_usage_limit};
        const MIB: u64 = 1 << 20;
        assert_eq!(reservation_limits(1536 * MIB, true, 1024 * MIB, false), (1024 * MIB, 0));
        assert_eq!(reservation_limits(1536 * MIB, true, 1024 * MIB, true), (1536 * MIB, 1024 * MIB));
        // (a default buffer budget keeps its cap; no windows asked for, none kept)
        assert_eq!(reservation_limits(2048 * MIB, false, 1024 * MIB, true), (1024 * MIB, 1024 * MIB));
        assert_eq!(reservation_limits(512 * MIB, false, 0, false), (512 * MIB, 0));
        assert_eq!(reservation_limits(512 * MIB, true, 0, true), (512 * MIB, 0));
        assert_eq!(window_usage_limit(1_099, false), 872);
        assert_eq!(window_usage_limit(1_099, true), 970);
        // what is left to keep: each part less what it has given out, never below nothing
        assert_eq!(remaining_card_room(1536 * MIB, 512 * MIB, 0, 1024 * MIB, 256 * MIB), 1792 * MIB);
        assert_eq!(remaining_card_room(512 * MIB, 256 * MIB, 1024 * MIB, 1024 * MIB, 256 * MIB), 768 * MIB);
        assert_eq!(remaining_card_room(1024 * MIB, 100 * MIB, 24 * MIB, 0, 4096 * MIB), 900 * MIB);
        assert_eq!(remaining_card_room(0, u64::MAX, 1, 0, 0), 0);
    }

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure) and <= 12 GiB keep the 12 GB baseline.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(11 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

/// The queue of the copies in the card's memory that changed
/// ([`card_queue`]).
#[cfg(test)]
mod card_queue_tests {
    use super::*;

    /// A copy stands in the queue once from its first change until its
    /// ranges are taken, which come joined and in order; a change after that
    /// puts it there again.
    #[test]
    fn a_changed_copy_is_queued_once_until_its_ranges_are_taken() {
        let mut bytes = vec![0u8; 1 << 12];
        // (No buffer behind it, and not among the copies a submission of
        // another test asks about: its address in the queue names none.)
        let copy = Shadow::unbacked(0x7000_0000, bytes.as_mut_ptr(), bytes.len() as u64, true);
        let touched = || copy.card.as_ref().unwrap().touched.load(Ordering::Acquire);
        assert!(!touched() && copy.card_queued() == 0);
        assert_eq!(copy.card_take(1, 0, true), []);
        // Another test's submission may empty the queue at any time (the
        // copy is not one it knows, so it leaves the copy as it is): the
        // copy was seen in it at least once, and never twice.
        let mut seen = 0;
        for round in 0..200usize {
            copy.card_changed(100, 120);
            copy.card_changed(10, 20);
            assert!(touched());
            let queued = copy.card_queued();
            assert!(queued <= 1, "queued {queued} times in round {round}");
            seen += queued;
            copy.card_changed(15, 30);
            copy.card_changed(round + 200, round + 201);
            assert!(copy.card_queued() <= 1);
            // As the walk over every copy takes them: the mark first.
            let ranges = copy.card_take(round as u64 + 2, 0, round % 2 == 0);
            assert_eq!(ranges, [(10, 30), (100, 120), (round + 200, round + 201)]);
            assert!(!touched());
            assert_eq!(copy.card_take(round as u64 + 2, 0, round % 2 == 1), []);
            // What is left of it in the queue is taken with nothing to send.
            CARD_QUEUE.lock().unwrap().retain(|&at| at != Arc::as_ptr(&copy) as usize);
        }
        assert!(seen > 0, "a changed copy never stood in the queue");
        // A copy with no card side is never queued.
        let plain = Shadow::unbacked(0x7100_0000, bytes.as_mut_ptr(), bytes.len() as u64, false);
        plain.card_changed(1, 2);
        assert_eq!(plain.card_queued(), 0);
        assert_eq!(plain.card_take(1, 0, true), []);
    }
}

/// Copies whose card side lies in card memory the CPU maps (`crate::policy::Strategy::WriteCombinedInBar`), with
/// plain memory for title memory, the CPU's side and the mapping (`host/wc_bar_tests.rs` has the card's).
#[cfg(test)]
mod bar_tests {
    use super::*;

    /// Runs are cut where pages marked as our own steps' begin and end, and nowhere else.
    #[test]
    fn runs_are_cut_at_pages_our_steps_wrote() {
        // A copy starting 0x100 into a page; pages 1 and 3 of it (from the page it starts in) marked.
        let start = 5 * PAGE + 0x100;
        let ours = [0b1010u64];
        let page = |n: usize| n * PAGE - 0x100;
        let runs = [(0, 16), (page(1) - 8, page(1) + 8), (page(1) + 100, page(4) + 4), (page(4) + 8, page(4) + 8)];
        let cut = cut_by_ours(start, &runs, &ours);
        assert_eq!(
            cut,
            [
                (0, 16, false),
                (page(1) - 8, page(1), false),
                (page(1), page(1) + 8, true),
                (page(1) + 100, page(2), true),
                (page(2), page(3), false),
                (page(3), page(4), true),
                (page(4), page(4) + 4, false),
            ]
        );
        // The parts hold every byte of the runs once.
        let bytes = |r: &[(usize, usize)]| r.iter().map(|r| r.1 - r.0).sum::<usize>();
        assert_eq!(cut.iter().map(|c| c.1 - c.0).sum::<usize>(), bytes(&runs));
        // Nothing marked: the runs as they are, those that touch joined.
        assert_eq!(cut_by_ours(start, &[(0, 8), (8, 16)], &[]), [(0, 16, false)]);
    }

    /// A refresh writes what it took straight into the card's side and notes it to be hashed again, not sent;
    /// what our own steps wrote, merges and sends again go up on the card, as before; the card's side is never
    /// read, and the CPU's side holds what the card's holds.
    #[test]
    fn a_refresh_writes_the_card_side_straight_and_the_rest_goes_up_on_the_card() {
        const LEN: usize = 4 * PAGE;
        let mut title = vec![0u8; LEN + PAGE];
        // (On a 64 KiB line, so that page n of the copy is page n of `ours`.)
        let start = (title.as_mut_ptr() as usize).next_multiple_of(PAGE);
        let (mut side, mut bar) = (vec![0u8; LEN], vec![0u8; LEN]);
        let copy = Shadow::with_bar(start as u64, LEN as u64, None, side.as_mut_ptr(), bar.as_mut_ptr());
        assert!(copy.in_bar());
        // SAFETY: inside `title`.
        let title_at = |at: usize| unsafe { &mut *((start + at) as *mut u8) };
        for at in 0..LEN {
            *title_at(at) = (at * 7 + at / 4093) as u8;
        }
        copy.refresh_whole_for_test(start, start + LEN);
        // SAFETY: inside `title`.
        let title_now = || unsafe { std::slice::from_raw_parts(start as *const u8, LEN) }.to_vec();
        assert!(side == title_now() && bar == title_now(), "both sides hold what was taken");
        assert_eq!(copy.take_for_test(1), (vec![(0, LEN)], Some(Vec::new())), "noted, nothing to send");

        // Page 1 is written by a step of ours (a title buffer copy done at preparing): from now on it goes up on
        // the card, the others straight.
        copy.bar_ours(start + PAGE + 100, 8);
        for at in 0..LEN {
            *title_at(at) = !*title_at(at);
        }
        bar.fill(0);
        copy.refresh_whole_for_test(start, start + LEN);
        assert!(side == title_now(), "the CPU's side takes everything");
        assert!(bar[..PAGE] == side[..PAGE] && bar[2 * PAGE..] == side[2 * PAGE..], "straight where the title's CPU wrote");
        assert!(bar[PAGE..2 * PAGE].iter().all(|&b| b == 0), "our step's page is not written straight");
        assert_eq!(copy.take_for_test(2), (vec![(0, LEN)], Some(vec![(PAGE, 2 * PAGE)])));

        // What our steps put in (`send_copied`), merges and sends again: up on the card only.
        bar.fill(0);
        copy.copy_as(start + 10, start + 20, false);
        copy.card_changed(3 * PAGE, 3 * PAGE + 4);
        copy.resend(2 * PAGE + 8, 2 * PAGE + 12);
        assert!(bar.iter().all(|&b| b == 0));
        assert_eq!(
            copy.take_for_test(3),
            (
                vec![(10, 20), (2 * PAGE + 8, 2 * PAGE + 12), (3 * PAGE, 3 * PAGE + 4)],
                Some(vec![(10, 20), (2 * PAGE + 8, 2 * PAGE + 12), (3 * PAGE, 3 * PAGE + 4)])
            )
        );
        // What a landing leaves out until it went up: the straight runs too.
        copy.refresh_whole_for_test(start + 2 * PAGE, start + 2 * PAGE + 64);
        let card = copy.card.as_ref().expect("made with one");
        assert_eq!(card.skip(0, LEN, 0), [(2 * PAGE, 2 * PAGE + 64)]);
        assert_eq!(copy.take_for_test(4), (vec![(2 * PAGE, 2 * PAGE + 64)], Some(Vec::new())));
        // A copy without such a side sends everything, as before.
        let plain = Shadow::unbacked(start as u64, side.as_mut_ptr(), LEN as u64, true);
        assert!(!plain.in_bar());
        plain.refresh_whole_for_test(start, start + 64);
        assert_eq!(plain.card_take_with(1, 0, false), (vec![(0, 64)], None));
        // (Kept alive past the copies, which are never let go.)
        drop((title, side, bar));
    }

    /// A step of ours found by address marks the pages of the copies whose card side the CPU maps that it wrote,
    /// and only those.
    #[test]
    fn our_steps_are_found_by_address() {
        const LEN: usize = 2 * PAGE;
        let mut title = vec![0u8; LEN + PAGE];
        let start = (title.as_mut_ptr() as usize).next_multiple_of(PAGE);
        let (mut side, mut bar) = (vec![0u8; LEN], vec![0u8; LEN]);
        let copy = Shadow::with_bar(start as u64, LEN as u64, None, side.as_mut_ptr(), bar.as_mut_ptr());
        note_barred(&copy);
        ours_wrote(start - 64, 32);
        ours_wrote(start + LEN, 32);
        let card = copy.card.as_ref().expect("made with one");
        let bar_of = card.bar.as_ref().expect("made with one");
        assert!(!bar_of.any_ours.load(Ordering::Acquire), "outside the copy");
        ours_wrote(start + PAGE - 4, 8);
        assert!(bar_of.any_ours.load(Ordering::Acquire));
        assert_eq!(bar_of.ours.lock().unwrap().as_slice(), [0b11]);
        BARRED.lock().unwrap().remove(&(copy.start, copy.id));
        drop((title, side, bar));
    }

    /// Room for card sides the CPU maps is counted and given back.
    #[test]
    fn room_in_card_memory_the_cpu_maps_is_counted() {
        let alive = AtomicU64::new(0);
        assert!(bar_room(&alive, 10, 25));
        assert!(bar_room(&alive, 10, 25));
        assert!(!bar_room(&alive, 10, 25));
        assert_eq!(alive.load(Ordering::Relaxed), 20);
        assert!(bar_room(&alive, 5, 25));
        assert!(bar_room(&AtomicU64::new(0), u64::MAX / 2, u64::MAX));
    }
}

/// The marks and plans of `VEXPORT_REFRESH_DIRTY` against what they replace.
/// (Ported from TaynanGT/Vice-Tay db28bb8, adapted: Vexport's names and pages
/// of 64 KiB.)
#[cfg(test)]
mod refresh_dirty_tests {
    use super::*;

    fn assert_copied_invariants(cp: &CopiedState, oracle: &[u64]) {
        assert_eq!(cp.pages, oracle);
        let expected_uncopied = oracle.iter().filter(|&&v| v == 0).count();
        assert_eq!(cp.uncopied, expected_uncopied);
        assert_eq!(cp.copied_count(), oracle.len() - expected_uncopied);
        for (i, &val) in oracle.iter().enumerate() {
            let bit = (cp.uncopied_bits[i / 64] >> (i % 64)) & 1;
            assert_eq!(bit == 1, val == 0, "bitmask mismatch at page {i}");
        }
        if let Some(&last_word) = cp.uncopied_bits.last() {
            let rem = oracle.len() % 64;
            if rem != 0 {
                assert_eq!(last_word >> rem, 0, "unused high bits must stay zero");
            }
        }
    }

    #[test]
    fn copied_pages_bitmask_matches_dense_oracle_across_word_boundaries() {
        for pages in [0usize, 1, 63, 64, 65, 127, 128, 129, 257] {
            let mut cp = CopiedState::new(pages);
            let mut oracle = vec![0u64; pages];
            assert_copied_invariants(&cp, &oracle);

            // Out-of-bounds set is a no-op.
            cp.set(pages, 42);
            cp.set(pages.saturating_add(100), 99);
            assert_copied_invariants(&cp, &oracle);

            for idx in 0..pages {
                if idx % 3 != 0 || idx % 64 == 0 || idx % 64 == 63 {
                    let seq = (idx as u64 % 7) + 1;
                    cp.set(idx, seq);
                    oracle[idx] = seq;
                }
            }
            assert_copied_invariants(&cp, &oracle);

            // Reset a subset back to 0 and update existing non-zero entries.
            for idx in (0..pages).step_by(11) {
                cp.set(idx, 0);
                oracle[idx] = 0;
            }
            for idx in (1..pages).step_by(13) {
                let seq = 100 + idx as u64;
                cp.set(idx, seq);
                oracle[idx] = seq;
            }
            assert_copied_invariants(&cp, &oracle);

            let probes: Vec<usize> = [0, 1, 2, 62, 63, 64, 65, 126, 127, 128, 129, pages.saturating_sub(1)]
                .into_iter()
                .filter(|&i| i < pages)
                .collect();
            for &lo in &probes {
                for &hi in &probes {
                    if lo > hi {
                        continue;
                    }
                    let expected_all = oracle[lo..=hi].iter().all(|&v| v != 0);
                    assert_eq!(cp.range_all_copied(lo, hi), expected_all, "pages={pages} {lo}..={hi}");
                    let expected_next = (lo..=hi).find(|&i| oracle[i] == 0);
                    assert_eq!(cp.next_uncopied(lo, hi), expected_next, "pages={pages} {lo}..={hi}");
                }
            }

            for idx in 0..pages {
                cp.set(idx, 500 + idx as u64);
                oracle[idx] = 500 + idx as u64;
            }
            assert_copied_invariants(&cp, &oracle);
            if pages > 0 {
                assert!(cp.range_all_copied(0, pages - 1));
                assert_eq!(cp.next_uncopied(0, pages - 1), None);
            }
        }
    }

    /// The dense walk `Shadow::copy_stale` makes without the switch.
    #[allow(clippy::too_many_arguments)]
    fn plan_stale_oracle(
        oracle: &mut [u64],
        base: usize,
        start: usize,
        end: usize,
        from: usize,
        to: usize,
        now: u64,
        ranged: u64,
        written: &[(usize, u64)],
    ) -> Plan {
        let (mut runs, mut again_at) = (Vec::new(), Vec::new());
        if from >= to {
            return (runs, again_at);
        }
        let mut run: Option<(usize, bool)> = None;
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = written.binary_search_by_key(&page, |&(p, _)| p).map_or(0, |i| written[i].1);
            let at = &mut oracle[page - base];
            let taken = (*at).max(ranged);
            if taken == 0 || write > taken {
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                }
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else if let Some((first, known)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
            }
        }
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        (runs, again_at)
    }

    #[test]
    fn plan_stale_matches_dense_oracle_with_ranged_and_partial_init() {
        const PAGES: usize = 160;
        let base = 0x400usize;
        let start = base * PAGE + 123;
        let end = (base + PAGES) * PAGE - 77;

        let mut oracle = vec![0u64; PAGES];
        let mut fast = CopiedState::new(PAGES);

        // Partial initialization spanning 64-page word boundaries.
        for idx in (0..PAGES).filter(|i| i % 3 != 0 || *i == 63 || *i == 64 || *i == 127 || *i == 128) {
            let seq = (idx as u64 % 5) + 1;
            oracle[idx] = seq;
            fast.set(idx, seq);
        }

        let written = [
            (base - 2, 99),
            (base + 1, 10),
            (base + 2, 10),
            (base + 63, 2),
            (base + 64, 12),
            (base + 65, 12),
            (base + 66, 12),
            (base + 127, 15),
            (base + 128, 1),
            (base + 159, 20),
            (base + PAGES + 5, 99),
        ];

        // Unaligned ranges, partial pages, `ranged == 0` and `ranged > 0`.
        let queries = [
            (start, start + 16, 0u64),
            (start, start + 16, 5u64),
            (start, (base + 4) * PAGE, 0u64),
            ((base + 62) * PAGE + 10, (base + 66) * PAGE - 10, 0u64),
            ((base + 62) * PAGE + 10, (base + 66) * PAGE - 10, 11u64),
            ((base + 62) * PAGE + 10, (base + 66) * PAGE - 10, 25u64),
            ((base + 126) * PAGE, (base + 130) * PAGE, 0u64),
            (start, end, 0u64),
            // Once fully initialized, the clean and dirty fast paths.
            (start, end, 0u64),
            (start, end, 50u64),
        ];

        for (step, &(from, to, ranged)) in queries.iter().enumerate() {
            let now = 30 + step as u64;
            let expected = plan_stale_oracle(&mut oracle, base, start, end, from, to, now, ranged, &written);
            let got = fast.plan_stale(base, start, end, from, to, now, ranged, &written);
            assert_eq!(got, expected, "step {step} [{from:#x}..{to:#x}) ranged={ranged}");
            assert_copied_invariants(&fast, &oracle);
        }
    }

    #[test]
    fn stale_pages_in_and_has_stale_in_match_dense_oracle() {
        const PAGES: usize = 140;
        let base = 0x200usize;
        let mut oracle = vec![0u64; PAGES];
        let mut fast = CopiedState::new(PAGES);
        for idx in (0..PAGES).filter(|i| i % 4 != 0) {
            let seq = (idx as u64 % 6) + 1;
            oracle[idx] = seq;
            fast.set(idx, seq);
        }
        let written = [
            (base - 3, 50),
            (base + 1, 10),
            (base + 63, 2),
            (base + 64, 10),
            (base + 127, 10),
            (base + 128, 1),
            (base + 139, 10),
            (base + PAGES + 2, 50),
        ];
        let at = |p: usize| p * PAGE;
        let ranges = [
            (at(base), at(base)),
            (at(base - 4), at(base)),
            (at(base + PAGES), at(base + PAGES + 4)),
            (at(base) + 17, at(base + 3) + 5),
            (at(base + 62), at(base + 67)),
            (at(base + 125), at(base + 131)),
            (at(base - 2), at(base + PAGES + 3)),
        ];
        for round in 0..2 {
            for &(a, e) in &ranges {
                let expected = stale_pages_in(base, &oracle, a, e, &written);
                assert_eq!(fast.stale_pages_in(base, a, e, &written), expected, "round {round} [{a:#x}..{e:#x})");
                assert_eq!(fast.has_stale_in(base, a, e, &written), !expected.is_empty(), "round {round} [{a:#x}..{e:#x})");
            }
            // Every page copied: the fast path.
            for idx in 0..PAGES {
                oracle[idx] = 5;
                fast.set(idx, 5);
            }
        }
    }

    /// A page listed twice in `written` (it comes with one entry for each
    /// page, but a caller that repeats one must not make a run twice).
    #[test]
    fn a_page_listed_twice_is_planned_once() {
        let (base, start, end) = (0x10usize, 0x10 * PAGE, 0x20 * PAGE);
        let mut cp = CopiedState::new(0x10);
        for i in 0..0x10 {
            cp.set(i, 1);
        }
        let written = [(0x12, 5), (0x12, 6), (0x13, 5)];
        let (runs, again) = cp.plan_stale(base, start, end, start, end, 9, 0, &written);
        assert_eq!(runs, [(0x12 * PAGE, 0x14 * PAGE, true)]);
        assert_eq!(again, [(0x12, 1), (0x13, 1)]);
    }

    #[test]
    fn card_marks_follow_dirty_and_sent() {
        let mut side = vec![0x11u8; PAGE];
        let shadow = Shadow::unbacked(0x6100_0000, side.as_mut_ptr(), side.len() as u64, true);
        let card = shadow.card.as_ref().expect("carded copy");
        assert!(!card.has_dirty.load(Ordering::Acquire) && !card.has_sent.load(Ordering::Acquire));
        assert!(shadow.card_dirty_now().is_empty());

        // An empty range marks nothing.
        shadow.card_changed(64, 64);
        assert!(!card.has_dirty.load(Ordering::Acquire));
        shadow.card_changed_runs([(16, 32), (32, 48), (128, 160)].into_iter());
        assert!(card.has_dirty.load(Ordering::Acquire));
        assert_eq!(shadow.card_dirty_now(), [(16, 48), (128, 160)]);

        // Taken: `dirty` goes down, and `sent` holds them when relayed.
        let taken = shadow.card_take(10, 0, false);
        assert_eq!(taken, [(16, 48), (128, 160)]);
        assert!(!card.has_dirty.load(Ordering::Acquire));
        assert_eq!(card.has_sent.load(Ordering::Acquire), relay());
        assert!(shadow.card_dirty_now().is_empty());
        CARD_QUEUE.lock().unwrap().retain(|&at| at != Arc::as_ptr(&shadow) as usize);

        // Sent up and pruned by a later send.
        shadow.card_changed(256, 320);
        assert_eq!(shadow.send_up(20, 0), [(256, 320)]);
        assert!(!card.has_dirty.load(Ordering::Acquire) && card.has_sent.load(Ordering::Acquire));
        assert!(shadow.send_up(21, 20).is_empty());
        assert!(!card.has_sent.load(Ordering::Acquire));

        shadow.card_changed(400, 464);
        assert_eq!(shadow.take_dirty(), [(400, 464)]);
        assert!(!card.has_dirty.load(Ordering::Acquire));
        CARD_QUEUE.lock().unwrap().retain(|&at| at != Arc::as_ptr(&shadow) as usize);
    }

    /// `Card::skip` with the marks is what it is with both locks taken, for
    /// every combination of a range not gone up and a range sent.
    #[test]
    fn skip_without_locks_is_skip_with_them() {
        let mut side = vec![0u8; PAGE];
        let shadow = Shadow::unbacked(0x6200_0000, side.as_mut_ptr(), side.len() as u64, true);
        let card = shadow.card.as_ref().expect("carded copy");
        for (with_dirty, with_sent) in [(false, false), (true, false), (false, true), (true, true)] {
            if with_sent {
                shadow.card_changed(128, 144);
                shadow.send_up(30, 0);
            }
            if with_dirty {
                shadow.card_changed(64, 80);
            }
            assert_eq!(card.has_dirty.load(Ordering::Acquire), with_dirty);
            assert_eq!(card.has_sent.load(Ordering::Acquire), with_sent);
            let mut expected = Vec::new();
            if with_dirty {
                expected.push((64, 80));
            }
            if with_sent {
                expected.push((128, 144));
            }
            // A fetch before the send, then one after it.
            assert_eq!(card.skip(0, 256, 25), expected, "dirty={with_dirty} sent={with_sent}");
            let after_send = card.skip(0, 256, 31);
            assert_eq!(after_send, if with_dirty { vec![(64, 80)] } else { Vec::new() });
            shadow.take_dirty();
            shadow.send_up(31, 30);
            assert!(!card.has_dirty.load(Ordering::Acquire) && !card.has_sent.load(Ordering::Acquire));
        }
        CARD_QUEUE.lock().unwrap().retain(|&at| at != Arc::as_ptr(&shadow) as usize);
    }

    #[test]
    fn word_runs_and_put_match_scalar_across_alignments_and_tails() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let lengths = [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 31, 32, 33, 35, 36, 63, 64, 65, 252, 255, 256, 257, 259, 260, 287, 288, 289, 511, 512,
            515, 4096, 4099,
        ];
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for &len in &lengths {
                let held_base: Vec<u8> = (0..len).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
                for pattern in 0..4 {
                    let mut title = held_base.clone();
                    match pattern {
                        0 => {}
                        1 => title.iter_mut().for_each(|b| *b ^= 0xFF),
                        2 => {
                            for &pos in &[0usize, 1, 2, 3, 4, 31, 32, 33, 255, 256, 257, len.saturating_sub(1)] {
                                if pos < len {
                                    title[pos] ^= 0x5A;
                                }
                            }
                        }
                        _ => {
                            let edits = ((next() as usize) % 24).min(len);
                            for _ in 0..edits {
                                let pos = (next() as usize) % len;
                                let span = [1usize, 2, 4, 12, 40][(next() as usize) % 5].min(len - pos);
                                title[pos..pos + span].iter_mut().for_each(|b| *b ^= 0x3C);
                            }
                        }
                    }

                    let expected = dword_runs(at, &held_base, &title, 0);
                    assert_eq!(word_runs(at, &title, &held_base), expected, "word_runs at={at:#x} len={len} pattern={pattern}");

                    let mut held_put = held_base.clone();
                    assert_eq!(word_runs_put(at, &title, &mut held_put), expected, "word_runs_put at={at:#x} len={len} pattern={pattern}");
                    assert_eq!(held_put, title, "word_runs_put bytes at={at:#x} len={len} pattern={pattern}");

                    let mut held_chunk = held_base.clone();
                    assert_eq!(take_chunk(at, &title, &mut held_chunk, false), expected);
                    assert_eq!(held_chunk, title);

                    let mut held_whole = held_base.clone();
                    let expected_whole = if len == 0 { Vec::new() } else { vec![(0, len)] };
                    assert_eq!(take_chunk(at, &title, &mut held_whole, true), expected_whole);
                    assert_eq!(held_whole, title);
                }
            }
        }
    }

    #[test]
    fn shadow_take_matches_scalar_oracle_across_alignments_and_pages() {
        let total = 2 * PAGE + 515;
        let mut title_mem: Vec<u8> = (0..total).map(|i| ((i * 29 + 7) & 0xff) as u8).collect();
        let initial_side = title_mem.clone();
        for &pos in &[1usize, 2, 19, 255, 256, 257, 4095, 4096, PAGE - 3, PAGE - 1, PAGE, PAGE + 3, PAGE + 300, 2 * PAGE + 514] {
            title_mem[pos] ^= 0x6B;
        }

        let start = title_mem.as_ptr() as usize;
        for &(from_off, to_off) in &[(0usize, total), (1, total - 2), (3, PAGE + 37), (PAGE - 5, PAGE + 261), (PAGE + 2, PAGE + 291)] {
            let mut side = initial_side.clone();
            let copy = Shadow::unbacked(start as u64, side.as_mut_ptr(), total as u64, true);
            copy.keep_stores();

            // `known`: only the dwords the title changed go in.
            let taken = copy.take(start + from_off, start + to_off, true);
            assert_eq!(taken, to_off - from_off);
            let got_dirty = joined(copy.take_dirty());

            // The scalar walk over the same chunks.
            let mut oracle_side = initial_side.clone();
            let mut oracle_dirty = Vec::new();
            let mut at = start + from_off;
            let to = start + to_off;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let off = at - start;
                for (a, len) in dword_runs(at, &oracle_side[off..off + n], &title_mem[off..off + n], 0) {
                    oracle_side[off + a..off + a + len].copy_from_slice(&title_mem[off + a..off + a + len]);
                    oracle_dirty.push((off + a, off + a + len));
                }
                at += n;
            }
            assert_eq!(side, oracle_side, "bytes [{from_off}..{to_off})");
            assert_eq!(got_dirty, joined(oracle_dirty), "dirty [{from_off}..{to_off})");

            // Not `known`, and no twin of the card side yet: all of it.
            let mut side_whole = vec![0u8; total];
            let copy_whole = Shadow::unbacked(start as u64, side_whole.as_mut_ptr(), total as u64, true);
            copy_whole.keep_stores();
            assert_eq!(copy_whole.take(start + from_off, start + to_off, false), to_off - from_off);
            assert_eq!(&side_whole[from_off..to_off], &title_mem[from_off..to_off]);
            assert_eq!(joined(copy_whole.take_dirty()), [(from_off, to_off)]);
        }
    }

    /// What a block kept open costs a refresh (`crate::watch::keep`, `Shadow::take_kept`): title memory read into
    /// the thread's page and compared with the CPU's side ([`word_runs_put`]), against the whole copy it replaces,
    /// per 64 KiB block; over 512 blocks (32 MiB each side, more than the caches hold) and over one block again and
    /// again (in the caches). Correct whatever the times; the times are printed. Run with
    /// `cargo test --release -p vexport-gpu compare_of_a_block_costs -- --ignored --nocapture`.
    ///
    /// On the machine of the 2026-12-01 runs (release): unchanged 3.2 us a block over 32 MiB (20 GB/s),
    /// 16 dwords changed 2.8 us, the whole copy 1.0 us; in the caches 1.3 against 0.6 us. (The whole copy also sends
    /// the 64 KiB up; a fault and a protection change cost ~14 + 4.7 us in gameplay.)
    #[test]
    #[ignore = "benchmark"]
    fn compare_of_a_block_costs() {
        const BLOCKS: usize = 512;
        let title: Vec<u8> = (0..BLOCKS * PAGE).map(|i| (i.wrapping_mul(31) >> 3) as u8).collect();
        let mut held = title.clone();
        let mut page = vec![0u8; PAGE];
        let time = |what: &str, rounds: usize, mut each: Box<dyn FnMut(usize) -> usize + '_>| {
            let began = std::time::Instant::now();
            let mut runs = 0;
            for round in 0..rounds {
                runs += each(round);
            }
            let us = began.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            println!("{what}: {us:.2} us a 64 KiB block ({:.1} GB/s of title memory), {runs} runs", PAGE as f64 / us / 1e3);
        };
        let base = title.as_ptr() as usize;
        // Unchanged, cold: what a kept block costs at an asking where the title wrote nothing.
        time("compare, unchanged, 32 MiB", BLOCKS, Box::new(|b| {
            crate::host::copy_mapped(page.as_mut_ptr(), title[b * PAGE..].as_ptr(), PAGE, false);
            word_runs_put(base + b * PAGE, &page, &mut held[b * PAGE..(b + 1) * PAGE]).len()
        }));
        // A few dwords changed in each: what a kept block costs where the title wrote some.
        for b in 0..BLOCKS {
            for k in 0..16 {
                held[b * PAGE + k * 4000] ^= 1;
            }
        }
        time("compare, 16 dwords changed, 32 MiB", BLOCKS, Box::new(|b| {
            crate::host::copy_mapped(page.as_mut_ptr(), title[b * PAGE..].as_ptr(), PAGE, false);
            word_runs_put(base + b * PAGE, &page, &mut held[b * PAGE..(b + 1) * PAGE]).len()
        }));
        assert_eq!(held, title, "the compare puts in what changed");
        // The whole copy it replaces (title memory into the CPU's side; the send is the card's).
        time("whole copy, 32 MiB", BLOCKS, Box::new(|b| {
            crate::host::copy_mapped(held[b * PAGE..].as_mut_ptr(), title[b * PAGE..].as_ptr(), PAGE, false);
            0
        }));
        // In the caches: one block again and again.
        time("compare, unchanged, one block", 4096, Box::new(|_| {
            crate::host::copy_mapped(page.as_mut_ptr(), title.as_ptr(), PAGE, false);
            word_runs_put(base, &page, &mut held[..PAGE]).len()
        }));
        time("whole copy, one block", 4096, Box::new(|_| {
            crate::host::copy_mapped(held.as_mut_ptr(), title.as_ptr(), PAGE, false);
            0
        }));
        assert_eq!(held, title);
    }
}

#[cfg(test)]
mod window_memory_tests {
    use super::Memory;
    use std::sync::Arc;

    #[test]
    fn an_answer_is_given_back_only_at_the_counts_it_was_made_at() {
        let mut memory = Memory::<u32>::new();
        let answer = Arc::new(7u32);
        assert!(memory.get(0x1000, 64, (1, 1)).is_none(), "an empty memory answers nothing");
        memory.put(0x1000, 64, (1, 1), &answer);
        assert_eq!(memory.get(0x1000, 64, (1, 1)).as_deref(), Some(&7));
        // Either table changed: the answer is of before.
        assert!(memory.get(0x1000, 64, (2, 1)).is_none());
        assert!(memory.get(0x1000, 64, (1, 2)).is_none());
        // Another ask is another answer, whatever shares its slot.
        assert!(memory.get(0x1000, 65, (1, 1)).is_none());
        assert!(memory.get(0x2000, 64, (1, 1)).is_none());
    }

    #[test]
    fn a_copy_nothing_holds_any_more_is_not_given_back() {
        let mut memory = Memory::<u32>::new();
        let answer = Arc::new(9u32);
        memory.put(0x4000_0000, 1, (3, 3), &answer);
        assert!(memory.get(0x4000_0000, 1, (3, 3)).is_some());
        drop(answer);
        assert!(memory.get(0x4000_0000, 1, (3, 3)).is_none(), "weakly held");
    }

    #[test]
    fn a_newer_ask_in_the_same_slot_replaces_the_older() {
        let mut memory = Memory::<u32>::new();
        let (a, b) = (Arc::new(1u32), Arc::new(2u32));
        memory.put(0x1000, 8, (1, 1), &a);
        memory.put(0x1000, 8, (2, 1), &b);
        assert!(memory.get(0x1000, 8, (1, 1)).is_none());
        assert_eq!(memory.get(0x1000, 8, (2, 1)).as_deref(), Some(&2));
    }
}

/// `VEXPORT_INPLACE_PAGE_POOL`: what is in place over view memory goes when the title maps other pages there.
#[cfg(test)]
mod pool_let_go_tests {
    use super::*;
    use windows_sys::Win32::System::Memory as mem;

    /// A window of a committed section's view, placed through the section as `crate::inplace::place_for` places it
    /// with the switch, is taken out of the windows when the runtime says the title mapped other pages over a part of
    /// it (`crate::title_memory_remapped`, as `xmem` calls it right after mapping, before the title's next
    /// submission), so the next ask makes it anew from the pages shown then; a window beside it stays.
    #[test]
    fn warp_a_view_in_place_is_let_go_when_the_title_maps_other_pages_there() {
        const K64: usize = 64 << 10;
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        // SAFETY (the whole test): the section and the view made here.
        unsafe {
            let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
            let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, 4 * K64 as u32, std::ptr::null());
            assert!(!handle.is_null());
            let section = handle as usize;
            let view = mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, 0, 4 * K64);
            assert!(!view.Value.is_null());
            let at = view.Value as usize;
            crate::inplace::title_memory_section(section, 4 * K64 as u64, true);
            crate::title_memory_remapped(at, 4 * K64);
            crate::inplace::title_memory_view(at, 4 * K64, section, 0);
            let placed_window = |start: usize, len: usize| {
                let placed = crate::inplace::place_in_pool(&device, section, (start - at) as u64, start as u64, len as u64)
                    .unwrap_or_else(|e| panic!("not placed: {e:?}"));
                // Counted as `place_for` counts it (the copy's drop takes it off again).
                crate::inplace::counted(true, len as u64);
                let shadow = Arc::new(Shadow::placed(placed, start as u64, len as u64, true));
                LOOSE.write().unwrap_or_else(|e| e.into_inner()).insert((start as u64, len as u64), shadow);
            };
            placed_window(at + 0x100, K64);
            placed_window(at + 3 * K64, K64 / 2);
            let there = |start: usize, len: usize| LOOSE.read().unwrap_or_else(|e| e.into_inner()).get(&(start as u64, len as u64)).is_some_and(|s| s.in_place());
            assert!(there(at + 0x100, K64) && there(at + 3 * K64, K64 / 2));
            // The title maps other pages over the second page (told as `xmem` tells it).
            crate::title_memory_remapped(at + K64, K64);
            assert!(!there(at + 0x100, K64), "the window over the remapped page is let go");
            assert!(there(at + 3 * K64, K64 / 2), "the window beside it stays");
            // Its section's pages are no longer one run there.
            assert_eq!(crate::inplace::cover(at + 0x100, K64), crate::inplace::Cover::None);
            // The title maps other pages over the whole view: the other goes too.
            crate::title_memory_remapped(at, 4 * K64);
            assert!(!there(at + 3 * K64, K64 / 2), "let go at the remap of its range");
            crate::inplace::title_memory_section_gone(section);
            mem::UnmapViewOfFile(view);
            windows_sys::Win32::Foundation::CloseHandle(handle);
        }
    }
}
