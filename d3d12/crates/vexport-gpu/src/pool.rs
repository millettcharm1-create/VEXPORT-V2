//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VEXPORT_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// The bytes of a block of staging buffers: 16 MiB, not the 64 MiB of the texture blocks.
const STAGING_BLOCK: u64 = 16 << 20;

/// The bytes of a block of staging buffers: [`STAGING_BLOCK`], or `VEXPORT_STAGING_BLOCK_MB` (whole MiB, 8 to 64;
/// `=64` as before), read once.
///
/// A texture keeps its staging piece for as long as its host copy lives (it is uploaded from again when the title
/// writes the texture), and a block goes back only once none of its pieces is held: in session play-1201-171722
/// (2026-12-01, a 31 GB PC, 237 MB free at the least, page faults 3,490 a frame at the median) the staging blocks
/// were 512 MB of the PC's memory for 54 MB of staging alive ("staging of textures: 145 alive 54 MB, 144 kept by
/// their texture"; "512 MB of their staging buffers"), and in play-1201-162450 320 MB for 58 MB. The small buffers'
/// blocks were the same, and 8 MiB blocks there gave about 1 GB of the PC's memory back (`small::block_bytes`).
/// A piece of more than half a block is a buffer of its own, let go with its texture.
fn staging_block() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| staging_block_of(std::env::var("VEXPORT_STAGING_BLOCK_MB").ok().as_deref()))
}

/// [`staging_block`] for a value of `VEXPORT_STAGING_BLOCK_MB`.
fn staging_block_of(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).map_or(STAGING_BLOCK, |mb| mb.clamp(8, 64) << 20)
}
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::pressured();
    let limit = spares(memory, crate::host::keep_freed() && !pressure);
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    // A full pool can become idle while another subsystem needs the VRAM.
    // A busy allocator observes the new limit on its next allocation or tick.
    if let Ok(mut pool) = TEXTURES.try_lock() {
        pool.reclaim(tick, limit, true);
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            limit
        };
        pool.reclaim(tick, staging_limit, true);
    }
    // Card first (`VEXPORT_CARD_FIRST`): its blocks are the card's, not the PC's, so the PC's pressure leaves them;
    // while the card is tight (or card first is off) none is kept empty, so they drain back as their pieces go.
    crate::residency::budget::card_first_observe(memory);
    let card_limit = card_first_spares(limit);
    if let Ok(mut pool) = STAGING_CARD.try_lock() {
        pool.reclaim(tick, card_limit, true);
    }
    small::room_card_first(tick, card_limit.min(small::KEPT));
    small::room(
        tick,
        if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            small::KEPT
        },
    );
}

pub(crate) mod small;

/// Empty blocks of card first's pools kept: `limit` while it is on and the card has room, else none.
fn card_first_spares(limit: usize) -> usize {
    card_first_spares_of(crate::residency::budget::card_first_on(), crate::residency::budget::card_first_tight(), limit)
}

fn card_first_spares_of(on: bool, tight: bool, limit: usize) -> usize {
    if on && !tight { limit } else { 0 }
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => SPARE_KEPT,
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VEXPORT_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VEXPORT_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch; and
/// their bytes and the longest of them, so that a block a piece cannot fit in
/// is passed over without looking at its ranges.
struct Ranges {
    at: BTreeMap<u64, u64>,
    bytes: u64,
    longest: u64,
}

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges { at: BTreeMap::from([(0, size)]), bytes: size, longest: size }
    }

    /// Whether `len` bytes may fit (they do when `len` and every range are
    /// multiples of the alignment asked for, as small buffers' are).
    fn may_fit(&self, len: u64) -> bool {
        self.longest >= len
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        if !self.may_fit(len) {
            return None;
        }
        let (start, size, at) = self.at.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })?;
        self.at.remove(&start);
        if at > start {
            self.at.insert(start, at - start);
        }
        if at + len < start + size {
            self.at.insert(at + len, start + size - at - len);
        }
        self.bytes -= len;
        if size == self.longest {
            self.longest = self.at.values().copied().max().unwrap_or(0);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &size)) = self.at.range(..start).next_back()
            && before + size == start
        {
            self.at.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.at.remove(&(start + len)) {
            len += size;
        }
        self.at.insert(start, len);
        self.longest = self.longest.max(len);
    }

    fn whole(&self, size: u64) -> bool {
        self.at.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    retry_growth_at: u64,
    /// The bytes of each of its blocks: [`BLOCK`], or the small buffers' own (`small::BLOCK_SMALL`).
    block: u64,
    /// Blocks let go since last asked (`small::let_go`).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    let_go: u64,
    /// Its place in [`BLOCK_BYTES`] and [`LET_GO_BYTES`] ([`Pool::counted`]); [`NOT_COUNTED`]: none (tests).
    id: usize,
    /// For a pool of card memory the CPU maps (`VEXPORT_CARD_FIRST`): its kind in `residency::budget`'s card-first
    /// counts ([`Pool::card_first`]); [`NOT_COUNTED`]: not such a pool.
    card: usize,
}

/// The pools whose blocks are counted for the memory line's rates (`crate::residency::budget`): blocks of
/// textures, of their staging buffers, of small upload and of small shared buffers.
pub(crate) const COUNTED_TEXTURES: usize = 0;
pub(crate) const COUNTED_STAGING: usize = 1;
pub(crate) const COUNTED_UPLOAD: usize = 2;
pub(crate) const COUNTED_SHARED: usize = 3;
const NOT_COUNTED: usize = usize::MAX;
/// Bytes of the blocks each counted pool has now, and of those it let go since the start.
pub(crate) static BLOCK_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) static LET_GO_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Pool::with_block(most, BLOCK)
    }

    /// Its blocks are `block` bytes from now on: only while it has none (a setting read after the pool was made).
    fn sized(&mut self, block: u64) {
        if self.blocks.iter().all(Option::is_none) && self.resting.is_empty() {
            self.block = block;
        }
    }

    /// A pool whose blocks are `block` bytes.
    const fn with_block(most: usize, block: u64) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            retry_growth_at: 0,
            block,
            let_go: 0,
            id: NOT_COUNTED,
            card: NOT_COUNTED,
        }
    }

    /// The same pool, its blocks counted at `id` of [`BLOCK_BYTES`] and [`LET_GO_BYTES`].
    const fn counted(mut self, id: usize) -> Pool<B> {
        self.id = id;
        self
    }

    /// The same pool, its blocks card memory the CPU maps made for card first, counted as `kind` there
    /// (`crate::residency::budget::card_first_made`), not with the PC's memory.
    const fn card_first(mut self, kind: usize) -> Pool<B> {
        self.card = kind;
        self
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { self.block } else { self.block / 2 } {
            return None;
        }
        self.rested(now);
        let mut found = None;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            if let Some(block) = block
                && ripe.is(block)
                && let Some(start) = block.free.take(len, align)
            {
                found = Some((i, start));
                break;
            }
        }
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        // A failed 64 MiB block must not trigger another driver call for each
        // small texture. Existing free ranges remain usable during backoff.
        let (i, start) = match found {
            Some(found) => found,
            None => {
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, ripe.started);
                (i, self.blocks[i].as_mut()?.free.take(len, align)?)
            }
        };
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(self.block)).count();
            if empty < ripe.ahead
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, ripe.started);
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block { memory, free: Ranges::new(self.block), used_to: 0, made, since: crate::host::now_ms() });
        if let Some(bytes) = BLOCK_BYTES.get(self.id) {
            bytes.fetch_add(self.block, Ordering::Relaxed);
        }
        if self.card != NOT_COUNTED {
            crate::residency::budget::card_first_made(self.card, self.block);
        }
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.give_at(piece, now + REST);
    }

    /// Gives `piece` back to be used again from `ready` (ms) on (a pool of
    /// pieces that waited for their submissions elsewhere, [`small`]: at
    /// once).
    fn give_at(&mut self, piece: Piece, ready: u64) {
        self.resting.push_back((ready, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(self.block);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if sweep || any || most < previous {
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(self.block)) {
                    spare += 1;
                    if spare > most {
                        *block = None;
                        self.let_go += 1;
                        if let (Some(bytes), Some(gone)) = (BLOCK_BYTES.get(self.id), LET_GO_BYTES.get(self.id)) {
                            bytes.fetch_sub(self.block, Ordering::Relaxed);
                            gone.fetch_add(self.block, Ordering::Relaxed);
                        }
                        if self.card != NOT_COUNTED {
                            crate::residency::budget::card_first_gone(self.card, self.block);
                        }
                    }
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    /// Bytes of its blocks that no piece lies in: those of empty blocks, and
    /// those free in blocks a piece lies in.
    #[cfg(any(test, feature = "diagnostics"))]
    fn unused(&self) -> [u64; 2] {
        self.blocks.iter().flatten().fold([0, 0], |[empty, between], b| {
            if b.free.whole(self.block) { [empty + b.free.bytes, between] } else { [empty, between + b.free.bytes] }
        })
    }
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT).counted(COUNTED_TEXTURES));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT).counted(COUNTED_STAGING));
/// Blocks of texture staging in card memory the CPU maps (`VEXPORT_CARD_FIRST`): looked in first while card first
/// is on. The CPU only writes staging (zeros for a piece used again, then the detiled texels, `texture.rs`
/// `Staging::detile`), and the card copies from it into the texture, from its own memory now.
static STAGING_CARD: Mutex<Pool<Upload>> =
    Mutex::new(Pool::new(STAGING_KEPT).card_first(crate::residency::budget::CARD_STAGING_BLOCKS));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    (lock(&TEXTURES).blocks() as u64 * BLOCK).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 2] {
    let staging = lock(&STAGING);
    [lock(&TEXTURES).blocks() as u64 * (BLOCK >> 20), staging.blocks() as u64 * (staging.block >> 20)]
}

/// Part of a block of mapped upload memory, back in its pool when dropped: [`STAGING`], or [`STAGING_CARD`] (`true`).
pub(crate) struct StagingPiece(Piece, bool);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(if self.1 { &STAGING_CARD } else { &STAGING }).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let block = staging_block();
    // Card first: a piece of a card block if one has room or the card's budget has room for a new one; else the
    // PC's, as before. (A new card block takes none of the PC's memory, so the PC's gates below do not ask.)
    if crate::residency::budget::card_first_on() {
        let mut pool = lock(&STAGING_CARD);
        pool.sized(block);
        if let Some((piece, memory, again)) = pool.take(bytes, 512, now(), || {
            if !crate::residency::budget::card_first_room(block) {
                return None;
            }
            let (buffer, data) = host.mapped_card_buffer(block, false)?;
            crate::host::name(&buffer, || "staging of textures (a block in card memory the CPU maps, VEXPORT_CARD_FIRST)".into());
            Some(Upload(buffer, data))
        }) {
            drop(pool);
            return Some(handed(StagingPiece(piece, true), memory, piece, bytes, again));
        }
    }
    let mut pool = lock(&STAGING);
    pool.sized(block);
    let (piece, memory, again) = pool.take(bytes, 512, now(), || {
        // Only gate speculative bindless prefetch on staging-pool growth
        // headroom; table-bound textures and decoration bakes are sampled
        // immediately and would otherwise read uninitialized/reused VRAM.
        let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
        if speculative && !crate::residency::allow_staging_growth(false) {
            return None;
        }
        // Under pressure with `VEXPORT_PC_BUDGET`, at most so many new bytes a second for those (pieces of the
        // blocks made already are still taken above): the texture is asked for again later.
        if speculative && !crate::residency::budget::admit_staging_growth(block) {
            return None;
        }
        let (buffer, data) = host.upload_buffer(block)?;
        crate::host::name(&buffer, || "staging of textures (a block)".into());
        Some(Upload(buffer, data))
    })?;
    drop(pool);
    Some(handed(StagingPiece(piece, false), memory, piece, bytes, again))
}

/// [`staging`]'s answer for `piece` of a block's `memory`: zeros where it was used before.
fn handed(owned: StagingPiece, memory: Upload, piece: Piece, bytes: u64, again: bool) -> (StagingPiece, ID3D12Resource, u64, *mut u8) {
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    (owned, memory.0, piece.start, data)
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
            lock(&TEXTURES).give(gone.piece, now());
        }
        left
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    note_unseen(&mut unseen, raw, begun, crate::host::submissions().1);
}

/// Texture `raw` was made with `begun` submissions begun, of which all up to
/// `finished` have run.
fn note_unseen(unseen: &mut std::collections::HashMap<usize, u64>, raw: usize, begun: u64, finished: u64) {
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// The submissions begun when texture `raw` was made, if one of them may
/// still run now that all up to `finished` have.
fn unseen_begun(unseen: &std::collections::HashMap<usize, u64>, raw: usize, finished: u64) -> Option<u64> {
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
pub(crate) fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index ([`crate::descriptor::host::show_new_later`]).
/// Every device loss with the pool in the report (runs n08, n11, n15,
/// steps-ab2, start-3 and the user's play-1125-2107) was a page fault at the
/// first byte of a texture made that very millisecond, its title slot
/// changed "at once" while lists sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen_begun(&unseen, raw, finished)
}

/// Makes `texture` give `piece` back when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most): 64 KiB each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again) = lock(&TEXTURES).take_ripe(info.SizeInBytes, info.Alignment.max(1), now(), Ripe::now(), || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, "no block of texture memory");
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        {
            tracing::warn!(error = %e, "a block of texture memory is not resident");
            return None;
        }
        #[cfg(feature = "diagnostics")]
        if let Some(h) = &heap {
            crate::census::block(h, "blocks of textures");
        }
        heap
    })?;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(&made, piece);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::census::placed(&made, "textures in blocks");
                crate::book::made(&made, || "a texture in a block".into());
                crate::book::block(&heap, &made, piece.start, BLOCK);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(&TEXTURES).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(&TEXTURES).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    /// A block's free bytes and longest free range stay those of its ranges
    /// whatever is taken and given back, and a piece longer than the longest
    /// range is refused without a look at them.
    #[test]
    fn free_bytes_and_longest_range_follow_the_ranges() {
        const SIZE: u64 = 256 * 65536;
        let mut r = Ranges::new(SIZE);
        let mut taken: Vec<(u64, u64)> = Vec::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..5000 {
            if next() % 3 != 0 || taken.is_empty() {
                let len = 65536 * (1 + next() % 24);
                let fits = r.at.values().any(|&size| size >= len);
                assert_eq!(r.may_fit(len), fits);
                match r.take(len, 65536) {
                    Some(at) => taken.push((at, len)),
                    None => assert!(!fits),
                }
            } else {
                let (at, len) = taken.swap_remove((next() % taken.len() as u64) as usize);
                r.give(at, len);
            }
            assert_eq!(r.bytes, r.at.values().sum::<u64>());
            assert_eq!(r.longest, r.at.values().copied().max().unwrap_or(0));
            assert_eq!(r.bytes + taken.iter().map(|t| t.1).sum::<u64>(), SIZE);
        }
    }

    /// What no piece lies in is told apart: whole empty blocks, and free
    /// bytes between pieces; an empty block let go past those kept is
    /// counted once.
    #[test]
    fn staging_blocks_are_16_mib_unless_asked() {
        use super::staging_block_of;
        const M: u64 = 1 << 20;
        assert_eq!(staging_block_of(None), 16 * M);
        assert_eq!(staging_block_of(Some("64")), 64 * M);
        assert_eq!(staging_block_of(Some(" 32 ")), 32 * M);
        assert_eq!(staging_block_of(Some("2")), 8 * M);
        assert_eq!(staging_block_of(Some("1000")), 64 * M);
        assert_eq!(staging_block_of(Some("x")), 16 * M);
    }

    /// A pool takes a block size given before its first block, not after.
    #[test]
    fn a_pool_is_sized_only_while_it_has_no_block() {
        let mut pool: Pool<u64> = Pool::new(STAGING_KEPT);
        pool.sized(16 << 20);
        // Pieces of more than half a 16 MiB block are not pooled.
        assert!(pool.take(9 << 20, 512, 0, || Some(1)).is_none());
        let (piece, _, _) = pool.take(8 << 20, 512, 0, || Some(1)).unwrap();
        assert_eq!(pool.blocks(), 1);
        pool.sized(64 << 20);
        assert!(pool.take(9 << 20, 512, 0, || Some(2)).is_none());
        pool.give(piece, 0);
    }

    #[test]
    fn unused_bytes_and_blocks_let_go_are_counted() {
        const B: u64 = 16 * 65536;
        let mut pool: Pool<u32> = Pool::with_block(1, B);
        let make = || Some(0);
        // Block 0 full but for 4 x 64 KiB: 5 more go in a block 1.
        let first: Vec<Piece> = (0..12).map(|_| pool.take(65536, 65536, 0, make).unwrap().0).collect();
        let a = pool.take(5 * 65536, 65536, 0, make).unwrap().0;
        assert_eq!((a.block, pool.blocks()), (1, 2));
        assert_eq!(pool.unused(), [0, 4 * 65536 + 11 * 65536]);
        // The first block empties: kept (one is), then the second empties
        // too, past the one kept: let go.
        for p in first {
            pool.give_at(p, 0);
        }
        pool.rested(0);
        assert_eq!(pool.unused(), [B, 11 * 65536]);
        assert_eq!(pool.let_go, 0);
        pool.give_at(a, 0);
        pool.reclaim(0, 1, true);
        assert_eq!((pool.blocks(), pool.unused()), (1, [B, 0]));
        assert_eq!(std::mem::take(&mut pool.let_go), 1);
    }

    /// Card first's empty blocks stay only while it is on and the card is not tight: else they go at the sweep.
    #[test]
    fn card_first_blocks_drain_while_the_card_is_tight() {
        assert_eq!(card_first_spares_of(true, false, SPARE_KEPT), SPARE_KEPT);
        assert_eq!(card_first_spares_of(true, true, SPARE_KEPT), 0);
        assert_eq!(card_first_spares_of(false, false, SPARE_KEPT), 0);
        // A card pool's blocks are counted as card first's, not the PC's.
        let mut pool: Pool<u32> = Pool::with_block(1, 1 << 20).card_first(crate::residency::budget::CARD_STAGING_BLOCKS);
        let (piece, _, _) = pool.take(4096, 512, 0, || Some(1)).unwrap();
        pool.give_at(piece, 0);
        pool.reclaim(0, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || { calls.set(calls.get() + 1); None };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// A texture made while submissions begun before it may still run is
    /// told with how many were begun then, until they have all run; one made
    /// with none in flight is not, and a pointer that comes again is the new
    /// texture's.
    #[test]
    fn a_texture_made_under_running_submissions_is_told_until_they_ran() {
        let mut unseen = std::collections::HashMap::new();
        // Made with 7 begun and 4 finished: 5, 6 and 7 may still run.
        note_unseen(&mut unseen, 0x1000, 7, 4);
        assert_eq!(unseen_begun(&unseen, 0x1000, 4), Some(7));
        assert_eq!(unseen_begun(&unseen, 0x1000, 6), Some(7));
        assert_eq!(unseen_begun(&unseen, 0x1000, 7), None);
        assert_eq!(unseen_begun(&unseen, 0x2000, 4), None);
        // Made with nothing in flight: at once.
        note_unseen(&mut unseen, 0x2000, 7, 7);
        assert_eq!(unseen_begun(&unseen, 0x2000, 7), None);
        // The first is forgotten once its submissions ran (the next texture
        // made says so), and its pointer may be another texture's.
        assert!(!unseen.contains_key(&0x1000));
        note_unseen(&mut unseen, 0x1000, 9, 8);
        assert_eq!(unseen_begun(&unseen, 0x1000, 8), Some(9));
        assert_eq!(unseen.len(), 1);
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }
}
