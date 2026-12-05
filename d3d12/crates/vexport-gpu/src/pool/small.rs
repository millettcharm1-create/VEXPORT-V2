//! Small upload and shared buffers placed in blocks made once
//! (`VEXPORT_SMALL_BUFFER_POOL`), after trustno1-coder/VIctory-NVIDIA 95509b9
//! (GPL-3.0), which cut upload and shared buffers of up to 4 MiB from pooled
//! 64 MiB heaps.
//!
//! [`crate::host::Host::upload_buffer`] and
//! [`crate::host::Host::shared_buffer`] each made a committed resource: an
//! allocation, `MakeResident` and a mapping, and for a shared one a wait until
//! the card has the new memory ([`crate::host::mapped`]), on the thread that
//! asked (the title's threads that translate its lists, the submitting lane).
//! One of up to [`MOST`] bytes is now a placed resource in a 64 MiB heap of
//! the same kind ([`super::BLOCK`]), made resident and waited for once; the
//! buffer is one placement and one mapping (`Map` of a placed buffer in a
//! mapped heap gives its place in the heap's mapping, valid until the buffer
//! goes). It starts in the state a buffer of its own started in.
//!
//! A buffer's piece comes back when the device destroys the buffer (an object
//! of ours that the buffer holds says so, as for textures in blocks) and only
//! once every submission begun or queued by then has run, and [`crate::host`]'s
//! lag after it: the piece goes through [`crate::host::retire`] as an object
//! would. Nothing is given back from inside the device's release: the piece
//! waits in [`Small::back`] for the pool's next use. A piece used before is
//! zeroed by the CPU before it is handed out again (a buffer of its own is
//! zeros, and callers count on that). Empty blocks kept: [`KEPT`], one while
//! memory is pressured, none when commit is critical ([`super::room`]). What
//! the blocks hold beyond their buffers, and the size of a block:
//! [`block_bytes`].

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

#[cfg(feature = "diagnostics")]
use super::lock;
use super::{Piece, Pool, now};

/// Buffers in the upload heap (write-combined for the CPU).
pub(crate) const UPLOAD: usize = 0;
/// Buffers in the PC's memory that the CPU maps write-back and shaders write.
pub(crate) const SHARED: usize = 1;

/// The largest buffer placed in a block.
pub(crate) const MOST: u64 = 4 << 20;
/// The bytes of a block of small buffers: 8 MiB, not the 64 MiB of the texture pool's blocks. A block goes back
/// only once none of its pieces is held, and a few long-lived buffers spread over many blocks held them all: in
/// session play-1130-165459 the shared buffers' blocks took 2,368 to 2,880 MB of the PC's memory while their buffers
/// held 953 to 1,125 MB (2,571 MB at the world's loading, given back later but not the blocks), with the PC under
/// memory pressure in 428 of 492 looks. Smaller blocks empty sooner and go back. A buffer is still at most
/// [`MOST`], half a block (see [`block_bytes`] for why 8 MiB, not 16).
pub(crate) const BLOCK_SMALL: u64 = 8 << 20;
/// Empty blocks of each kind kept while there is room.
pub(crate) const KEPT: usize = 2;
/// Where buffers lie in a block: whole 64 KiB, as a buffer of its own takes.
const ALIGN: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;

/// Whether small buffers are placed in blocks (on by default;
/// `VEXPORT_SMALL_BUFFER_POOL=0`: each is its own, as before; `VEXPORT_AB`
/// can name it). Walking, A/B of 4 s phases in three runs of 46 pairs: the
/// frame -1.5 ms (+-1.1, means and medians) of 80 to 84, the list threads'
/// time making buffers 238 -> 14.5 ms a second; standing -0.66 (+-0.48) of
/// 70; private memory and commit no different (2026-11-28, RTX 4060 Ti).
pub(crate) fn on() -> bool {
    crate::toggled!("VEXPORT_SMALL_BUFFER_POOL")
}

/// The bytes of a block of small buffers: [`BLOCK_SMALL`], or
/// `VEXPORT_SMALL_BUFFER_BLOCK_MB` (whole MiB from 8, a buffer being at most
/// half a block, to 64), read once.
///
/// What the blocks hold beyond their buffers: a gameplay log on a 32 GB PC with
/// 250-600 MB free and the title page-faulting 6,000 to 16,000 times a frame
/// read "4032 MB of shared buffers (3062 MB held)", about 1 GB of the PC's
/// memory in blocks that no buffer held; an earlier session 3,632 MB of blocks
/// for 1,975 MB held. Empty blocks are not it (those past [`KEPT`] go at once,
/// [`Pool::reclaim`]), nor pieces resting in the pool (they come back free).
/// It is pieces between pieces: a block goes back only once all its buffers
/// have, and buffers that outlive a load hold the blocks it filled; and pieces
/// of buffers gone that wait for the submissions that may read them
/// ([`retired`]). The memory line tells these apart (`let_go`, `memory`).
///
/// Where a buffer goes does not change it. Over synthetic runs (buffers of 64
/// KiB to 4 MiB, a quarter of them long-lived; steady, or a load of which half
/// then goes, 2026-11-30) the fullest block first left 4-8 points more of the
/// blocks unused than the first with room (14-16 % steady, 46-52 % after the
/// load), and size classes, large buffers from the top, or sparing blocks
/// little used changed it by a point or two. Smaller blocks do: 8 MiB ones left
/// 7-45 % less unused after the load over five size mixes
/// (`tests::smaller_blocks_go_back_sooner_after_a_load` keeps one), for twice
/// the blocks made (one more `CreateHeap`, `MakeResident` and wait for each 8
/// MB the pool grows); but with most bytes in buffers of 1 to 4 MiB, as much or
/// more unused while nothing goes (two 3 MiB buffers in a block leave 2 MiB).
/// Measured on the title (2026-12-01, the same save, nobody at the controls): with 16 MiB blocks the shared
/// buffers' blocks held 3,792 MB for 2,198 MB of buffers, 1,577 MB free between them (session play-1130-215652);
/// with 8 MiB, 2,096 MB for 1,556 MB, 530 MB between them, and 8 blocks let go in one line's time
/// (play-1130-220331): about 1 GB less of the PC's memory, the world's median 25.1 to 28.6 fps and the page faults
/// a frame halved, with nothing waiting for the card in either. So 8 MiB is the default; `=16` for before.
fn block_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| block_bytes_of(std::env::var("VEXPORT_SMALL_BUFFER_BLOCK_MB").ok().as_deref()))
}

/// [`block_bytes`] for a value of `VEXPORT_SMALL_BUFFER_BLOCK_MB`.
fn block_bytes_of(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).map_or(BLOCK_SMALL, |mb| mb.clamp(2 * (MOST >> 20), 64) << 20)
}

/// The bytes a buffer of `size` takes in a block, if it is placed in one.
fn piece_len(size: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(ALIGN);
    (len <= MOST).then_some(len)
}

/// The blocks of one kind of buffer.
pub(crate) struct Small {
    kind: usize,
    /// Its blocks are card memory the CPU maps (`VEXPORT_CARD_FIRST`, [`card_first_shared`]), not the PC's.
    card: bool,
    pool: Mutex<Pool<ID3D12Heap>>,
    /// Pieces whose buffers went and whose submissions have run, put back in
    /// [`Small::pool`] at its next use.
    back: Mutex<Vec<Piece>>,
    /// Bytes of the pieces buffers hold now.
    held: AtomicU64,
    /// Bytes of the pieces whose buffers went and that wait for the
    /// submissions that may read them ([`retired`]): neither held nor free.
    waiting: AtomicU64,
}

impl Small {
    const fn new(kind: usize) -> Small {
        Small {
            kind,
            card: false,
            pool: Mutex::new(Pool::with_block(KEPT, BLOCK_SMALL).counted(if kind == UPLOAD {
                super::COUNTED_UPLOAD
            } else {
                super::COUNTED_SHARED
            })),
            back: Mutex::new(Vec::new()),
            held: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
        }
    }

    /// The same kind in blocks of card memory the CPU maps, counted with card first's, not the PC's memory.
    const fn card_first(kind: usize) -> Small {
        use crate::residency::budget::{CARD_SHARED_BLOCKS, CARD_UPLOAD_BLOCKS};
        Small {
            kind,
            card: true,
            pool: Mutex::new(Pool::with_block(KEPT, BLOCK_SMALL).card_first(if kind == UPLOAD {
                CARD_UPLOAD_BLOCKS
            } else {
                CARD_SHARED_BLOCKS
            })),
            back: Mutex::new(Vec::new()),
            held: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
        }
    }

    /// The pool, with the pieces that came back free again.
    fn pool(&self) -> std::sync::MutexGuard<'_, Pool<ID3D12Heap>> {
        let back = std::mem::take(&mut *self.back.lock().unwrap_or_else(|e| e.into_inner()));
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        // (The same for the whole run: set before its first block.)
        pool.block = block_bytes();
        for piece in back {
            pool.give_at(piece, 0);
        }
        pool
    }
}

static SMALL: [Small; 2] = [Small::new(UPLOAD), Small::new(SHARED)];
/// Card first's (`VEXPORT_CARD_FIRST`): upload buffers, looked in first by [`buffer`] while it is on (upload memory
/// is write-combined for the CPU either way), and shared buffers that no CPU reads ([`card_first_shared`]).
static SMALL_CARD: [Small; 2] = [Small::card_first(UPLOAD), Small::card_first(SHARED)];
/// Shared buffers over [`MOST`] made by [`card_first_shared`] in card memory the CPU maps: only its `held`, the bytes
/// alive, is used (no pool, no blocks).
static OWN_CARD: Small = Small::card_first(SHARED);

/// A buffer's piece on its way back: in its pool's [`Small::back`] when
/// dropped.
struct Back {
    small: &'static Small,
    piece: Piece,
}

impl Drop for Back {
    fn drop(&mut self) {
        self.small.back.lock().unwrap_or_else(|e| e.into_inner()).push(self.piece);
    }
}

/// A [`Back`] counted in its pool's [`Small::waiting`] until it is dropped.
struct Waiting(Back);

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.small.waiting.fetch_sub(self.0.piece.len, Ordering::Relaxed);
    }
}

/// What a buffer's token does when the buffer goes: its piece waits for the
/// submissions that may still read it ([`crate::host::retire`]).
fn retired(small: &'static Small, piece: Piece) {
    small.waiting.fetch_add(piece.len, Ordering::Relaxed);
    crate::host::retire(Waiting(Back { small, piece }));
}

/// The object a placed buffer holds: when the device releases it, the buffer
/// is gone.
#[repr(C)]
struct Token {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    small: &'static Small,
    piece: Piece,
    gone: fn(&'static Small, Piece),
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static TOKEN: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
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
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Token>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    // (The device may call this on any thread, under its own locks: no lock
    // of the pool is taken here.)
    unsafe {
        let left = (*this.cast::<Token>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Token>());
            gone.small.held.fetch_sub(gone.piece.len, Ordering::Relaxed);
            (gone.gone)(gone.small, gone.piece);
        }
        left
    }
}

/// Makes `buffer` call `gone` with its piece when the device destroys it.
/// `false`: it cannot, and the piece stays taken.
fn give_back_with(buffer: &ID3D12Resource, small: &'static Small, piece: Piece, gone: fn(&'static Small, Piece)) -> bool {
    const KEY: GUID = GUID::from_u128(0x2d7c9b4e_8f13_4a6d_b05e_91c3a7e46f28);
    let made = Box::into_raw(Box::new(Token { methods: &TOKEN.0, references: AtomicU32::new(1), small, piece, gone }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the buffer takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if buffer.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: nothing is reused under a buffer that may be
            // alive.
            std::mem::forget(object);
            return false;
        }
    }
    true
}

/// The heap properties of a kind's blocks: those of its buffers of their own.
fn properties(kind: usize, card: bool) -> D3D12_HEAP_PROPERTIES {
    if card {
        // Card first: the card's own memory, which the CPU maps write-combined through the BAR.
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() }
    } else if kind == UPLOAD {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }
    } else {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    }
}

/// A block of `kind`, resident and mapped for the card; none while the PC's
/// commit is critical (buffers of their own take 64 KiB each, a block 64 MiB).
///
/// A card first block (`card`) is made only while the card's budget has room for it
/// (`crate::residency::budget::card_first_room`); it takes none of the PC's commit, so that is not asked.
fn block(device: &ID3D12Device, kind: usize, card: bool) -> Option<ID3D12Heap> {
    if card {
        if !crate::residency::budget::card_first_room(block_bytes()) {
            return None;
        }
    } else if crate::residency::critical_commit() {
        return None;
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: block_bytes(),
        Properties: properties(kind, card),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, kind, "no block of small buffers");
        return None;
    }
    let heap = heap?;
    if let Err(e) = crate::host::resident(device, &heap).and_then(|()| crate::host::mapped(device)) {
        tracing::warn!(error = %e, kind, "a block of small buffers is not resident");
        return None;
    }
    #[cfg(feature = "diagnostics")]
    crate::census::block(
        &heap,
        match (kind == UPLOAD, card) {
            (true, false) => "blocks of upload buffers",
            (false, false) => "blocks of shared buffers",
            (true, true) => "blocks of upload buffers in card memory the CPU maps (VEXPORT_CARD_FIRST)",
            (false, true) => "blocks of shared buffers in card memory the CPU maps (VEXPORT_CARD_FIRST)",
        },
    );
    Some(heap)
}

/// A buffer of `size` bytes of `kind` placed in a block of `small`, mapped,
/// all zeros, and its piece; `gone` is called with the piece when the device
/// destroys the buffer. `None`: too big, or the host refused.
#[cfg_attr(feature = "diagnostics", track_caller)]
fn place(device: &ID3D12Device, small: &'static Small, size: u64, gone: fn(&'static Small, Piece)) -> Option<(ID3D12Resource, *mut u8, Piece)> {
    place_in(device, small, size, gone).map(|(buffer, data, piece, _)| (buffer, data, piece))
}

/// [`place`], with the block the buffer lies in.
#[cfg_attr(feature = "diagnostics", track_caller)]
fn place_in(
    device: &ID3D12Device,
    small: &'static Small,
    size: u64,
    gone: fn(&'static Small, Piece),
) -> Option<(ID3D12Resource, *mut u8, Piece, ID3D12Heap)> {
    let len = piece_len(size)?;
    let (kind, card) = (small.kind, small.card);
    let (piece, heap, again) = small.pool().take(len, ALIGN, now(), || block(device, kind, card))?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if kind == UPLOAD { D3D12_RESOURCE_FLAG_NONE } else { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS },
        ..Default::default()
    };
    // (In card memory the CPU maps, common, as `Host::mapped_card_buffer`'s: a buffer is promoted from it at its use.)
    let state = if kind == UPLOAD && !card { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
    let mut made: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: the piece is no one else's; the heap lives while a piece of it
    // is taken (and the buffer holds it too).
    let result = unsafe {
        device.CreatePlacedResource(&heap, piece.start, &desc, state, None, &mut made).and_then(|()| {
            made.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&mut data))
        })
    };
    let buffer = match (result, made) {
        (Ok(()), Some(buffer)) if !data.is_null() => buffer,
        (result, made) => {
            if let Err(e) = result {
                tracing::warn!(error = %e, kind, size, "no small buffer placed in a block");
            }
            // Never seen by the card: free at once (the buffer, if any, goes
            // first, without a token).
            drop(made);
            small.pool().give_at(piece, 0);
            return None;
        }
    };
    if !give_back_with(&buffer, small, piece, gone) {
        return None;
    }
    small.held.fetch_add(piece.len, Ordering::Relaxed);
    let data = data.cast::<u8>();
    if again {
        // SAFETY: the mapping holds the buffer's bytes, which are ours alone.
        unsafe { std::ptr::write_bytes(data, 0, size as usize) };
    }
    #[cfg(feature = "diagnostics")]
    {
        let what = if kind == UPLOAD { "upload buffers in blocks" } else { "shared buffers in blocks" };
        crate::census::placed_at(&buffer, what, std::panic::Location::caller());
        crate::book::made(&buffer, || if kind == UPLOAD { "an upload buffer in a block" } else { "a shared buffer in a block" }.into());
    }
    Some((buffer, data, piece, heap))
}

/// A buffer of `size` bytes of `kind` ([`UPLOAD`], [`SHARED`]) placed in a
/// block, mapped and all zeros, if small buffers are pooled ([`on`]) and it
/// is small enough; `None`: the caller makes one of its own.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn buffer(device: &ID3D12Device, kind: usize, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !on() || piece_len(size).is_none() {
        return None;
    }
    // Card first: an upload buffer in card memory the CPU maps while the card has room. Upload memory is
    // write-combined for the CPU already, so what is written and how does not change; the card reads it from its
    // own memory. (A shared buffer only by `card_first_shared`, whose caller knows that no CPU reads it.)
    if kind == UPLOAD
        && crate::residency::budget::card_first_on()
        && let Some((buffer, data, _)) = place(device, &SMALL_CARD[UPLOAD], size, retired)
    {
        return Some((buffer, data));
    }
    place(device, &SMALL[kind], size, retired).map(|(buffer, data, _)| (buffer, data))
}

/// A shared buffer of `size` bytes for a host copy: with card first (`VEXPORT_CARD_FIRST`) and `cpu_never_reads`
/// (`crate::memclass::card_first_shared_wanted`), in card memory the CPU maps while the card's budget has room (a
/// block of card first's for up to [`MOST`], one of its own past that); else the PC's, as
/// `Host::shared_buffer` makes it. Mapped, all zeros, shaders may write it, as either.
///
/// Only for memory no CPU reads: the CPU reads such memory across the bus, uncached, a few bytes at a time.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn card_first_shared(host: &crate::host::Host, size: u64, cpu_never_reads: bool) -> Option<(ID3D12Resource, *mut u8)> {
    if cpu_never_reads && crate::residency::budget::card_first_on() {
        if piece_len(size).is_some() {
            if on()
                && let Some((buffer, data, _)) = place(&host.device, &SMALL_CARD[SHARED], size, retired)
            {
                return Some((buffer, data));
            }
        } else if crate::residency::budget::card_first_room(size)
            && let Some((buffer, data)) = host.mapped_card_buffer(size, true)
            && !data.is_null()
        {
            // Counted while it lives: the token says when the device destroys it.
            let piece = Piece { block: usize::MAX, start: 0, len: size };
            if give_back_with(&buffer, &OWN_CARD, piece, own_card_gone) {
                OWN_CARD.held.fetch_add(size, Ordering::Relaxed);
                crate::residency::budget::card_first_made(crate::residency::budget::CARD_SHARED_OWN, size);
            }
            crate::host::name(&buffer, || "a shared buffer in card memory the CPU maps (VEXPORT_CARD_FIRST)".into());
            return Some((buffer, data));
        }
    }
    host.shared_buffer(size)
}

/// A shared buffer of its own that [`card_first_shared`] made is gone.
fn own_card_gone(_: &'static Small, piece: Piece) {
    crate::residency::budget::card_first_gone(crate::residency::budget::CARD_SHARED_OWN, piece.len);
}

/// [`room`] for card first's blocks: free what came back, let go of empty blocks past `limit` (none while the card
/// is tight or card first is off, `super::room`).
pub(crate) fn room_card_first(tick: u64, limit: usize) {
    room_of(&SMALL_CARD, tick, limit);
}

/// A shared buffer ([`SHARED`]) as [`buffer`] makes one, with the block it lies in and its offset there: for a
/// window of title memory that later windows inside it may be placed over (`crate::shadow`'s
/// `VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS`). Such a buffer placed over the piece takes no piece of its own: the piece is
/// this buffer's, given back when it goes, so whoever places one over it keeps this buffer while that one lives.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn shared_in_block(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, *mut u8, ID3D12Heap, u64)> {
    if !on() || piece_len(size).is_none() {
        return None;
    }
    place_in(device, &SMALL[SHARED], size, retired).map(|(buffer, data, piece, heap)| (buffer, data, heap, piece.start))
}

/// [`shared_in_block`], with card first (`VEXPORT_CARD_FIRST`) and `cpu_never_reads`, in a block of card memory the
/// CPU maps while the card has room ([`card_first_shared`] says which memory may be).
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn card_first_shared_in_block(
    device: &ID3D12Device,
    size: u64,
    cpu_never_reads: bool,
) -> Option<(ID3D12Resource, *mut u8, ID3D12Heap, u64)> {
    if on()
        && cpu_never_reads
        && piece_len(size).is_some()
        && crate::residency::budget::card_first_on()
        && let Some((buffer, data, piece, heap)) = place_in(device, &SMALL_CARD[SHARED], size, retired)
    {
        return Some((buffer, data, heap, piece.start));
    }
    shared_in_block(device, size)
}

/// Makes free what came back and lets go of empty blocks past `limit` (asked
/// once a second, [`super::room`]).
pub(crate) fn room(tick: u64, limit: usize) {
    room_of(&SMALL, tick, limit);
}

fn room_of(smalls: &'static [Small; 2], tick: u64, limit: usize) {
    for small in smalls {
        let back = std::mem::take(&mut *small.back.lock().unwrap_or_else(|e| e.into_inner()));
        let gone = match small.pool.try_lock() {
            Ok(mut pool) => {
                for piece in back {
                    pool.give_at(piece, 0);
                }
                pool.reclaim(tick, limit, true);
                Vec::new()
            }
            Err(_) => back,
        };
        // (The pool was busy: the pieces wait for its next use.)
        small.back.lock().unwrap_or_else(|e| e.into_inner()).extend(gone);
    }
}

/// For the memory line: MiB of blocks of upload and of shared buffers, and
/// MiB of their pieces buffers hold.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 4] {
    let blocks = |s: &'static Small| {
        let pool = lock(&s.pool);
        pool.blocks() as u64 * (pool.block >> 20)
    };
    [blocks(&SMALL[UPLOAD]), blocks(&SMALL[SHARED]), SMALL[UPLOAD].held.load(Ordering::Relaxed) >> 20, SMALL[SHARED].held.load(Ordering::Relaxed) >> 20]
}

/// For the memory line, of the blocks of `kind`: how many were let go since
/// the last time asked, and MiB of what no buffer holds in them: pieces of
/// buffers gone that wait for the submissions that may read them, free between
/// pieces held, and empty blocks kept ([`block_bytes`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go(kind: usize) -> [u64; 4] {
    let small = &SMALL[kind];
    let waiting = small.waiting.load(Ordering::Relaxed) >> 20;
    let mut pool = lock(&small.pool);
    let [empty, between] = pool.unused();
    [std::mem::take(&mut pool.let_go), waiting, between >> 20, empty >> 20]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Buffers of up to [`MOST`] take whole 64 KiB; larger ones are their own.
    #[test]
    fn small_buffers_take_whole_64_kib_up_to_the_bound() {
        assert_eq!(piece_len(0), Some(64 << 10));
        assert_eq!(piece_len(256), Some(64 << 10));
        assert_eq!(piece_len(64 << 10), Some(64 << 10));
        assert_eq!(piece_len((64 << 10) + 1), Some(128 << 10));
        assert_eq!(piece_len(MOST), Some(MOST));
        assert_eq!(piece_len(MOST + 1), None);
    }

    /// A piece comes back through its kind's queue only, is free at the
    /// pool's next use, and is used again before a new block is made; two
    /// pieces taken never overlap.
    #[test]
    fn small_pieces_come_back_through_their_queue_and_are_used_again() {
        static MINE: Small = Small::new(UPLOAD);
        let mut made = 0;
        let mut make = || {
            made += 1;
            None::<ID3D12Heap>
        };
        // (No block can be made here: the pool is given pieces of a block
        // it does not have, as a test of its bookkeeping only.)
        assert!(MINE.pool().take(64 << 10, ALIGN, 0, &mut make).is_none());
        assert_eq!(made, 1);
        let mut pool: Pool<u32> = Pool::new(KEPT);
        let (a, _, again_a) = pool.take(64 << 10, ALIGN, 0, || Some(7)).unwrap();
        let (b, _, _) = pool.take(128 << 10, ALIGN, 0, || Some(8)).unwrap();
        assert!(!again_a);
        assert_eq!(pool.blocks(), 1);
        assert!(b.start >= a.start + a.len || a.start >= b.start + b.len);
        pool.give_at(a, 0);
        let (c, _, again_c) = pool.take(64 << 10, ALIGN, 0, || Some(9)).unwrap();
        assert_eq!(c, a);
        assert!(again_c, "a piece used before is said to be, and is zeroed");
        assert_eq!(pool.blocks(), 1);
        // Back's drop puts the piece in the queue, and the pool's next use
        // takes it from there.
        drop(Back { small: &MINE, piece: a });
        assert_eq!(MINE.back.lock().unwrap().as_slice(), &[a]);
        drop(MINE.pool());
        assert!(MINE.back.lock().unwrap().is_empty());
    }

    /// A piece on its way back is counted as waiting until it is back.
    #[test]
    fn pieces_that_wait_for_the_card_are_counted_until_back() {
        static MINE: Small = Small::new(SHARED);
        let piece = Piece { block: 0, start: 0, len: 3 << 16 };
        MINE.waiting.fetch_add(piece.len, Ordering::Relaxed);
        let waiting = Waiting(Back { small: &MINE, piece });
        assert_eq!(MINE.waiting.load(Ordering::Relaxed), 3 << 16);
        assert!(MINE.back.lock().unwrap().is_empty());
        drop(waiting);
        assert_eq!(MINE.waiting.load(Ordering::Relaxed), 0);
        assert_eq!(MINE.back.lock().unwrap().as_slice(), &[piece]);
    }

    /// MiB of pieces held and of what no piece lies in, means over the second
    /// half of a synthetic run of small buffers in blocks of `block` bytes
    /// (no game data): a load of 3 GiB of buffers of 64 KiB to 4 MiB, sizes even
    /// on a log scale, a quarter of them living some 50,000 steps on average
    /// and the rest 2,000; buffers come and go about that, then about half of
    /// it. And the blocks made.
    fn after_a_load(block: u64) -> [u64; 3] {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        const STEPS: u64 = 200_000;
        let mut pool: Pool<u32> = Pool::with_block(KEPT, block);
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // (when it goes, its number, the piece)
        let mut going: BinaryHeap<Reverse<(u64, u64, usize, u64, u64)>> = BinaryHeap::new();
        let (mut held, mut made, mut n) = (0u64, 0u64, 0u64);
        let mut take = |pool: &mut Pool<u32>, going: &mut BinaryHeap<_>, held: &mut u64, now: u64| {
            let (r, u) = (next(), next());
            let base = (64u64 << 10) << (r % 6);
            let len = piece_len(base + (r >> 8) % base).unwrap();
            let piece = pool.take(len, ALIGN, 0, || { made += 1; Some(0) }).unwrap().0;
            *held += piece.len;
            let mean = if (r >> 50) % 4 == 0 { 50_000.0 } else { 2_000.0 };
            let life = -mean * (((u >> 11) as f64 + 1.0) / (1u64 << 53) as f64).ln();
            n += 1;
            going.push(Reverse((now + life as u64, n, piece.block, piece.start, piece.len)));
        };
        while held < 3 << 30 {
            take(&mut pool, &mut going, &mut held, 0);
        }
        let (mut blocks, mut pieces, mut looks) = (0u64, 0u64, 0u64);
        for step in 1..STEPS {
            while let Some(&Reverse((at, _, block, start, len))) = going.peek()
                && at <= step
            {
                going.pop();
                held -= len;
                pool.give_at(Piece { block, start, len }, 0);
            }
            if held < if step < STEPS / 3 { 3 << 30 } else { 3 << 29 } {
                take(&mut pool, &mut going, &mut held, step);
            }
            pool.rested(0);
            if step >= STEPS / 2 {
                blocks += pool.blocks() as u64 * block;
                pieces += held;
                looks += 1;
            }
        }
        [pieces / looks >> 20, (blocks - pieces) / looks >> 20, made]
    }

    /// Over a synthetic load that half goes ([`after_a_load`]), blocks of 8
    /// MiB hold markedly less beyond their buffers than blocks of 16 MiB, for
    /// about twice the blocks made.
    #[test]
    fn smaller_blocks_go_back_sooner_after_a_load() {
        let [held16, unused16, made16] = after_a_load(16 << 20);
        let [held8, unused8, made8] = after_a_load(8 << 20);
        eprintln!("after a load: 16 MiB blocks {unused16} MiB unused of {held16} held, {made16} made; 8 MiB {unused8} of {held8}, {made8}");
        assert_eq!(held16, held8, "the same buffers");
        assert!(unused8 * 10 < unused16 * 8, "{unused8} MiB unused against {unused16}");
        assert!(made8 <= 3 * made16);
    }

    /// The size of a block of small buffers: 8 MiB, or whole MiB asked for
    /// from twice the largest buffer to 64.
    #[test]
    fn the_block_size_is_asked_for_in_mib_within_bounds() {
        assert_eq!(block_bytes_of(None), BLOCK_SMALL);
        assert_eq!(block_bytes_of(Some("x")), BLOCK_SMALL);
        assert_eq!(block_bytes_of(Some(" 8")), 8 << 20);
        assert_eq!(block_bytes_of(Some("32")), 32 << 20);
        assert_eq!(block_bytes_of(Some("1")), 2 * MOST);
        assert_eq!(block_bytes_of(Some("1000")), 64 << 20);
    }
    /// On the card: an upload and a shared buffer placed in blocks start as
    /// zeros, the card copies from one into the other, and a piece that
    /// came back is placed again (zeros again) and copied into as well.
    #[test]
    fn small_buffers_are_placed_in_blocks_and_used_again_on_the_card() {
        use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device; small buffers in blocks not tested");
            return;
        };
        static UPLOADS: Small = Small::new(UPLOAD);
        static SHAREDS: Small = Small::new(SHARED);
        /// Back at once, as if every submission had run.
        fn at_once(small: &'static Small, piece: Piece) {
            drop(Back { small, piece });
        }
        let device = &host.device;
        // A queue, list and fence of the test's own on the host's device.
        // SAFETY: plain creation.
        let (queue, allocator, list, fence, event) = unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
            (queue, allocator, list, fence, event)
        };
        let mut value = 0;
        let mut copy = |from: &ID3D12Resource, to: &ID3D12Resource, len: u64| {
            value += 1;
            // SAFETY: both buffers hold `len` bytes and live until the wait;
            // the list ran before (or never did) when it is reset.
            unsafe {
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                list.CopyBufferRegion(to, 0, from, 0, len);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&fence, value).unwrap();
                fence.SetEventOnCompletion(value, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            }
        };
        const LEN: u64 = 3000;
        // A first buffer in each block, so the ones tested lie past it.
        let first = place(device, &UPLOADS, 100, at_once).unwrap();
        let (up, up_data, up_piece) = place(device, &UPLOADS, LEN, at_once).unwrap();
        let (sh, sh_data, sh_piece) = place(device, &SHAREDS, LEN, at_once).unwrap();
        assert!(up_piece.start >= first.2.start + first.2.len);
        // SAFETY: the mappings hold LEN bytes each.
        unsafe {
            assert!(std::slice::from_raw_parts(up_data, LEN as usize).iter().all(|&b| b == 0));
            assert!(std::slice::from_raw_parts(sh_data, LEN as usize).iter().all(|&b| b == 0));
            for i in 0..LEN as usize {
                *up_data.add(i) = (i % 251) as u8;
            }
        }
        copy(&up, &sh, LEN);
        // SAFETY: the copy has run.
        assert!(unsafe { std::slice::from_raw_parts(sh_data, LEN as usize) }.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8));
        assert_eq!(UPLOADS.held.load(Ordering::Relaxed), 2 * (64 << 10));
        drop((up, sh));
        assert_eq!(UPLOADS.held.load(Ordering::Relaxed), 64 << 10, "the buffer's token went with it");
        // The same pieces again, zeros again, and the card writes them.
        let (up, up_data, up_again) = place(device, &UPLOADS, LEN, at_once).unwrap();
        let (sh, sh_data, sh_again) = place(device, &SHAREDS, LEN, at_once).unwrap();
        assert_eq!((up_again, sh_again), (up_piece, sh_piece));
        // SAFETY: as above.
        unsafe {
            assert!(std::slice::from_raw_parts(sh_data, LEN as usize).iter().all(|&b| b == 0));
            assert!(std::slice::from_raw_parts(up_data, LEN as usize).iter().all(|&b| b == 0));
            up_data.write_bytes(0x5a, LEN as usize);
        }
        copy(&up, &sh, LEN);
        // SAFETY: the copy has run.
        assert!(unsafe { std::slice::from_raw_parts(sh_data, LEN as usize) }.iter().all(|&b| b == 0x5a));
        drop((up, sh, first));
        assert_eq!(UPLOADS.held.load(Ordering::Relaxed), 0);
        // SAFETY: the test's own event, waited on no more.
        let _ = unsafe { windows::Win32::Foundation::CloseHandle(event) };
        eprintln!("small buffers placed in blocks, copied on the card and placed again");
    }
}
