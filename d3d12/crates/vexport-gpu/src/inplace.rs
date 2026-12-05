//! Title memory as the card's own memory: a host heap opened on memory
//! the title already has, and a buffer placed in it, so that shaders read
//! and write the title's bytes themselves and no host copy stands between
//! (the console's one memory). This file holds the two openings Direct3D
//! has, a probe that says what this PC's driver makes of them
//! (`VEXPORT_INPLACE_PROBE`), and a census of which title memory could be
//! opened.
//!
//! What the Direct3D runtime and the kernel answer, measured on this PC
//! with the software adapter (the rules are theirs, not the adapter's;
//! what the card's driver adds is what the probe is for):
//!
//! - `OpenExistingHeapFromAddress` takes the base address of a whole
//!   `VirtualAlloc` allocation and nothing inside it; every page must be
//!   committed and have one protection. Opening locks every page into the
//!   PC's memory at once (256 MiB never touched: 70 ms and 256 MB of
//!   working set).
//! - `OpenExistingHeapFromAddress1` (`ID3D12Device13`) takes any committed
//!   part of an allocation, with the same rule for its pages; parts may
//!   overlap, and the whole may be opened beside them. It also takes a
//!   committed view of a section.
//! - `OpenExistingHeapFromFileMapping` takes a section made with
//!   `SEC_COMMIT` and refuses one made with `SEC_RESERVE` (how `xmem`
//!   makes the title's page pool today). The heap is the section, not a
//!   view of it: views may be unmapped, mapped elsewhere or made
//!   read-only, and the section's handle closed, with the heap alive.
//!   Opening it locks nothing (256 MiB: 0.2 ms, no working set).
//! - The heap is a custom heap in the PC's memory (write-back pages, pool
//!   L0), shared and cross-adapter shared, 64 KiB aligned. A buffer in it
//!   must have `ALLOW_CROSS_ADAPTER`; unordered access beside it is taken.
//!   A texture must be row-major with one level (`VEXPORT_INPLACE_TEXTURES`
//!   places such textures: [`texture_for`]). Tile mappings into such
//!   a heap are refused and REMOVE THE DEVICE: never call them.
//! - While a heap opened from an address stands, the title cannot
//!   decommit, release or protect the pages in it (`VirtualFree` and
//!   `VirtualProtect` fail with error 87), nor unmap a view in it. Pages
//!   outside the opened part are free to change.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};
use windows_sys::Win32::System::Memory as mem;

/// The unit heaps and placed buffers are cut on, and the console's page.
const K64: usize = 64 << 10;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// `VEXPORT_INPLACE_PROBE`: 0 (unset) nothing; 1 the probe on memory of
/// its own at the first sweep, and the census 30 and 150 seconds later;
/// 2 also opens one part of the title's own memory for a moment at the
/// first census.
pub(crate) fn probe_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VEXPORT_INPLACE_PROBE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `VEXPORT_INPLACE`: 0 (unset) off. 1: a window of title memory outside
/// buffers that lies in private memory committed whole is not copied: a
/// part of the title's allocation is opened as a host heap and the window
/// is a buffer placed over it ([`place_for`]). 2: title buffers too,
/// except the big ones in the card's memory.
///
/// What stage 1 covers is private memory (`XMemVirtualAlloc`'s). View
/// memory (the page pool) is turned down here: its section is made
/// reserved, which the host refuses, and what a view shows changes when
/// the title maps pages. With `VEXPORT_INPLACE_PAGE_POOL` (policy.rs
/// `InplacePagePool`, off) a run of a view of a section made committed (as
/// `xmem` makes the pool under Wine) is taken all the same, through the
/// section ([`pool_run`], [`place_in_pool`]), and let go when the title
/// maps other pages there ([`title_memory_freeing`]).
///
/// What it assumes, for 2: nothing reads title memory that a submission
/// not yet run writes through such a buffer. With every submission waited
/// for (the default) that holds; with `VEXPORT_LATE_WAIT` it does not,
/// since the flights' rules know shader writes only by the ranges copies
/// declare. Do not combine 2 with late wait.
///
/// shortcut: while a window is in place the title cannot decommit, free
/// or protect its pages (the call fails with error 87; the probe shows
/// it). The title's heaps are allocated once and kept, and nothing of the
/// kind was seen; [`title_memory_freeing`] is there for the runtime to
/// call before such a call once it takes them over.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VEXPORT_INPLACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// The most title memory in place at once, in bytes
/// (`VEXPORT_INPLACE_MB`, 4096): opening locks the pages into the PC's
/// memory, also those the title never touched.
fn most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VEXPORT_INPLACE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4096) << 20)
}

/// In place now: windows and their bytes, title buffers and their bytes;
/// then, since the start: asks turned down because the memory is a view
/// or not private memory committed whole, because the host refused,
/// because of [`most`]; what was let go because its memory changed; view
/// memory of the page pool placed through its section
/// (`VEXPORT_INPLACE_PAGE_POOL`), and such placements dropped at once
/// because the title mapped other pages there meanwhile.
static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// A buffer placed over title memory, and its heap.
pub(crate) struct Placed {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
    /// The host GPU address of the title memory's first byte.
    pub(crate) gpu: u64,
    /// Bytes from the buffer's first byte to the title memory's first.
    pub(crate) bias: u64,
}

/// Opens the 64 KiB pages that hold title memory `[start, start + len)`
/// as a heap of their own and places one buffer over all of them. `Err`
/// with nothing if the memory is not private memory committed whole
/// (nothing was asked of the host), with the host's error if it refused.
pub(crate) fn place_part(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, Option<windows::core::Error>> {
    let at = start & !(K64 as u64 - 1);
    let bytes = (start + len.max(1)).next_multiple_of(K64 as u64) - at;
    if !private_whole(at as usize, bytes as usize) {
        return Err(None);
    }
    let heap = open(device, From::Part(at as usize, bytes as usize)).map_err(Some)?;
    let buffer = place(device, &heap, 0, bytes).map_err(Some)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap, gpu, bias: start - at })
}

/// Title memory `[start, start + len)` in place, for a window outside
/// buffers or a title buffer, if [`level`] asks for it and the memory can
/// be opened; `None` leaves the caller to make a copy, as before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    if level() < if window { 1 } else { 2 } {
        return None;
    }
    // View memory: known from the runtime without asking Windows. Turned
    // down, unless it is one run of a committed section of the page pool
    // and `VEXPORT_INPLACE_PAGE_POOL` asks for it ([`pool_run`]).
    let run = if cover(start as usize, len as usize) == Cover::None {
        None
    } else {
        match pool_run(start as usize, len as usize, || crate::policy::on(crate::policy::Strategy::InplacePagePool)) {
            Some(run) => Some(run),
            None => {
                STATS[4].fetch_add(1, Ordering::Relaxed);
                return None;
            }
        }
    };
    if STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + TEXTURES[1].load(Ordering::Relaxed) + len > most() {
        STATS[6].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let placed = match run {
        None => place_part(&host.device, start, len),
        Some((section, offset)) => place_in_pool(&host.device, section, offset, start, len),
    };
    match placed {
        Ok(placed) => {
            let at = if window { 0 } else { 2 };
            // Counted before the views are looked at again (sequentially
            // consistent, as `title_memory_freeing` reads it): a remap after
            // that look finds it counted and lets it go from the tables,
            // which the caller holds until the copy is in them.
            STATS[at].fetch_add(1, Ordering::SeqCst);
            STATS[at + 1].fetch_add(len, Ordering::SeqCst);
            if let Some(run) = run {
                // A remap between the first look and the counting showed
                // other pages at the address: what was placed is of the
                // pages the title no longer shows there.
                if !still_shows(start as usize, len as usize, run) {
                    gone(window, len);
                    STATS[9].fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                STATS[8].fetch_add(1, Ordering::Relaxed);
            }
            Some(placed)
        }
        Err(None) => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            None
        }
        Err(Some(e)) => {
            if STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "title memory not opened in place: a copy instead");
            }
            None
        }
    }
}

/// Something placed elsewhere (`crate::port`) in the same form: counted as
/// [`place_for`] counts, so that [`gone`] takes it off again.
pub(crate) fn counted(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_add(1, Ordering::Relaxed);
    STATS[at + 1].fetch_add(bytes, Ordering::Relaxed);
}

/// What [`place_for`] gave is gone.
pub(crate) fn gone(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_sub(1, Ordering::Relaxed);
    STATS[at + 1].fetch_sub(bytes, Ordering::Relaxed);
}

/// Title memory `[at, at + len)` is about to show something else, or the
/// title is about to decommit, free or protect it: what is in place there
/// is let go (the tables forget it; its heap goes when the last list and
/// slot that hold it do). Called for memory the runtime maps anew; for
/// the runtime to call before the title's own `VirtualFree` once it takes
/// that call over.
pub fn title_memory_freeing(at: usize, len: usize) {
    // Renderer port 1's regions there: no longer what the title shows.
    crate::port::forget(at, len);
    // Textures read in place there (`VEXPORT_INPLACE_TEXTURES`): their host
    // copies go as idle ones do, and the next use makes a copy anew.
    if TEXTURES[0].load(Ordering::Relaxed) != 0 {
        let gone = crate::resource::in_place_let_go(at as u64, len as u64);
        TEXTURES[5].fetch_add(gone, Ordering::Relaxed);
    }
    // (Sequentially consistent: against [`place_for`]'s counting before its
    // second look at the views, which the caller changed before this call.)
    if STATS[0].load(Ordering::SeqCst) + STATS[2].load(Ordering::SeqCst) == 0 {
        return;
    }
    let gone = crate::shadow::in_place_let_go(at as u64, len as u64);
    STATS[7].fetch_add(gone, Ordering::Relaxed);
}

/// The line of what is in place, every ten seconds while [`level`] is on.
fn say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    tracing::info!(
        "title memory in place: {} windows {} MB, {} title buffers {} MB (no copy, no refresh, no copy-back); turned down: {} view memory or not private memory committed whole, \
         {} refused by the host, {} over VEXPORT_INPLACE_MB; {} let go because their memory changed; page pool views placed through their section {} \
         (VEXPORT_INPLACE_PAGE_POOL), {} of them dropped at once (remapped meanwhile)",
        s[0],
        s[1] >> 20,
        s[2],
        s[3] >> 20,
        s[4],
        s[5],
        s[6],
        s[7],
        s[8],
        s[9]
    );
    if one_copy_on() {
        tracing::info!("{}", one_copy_line());
    }
    if crate::policy::ever_on(crate::policy::Strategy::InPlaceTextures) {
        let t: Vec<u64> = TEXTURES.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        tracing::info!(
            "textures in place (VEXPORT_INPLACE_TEXTURES): {} now, {} MB of title memory (no staging, no upload); turned down: {} by their shape or layout \
             (tiled, levels, layers, block-compressed, a depth format, aliased, off a 64 KiB line, rows unlike the host's), {} by their memory (a view, not private \
             memory committed whole, over VEXPORT_INPLACE_MB), {} refused by the host or a card that does not sample row-major textures; {} let go because their memory was freed",
            t[0],
            t[1] >> 20,
            t[2],
            t[3],
            t[4],
            t[5]
        );
    }
}

/// What a heap is opened on.
pub(crate) enum From {
    /// A whole `VirtualAlloc` allocation, by its base address.
    Region(usize),
    /// A committed part of one: address and bytes.
    Part(usize, usize),
    /// A section made with `SEC_COMMIT`, by its handle.
    Section(usize),
}

/// Opens a heap on memory the process has.
pub(crate) fn open(device: &ID3D12Device, from: From) -> windows::core::Result<ID3D12Heap> {
    // SAFETY: the calls take an address or a handle and check both
    // themselves; a refusal is an error code.
    unsafe {
        match from {
            From::Region(at) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromAddress(at as *const c_void),
            From::Part(at, bytes) => device.cast::<ID3D12Device13>()?.OpenExistingHeapFromAddress1(at as *const c_void, bytes),
            From::Section(handle) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromFileMapping(HANDLE(handle as *mut c_void)),
        }
    }
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// A buffer of `size` bytes at `offset` (a multiple of 64 KiB) of an
/// opened heap, which shaders may read and write, in the common state.
pub(crate) fn place(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let mut placed: Option<ID3D12Resource> = None;
    // The heap is cross-adapter shared, so the buffer must say so too.
    let flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(heap, offset, &buffer_desc(size, flags), D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    let placed = placed.ok_or_else(windows::core::Error::empty)?;
    #[cfg(feature = "diagnostics")]
    crate::census::placed(&placed, "buffers placed in title memory");
    Ok(placed)
}

// Textures in place (`VEXPORT_INPLACE_TEXTURES`, `crate::policy::Strategy::InPlaceTextures`).
//
// A heap opened on title memory takes buffers, and textures only with the row-major layout
// (`D3D12_TEXTURE_LAYOUT_ROW_MAJOR`), which the runtime allows a texture only with
// `D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER`: 2D, one level, one layer, one sample, no depth. Shaders may sample
// one only where the device says `CrossAdapterRowMajorTextureSupported`; elsewhere it is for copies alone (the
// `D3D12_FEATURE_DATA_D3D12_OPTIONS` reference: "FALSE means the device only supports copy operations to and
// from cross-adapter row-major textures"). The RTX 5070 Ti of 2026-12-01 says FALSE: there the subset is empty.
// Rows of such a texture follow one another from the resource's first byte, with padding the reference leaves
// to the device, and `GetCopyableFootprints` does not say it (it gives the 256-byte pitch of a copy's
// footprint): measured with a copy out of placed textures ([`row_major_alignment`]), the software adapter and
// the RTX 5070 Ti round a row up to 128 bytes. The console's linear layout of one level (`vexport_formats::texture::Layout`,
// addrlib's `HwlComputeSurfaceInfoLinear`) rounds it up to 256: the two agree for the rows whose 128-byte
// rounding is a multiple of 256, and only those are taken ([`rows_match`]). Every tiled layout (a swizzle mode)
// needs detiling, which the card cannot do as it samples: such a texture keeps its staging buffer and upload
// (`crate::texture`), as does one of more levels or layers (the console packs a linear chain smallest level
// first; the host has no row-major texture of more than one level).
//
// What the title's CPU writes is in the memory the card samples, as for a buffer in place: seen at the next
// submission, with nothing to track, refresh or upload. Shaders cannot write such a texture (it has no target,
// depth or unordered access flag); a copy into it writes title memory, as on the console.

/// Textures in place now and the bytes of title memory they show; then, since the start: turned down by their
/// shape or layout ([`texture_shape`], [`rows_match`]), by their memory (a view, not private memory committed
/// whole, over [`most`]), refused by the host (or a card that does not sample row-major textures); let go
/// because their memory was freed ([`title_memory_freeing`]).
static TEXTURES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Why a title texture is not read in place: it keeps its staging buffer and upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NotInPlace {
    /// Not one 2D level of one layer with one sample: the host's row-major textures are only that.
    Shape,
    /// The host renders to it, or it is depth or unordered access: not a texture the title fills.
    Written,
    /// Its console layout is tiled (a swizzle mode) or has more than one plane: it needs detiling.
    Tiled,
    /// Block-compressed: its rows are rows of blocks.
    Compressed,
    /// A depth format, which a row-major texture cannot have.
    DepthFormat,
    /// Another view in another format is copied over it on the host (`crate::resource::aliased`).
    Aliased,
    /// It does not begin on a 64 KiB line of title memory, where a texture is placed in a heap.
    Unaligned,
}

/// What [`texture_shape`] decides by: the title's description and the console layout of the texture.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TextureFacts {
    pub(crate) two_d: bool,
    pub(crate) levels: u32,
    pub(crate) layers: u32,
    pub(crate) samples: u32,
    /// Render target, depth or unordered access.
    pub(crate) written: bool,
    pub(crate) planes: usize,
    pub(crate) linear: bool,
    /// Texels per element side: 1, or 4 for block compression.
    pub(crate) block: u32,
    pub(crate) depth_format: bool,
    pub(crate) aliased: bool,
    /// Where its memory begins.
    pub(crate) start: u64,
}

/// Whether a title texture can be read in place by its shape and layout alone (no device asked): a texture the
/// title fills, of one 2D level, one layer and one sample, in the console's linear layout of one plane, not
/// block-compressed and not of a depth format, with no aliasing view, beginning on a 64 KiB line. What the host
/// makes of its rows is [`rows_match`]'s.
pub(crate) fn texture_shape(f: &TextureFacts) -> Result<(), NotInPlace> {
    if f.written {
        return Err(NotInPlace::Written);
    }
    if !f.two_d || f.levels != 1 || f.layers != 1 || f.samples > 1 {
        return Err(NotInPlace::Shape);
    }
    if f.planes != 1 || !f.linear {
        return Err(NotInPlace::Tiled);
    }
    if f.block != 1 {
        return Err(NotInPlace::Compressed);
    }
    if f.depth_format {
        return Err(NotInPlace::DepthFormat);
    }
    if f.aliased {
        return Err(NotInPlace::Aliased);
    }
    if f.start == 0 || !f.start.is_multiple_of(K64 as u64) {
        return Err(NotInPlace::Unaligned);
    }
    Ok(())
}

/// The console's linear level against the host's row-major footprint of the same texture: the same pitch, the
/// same bytes in a row of texels (so the same element size), the same rows, and the host's last byte within the
/// console's. `console`: pitch in bytes, rows, bytes of the level, bytes of one row of texels; `host`: the
/// device's row-major layout of the same texture (row pitch as [`row_major_alignment`] measured it, and rows,
/// row size in bytes and the bytes up to the last row's end).
pub(crate) fn rows_match(console: (u64, u32, u64, u64), host: (u64, u32, u64, u64)) -> bool {
    let (pitch, rows, size, row) = console;
    let (host_pitch, host_rows, host_row, host_total) = host;
    pitch != 0 && pitch == host_pitch && rows == host_rows && row == host_row && host_total <= size
}

/// The host's row-major description of a title texture whose host description is `desc` (format, sizes):
/// cross-adapter, as a texture in an opened heap must be.
pub(crate) fn row_major_desc(desc: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        MipLevels: 1,
        DepthOrArraySize: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
        ..*desc
    }
}

/// Whether `texture` is one placed over title memory ([`place_texture`]): the only host textures with the
/// row-major layout.
pub(crate) fn is_texture_in_place(texture: &ID3D12Resource) -> bool {
    // SAFETY: a plain query on a live resource.
    let d = unsafe { texture.GetDesc() };
    d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && d.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR
}

/// Whether shaders of `device` may sample a row-major cross-adapter texture
/// (`CrossAdapterRowMajorTextureSupported`); without it such a texture is for copies alone.
pub(crate) fn samples_row_major(device: &ID3D12Device) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query that fills our structure.
    let asked = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) };
    asked.is_ok() && options.CrossAdapterRowMajorTextureSupported.as_bool()
}

/// A texture placed over title memory, and its heap.
pub(crate) struct PlacedTexture {
    pub(crate) texture: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
    /// The bytes of title memory the heap was opened on (whole 64 KiB pages).
    pub(crate) bytes: u64,
}

/// Why [`place_texture`] made none.
#[derive(Debug)]
pub(crate) enum NotPlaced {
    /// The host's rows are not the console's ([`rows_match`]).
    Rows,
    /// The memory is not private memory committed whole: nothing was asked of the host.
    Memory,
    /// The device does not sample row-major textures ([`samples_row_major`]).
    Unsupported,
    /// The host refused.
    Host(windows::core::Error),
}

/// Opens the 64 KiB pages of title memory from `start` (on a 64 KiB line) that hold a texture of the host
/// description `desc` and the console layout `console` (pitch in bytes, rows, bytes, bytes of a row of texels),
/// and places a row-major texture at their first byte, in `state`. `align`: what the device rounds a
/// row-major texture's rows up to ([`row_major_alignment`]).
pub(crate) fn place_texture(
    device: &ID3D12Device,
    start: u64,
    desc: &D3D12_RESOURCE_DESC,
    console: (u64, u32, u64, u64),
    align: u64,
    state: D3D12_RESOURCE_STATES,
) -> Result<PlacedTexture, NotPlaced> {
    let d = row_major_desc(desc);
    let (mut rows, mut row, mut total) = (0u32, 0u64, 0u64);
    // SAFETY: outputs for one subresource (the rows and the bytes of a row; its pitch is a copy's, not the
    // texture's).
    unsafe { device.GetCopyableFootprints(&d, 0, 1, 0, None, Some(&mut rows), Some(&mut row), Some(&mut total)) };
    if total == u64::MAX || rows == 0 || align == 0 {
        return Err(NotPlaced::Rows);
    }
    let pitch = row.next_multiple_of(align);
    if !rows_match(console, (pitch, rows, row, pitch * u64::from(rows - 1) + row)) {
        return Err(NotPlaced::Rows);
    }
    // SAFETY: a plain query.
    let info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || start == 0 || !start.is_multiple_of(K64 as u64) {
        return Err(NotPlaced::Rows);
    }
    let bytes = console.2.max(info.SizeInBytes).next_multiple_of(K64 as u64);
    if !private_whole(start as usize, bytes as usize) {
        return Err(NotPlaced::Memory);
    }
    if !samples_row_major(device) {
        return Err(NotPlaced::Unsupported);
    }
    let heap = open(device, From::Part(start as usize, bytes as usize)).map_err(NotPlaced::Host)?;
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain creation in a live heap, at its first byte.
    unsafe { device.CreatePlacedResource(&heap, 0, &d, state, None, &mut texture) }.map_err(NotPlaced::Host)?;
    let texture = texture.ok_or_else(|| NotPlaced::Host(windows::core::Error::empty()))?;
    #[cfg(feature = "diagnostics")]
    crate::census::placed(&texture, "textures placed in title memory");
    Ok(PlacedTexture { texture, heap, bytes })
}

/// Title texture memory from `start` in place, if [`level`] and `VEXPORT_INPLACE_TEXTURES` ask for it and the
/// memory can be opened; `None` leaves the caller to make a host copy and upload it, as before. `shape` is
/// [`texture_shape`]'s answer, counted here; the rest as [`place_texture`] takes them.
pub(crate) fn texture_for(
    shape: Result<(), NotInPlace>,
    start: u64,
    desc: &D3D12_RESOURCE_DESC,
    console: (u64, u32, u64, u64),
    state: D3D12_RESOURCE_STATES,
) -> Option<PlacedTexture> {
    if level() == 0 || !crate::policy::on(crate::policy::Strategy::InPlaceTextures) {
        return None;
    }
    if shape.is_err() {
        TEXTURES[2].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // View memory: known from the runtime without asking Windows.
    if cover(start as usize, console.2 as usize) != Cover::None
        || STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + TEXTURES[1].load(Ordering::Relaxed) + console.2 > most()
    {
        TEXTURES[3].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    // Asked once: the host's device stays.
    static SAMPLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*SAMPLES.get_or_init(|| {
        let yes = samples_row_major(&host.device);
        tracing::info!(samples_row_major = yes, "textures in place (VEXPORT_INPLACE_TEXTURES): whether the card samples row-major cross-adapter textures");
        yes
    }) {
        TEXTURES[4].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // The device's rows of a row-major texture, measured once (a copy on a queue of its own).
    static ALIGN: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let Some(align) = *ALIGN.get_or_init(|| {
        let align = row_major_alignment(&host.device);
        tracing::info!(?align, "textures in place (VEXPORT_INPLACE_TEXTURES): the card rounds a row-major texture's rows up to this many bytes (None: no one rounding explains them, nothing is placed)");
        align
    }) else {
        TEXTURES[4].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    match place_texture(&host.device, start, desc, console, align, state) {
        Ok(placed) => {
            TEXTURES[0].fetch_add(1, Ordering::Relaxed);
            TEXTURES[1].fetch_add(placed.bytes, Ordering::Relaxed);
            Some(placed)
        }
        Err(NotPlaced::Rows) => {
            TEXTURES[2].fetch_add(1, Ordering::Relaxed);
            None
        }
        Err(NotPlaced::Memory) => {
            TEXTURES[3].fetch_add(1, Ordering::Relaxed);
            None
        }
        Err(NotPlaced::Unsupported) => {
            TEXTURES[4].fetch_add(1, Ordering::Relaxed);
            None
        }
        Err(NotPlaced::Host(e)) => {
            if TEXTURES[4].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(start = format_args!("{start:#x}"), ?desc, error = %e, "title texture not placed in its memory: a host copy instead");
            }
            None
        }
    }
}

/// What [`texture_for`] gave, of `bytes` of title memory, is gone.
pub(crate) fn texture_gone(bytes: u64) {
    TEXTURES[0].fetch_sub(1, Ordering::Relaxed);
    TEXTURES[1].fetch_sub(bytes, Ordering::Relaxed);
}

/// What `device` rounds the rows of a row-major texture placed in an opened heap up to, in bytes: measured by
/// placing textures of two rows over memory of our own whose every 4-byte word holds its own number, and copying
/// them out (copies are allowed whatever `CrossAdapterRowMajorTextureSupported` says): the word that begins the
/// second row says where it begins. `None` if one rounding does not explain every row measured (elements of 1,
/// 2, 4 and 16 bytes, rows of 1 to 1,028 bytes), or the device places none.
pub(crate) fn row_major_alignment(device: &ID3D12Device) -> Option<u64> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    const SAMPLES: [(DXGI_FORMAT, u64, &[u32]); 4] = [
        (DXGI_FORMAT_R32_UINT, 4, &[1, 33, 64, 65, 100, 257]),
        (DXGI_FORMAT_R8_UINT, 1, &[1, 129, 300]),
        (DXGI_FORMAT_R16_UINT, 2, &[1, 65, 200]),
        (DXGI_FORMAT_R32G32B32A32_UINT, 16, &[1, 9, 17]),
    ];
    let mut rig = Rig::new(device).ok()?;
    // SAFETY: memory of our own, made and released here.
    let base = unsafe { mem::VirtualAlloc(std::ptr::null(), K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) }.cast::<u32>();
    if base.is_null() {
        return None;
    }
    for i in 0..K64 / 4 {
        // SAFETY: inside the allocation.
        unsafe { base.add(i).write(i as u32) };
    }
    let measure = |rig: &mut Rig, format: DXGI_FORMAT, width: u32| -> Option<u64> {
        let heap = open(device, From::Part(base as usize, K64)).ok()?;
        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: 2,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: plain creation in a live heap, at its first byte.
        unsafe { device.CreatePlacedResource(&heap, 0, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut texture) }.ok()?;
        let texture = texture?;
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        // SAFETY: outputs for one subresource.
        unsafe { device.GetCopyableFootprints(&d, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total)) };
        let back = rig.committed(D3D12_HEAP_TYPE_READBACK, total, D3D12_RESOURCE_STATE_COPY_DEST).ok()?;
        // SAFETY: an open list of the rig's; the locations name live resources.
        rig.run(|list| unsafe {
            list.ResourceBarrier(&[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&back),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.ResourceBarrier(&[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        })
        .ok()?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds `total` bytes until unmapped; the second row's first texel lies inside.
        let word = unsafe {
            back.Map(0, None, Some(&mut data)).ok()?;
            let at = data.cast::<u8>().add(footprint.Footprint.RowPitch as usize);
            let mut word = [0u8; 4];
            std::ptr::copy_nonoverlapping(at, word.as_mut_ptr(), 4.min(total as usize - footprint.Footprint.RowPitch as usize));
            back.Unmap(0, None);
            u32::from_le_bytes(word)
        };
        // The low byte or two of the word's number for elements of 1 or 2 bytes: the rows measured are short
        // enough for that to say it.
        let element = SAMPLES.iter().find(|s| s.0 == format).map_or(4, |s| s.1);
        let number = match element {
            1 => word & 0xff,
            2 => word & 0xffff,
            _ => word,
        };
        Some(u64::from(number) * 4)
    };
    let mut pitches = Vec::new();
    for (format, element, widths) in SAMPLES {
        for &width in widths {
            pitches.push((u64::from(width) * element, measure(&mut rig, format, width)));
        }
    }
    // The heap lets go of the pages a moment after its last reference; if it has not, the 64 KiB stay.
    for _ in 0..50 {
        // SAFETY: our own allocation.
        if unsafe { mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) } != 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    alignment_of(&pitches)
}

/// The one rounding that explains every `(row bytes, measured pitch)` pair, a power of two from 4 to 4,096
/// bytes; `None` if a pitch was not measured or none explains them all.
pub(crate) fn alignment_of(pitches: &[(u64, Option<u64>)]) -> Option<u64> {
    if pitches.is_empty() || pitches.iter().any(|(_, pitch)| pitch.is_none()) {
        return None;
    }
    (2..=12).map(|log| 1u64 << log).find(|&align| pitches.iter().all(|&(row, pitch)| pitch == Some(row.next_multiple_of(align))))
}

// The title's views of its physical pages, as the runtime maps them: the
// census needs them to say which view memory is one run of a section (one
// placed buffer could show it) and which is scattered pages.

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// By section and byte offset of a 64 KiB page: the address of that
    /// page in every view that shows it. A write through one view of a
    /// page is a write of the bytes every other view shows
    /// (`crate::watch` guards them all).
    pages: BTreeMap<(usize, u64), Vec<usize>>,
    /// Of those, how many are shown more than once.
    pages_twice: usize,
    /// Sections by handle: bytes, and whether made committed. (In maps, not
    /// vectors looked through: with `VEXPORT_SECTION_MB` an allocation of the
    /// title's is thousands of sections, and [`beside`] and [`beside_page`]
    /// look one up for every landing and every store of the title's that is
    /// made beside the guards; after Fayberr's fork fa064482 and
    /// LooperSalty's ee8b92e, GPL-3.0, which changed the same with their
    /// small sections.)
    sections: BTreeMap<usize, (u64, bool)>,
    /// Our own view of a whole section, by its handle (0: the host gave
    /// none), made when first asked for ([`beside`]) and kept.
    whole: BTreeMap<usize, usize>,
}

/// Read by many threads at once (write faults, landings), changed when the
/// runtime maps or unmaps.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    views: BTreeMap::new(),
    pages: BTreeMap::new(),
    pages_twice: 0,
    sections: BTreeMap::new(),
    whole: BTreeMap::new(),
});

fn views() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_mut() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// The runtime made a section of `bytes` for physical pages; `committed`
/// if with `SEC_COMMIT` (only such a section can be opened as a heap).
pub fn title_memory_section(section: usize, bytes: u64, committed: bool) {
    let mut v = views_mut();
    // A handle's number given out again: the view was of the section that
    // had it before (it stays mapped: someone may be writing through it).
    v.whole.remove(&section);
    v.sections.insert(section, (bytes, committed));
    // And its heap was of that section too (what is placed in it keeps it).
    let mut pool = pool_heaps();
    pool.remove(&section);
    if committed {
        pool.insert(section, None);
    }
}

/// The runtime lets go of a section, and of its handle: no view the title
/// sees is of it any more, and [`beside`]'s view goes.
pub fn title_memory_section_gone(section: usize) {
    let whole = {
        let mut v = views_mut();
        // Its heap is never opened again under this handle (it is closed
        // next); what is placed in it keeps it.
        pool_heaps().remove(&section);
        v.whole.remove(&section)
    };
    if let Some(base) = whole.filter(|&base| base != 0) {
        // SAFETY: a view of ours. Who writes through it found the section
        // in a view the title saw and holds off its unmapping
        // (`crate::watch::title_memory_reading`), which came before this.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut c_void }) };
    }
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    {
        let mut v = views_mut();
        v.views.insert(at, (len, section, offset));
        for k in 0..len.div_ceil(K64) {
            let shown = v.pages.entry((section, offset + (k * K64) as u64)).or_default();
            shown.push(at + k * K64);
            let twice = shown.len() == 2;
            v.pages_twice += usize::from(twice);
        }
    }
    // This view is writable from now on: a guard over the same bytes at
    // another view must look at them again, and the pages are noted written
    // there (`crate::watch`).
    crate::watch::views_mapped(section, offset, len);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    let mut v = views_mut();
    if v.views.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let gone: Vec<usize> = first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    for base in gone {
        let Some((bytes, section, offset)) = v.views.remove(&base) else {
            continue;
        };
        for k in 0..bytes.div_ceil(K64) {
            let key = (section, offset + (k * K64) as u64);
            if let Some(pages) = v.pages.get_mut(&key) {
                let page = base + k * K64;
                let before = pages.len();
                pages.retain(|&shown| shown != page);
                let after = pages.len();
                if after == 0 {
                    v.pages.remove(&key);
                }
                v.pages_twice = v.pages_twice.saturating_sub(usize::from(before >= 2 && after < 2));
            }
        }
    }
}

/// The 64 KiB pages of `[start, end)` that the title shows at other
/// addresses too, in address order, each with those; not the ones it shows
/// in very many views (`crate::watch::MANY_VIEWS`).
pub(crate) fn shown_elsewhere(start: usize, end: usize) -> Vec<(usize, Vec<usize>)> {
    let v = views();
    let mut out = Vec::new();
    if start >= end || v.pages_twice == 0 {
        return out;
    }
    let first = v.views.range(..=start).next_back().filter(|(base, view)| *base + view.0 > start).map(|(base, _)| *base);
    for (&base, &(bytes, section, offset)) in v.views.range(first.unwrap_or(start)..end) {
        let from = start.max(base) & !(K64 - 1);
        for page in (from..end.min(base + bytes)).step_by(K64) {
            let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64)) else {
                continue;
            };
            if (2..=crate::watch::MANY_VIEWS).contains(&shown.len()) {
                out.push((page, shown.iter().copied().filter(|&at| at != page).collect()));
            }
        }
    }
    out
}

/// The 64 KiB pages at other addresses that show a page of `[start, end)`,
/// however many views show it (unlike [`shown_elsewhere`]); `None` if they are
/// more than `most`.
pub(crate) fn shown_anywhere_else(start: usize, end: usize, most: usize) -> Option<Vec<usize>> {
    let v = views();
    let mut out = Vec::new();
    if start >= end || v.pages_twice == 0 {
        return Some(out);
    }
    let first = v.views.range(..=start).next_back().filter(|(base, view)| *base + view.0 > start).map(|(base, _)| *base);
    for (&base, &(bytes, section, offset)) in v.views.range(first.unwrap_or(start)..end) {
        let from = start.max(base) & !(K64 - 1);
        for page in (from..end.min(base + bytes)).step_by(K64) {
            let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64)) else {
                continue;
            };
            if shown.len() < 2 {
                continue;
            }
            if out.len() + shown.len() - 1 > most {
                return None;
            }
            out.extend(shown.iter().copied().filter(|&at| at != page));
        }
    }
    Some(out)
}

/// The address of the 64 KiB page shown at `page` in every title view that
/// shows it, `page`'s own address included; empty if `page` is not a view.
pub(crate) fn pages_of(page: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(bytes, section, offset))) = v.views.range(..=page).next_back() else {
        return Vec::new();
    };
    let within = page.wrapping_sub(base);
    if within >= bytes || !within.is_multiple_of(K64) {
        return Vec::new();
    }
    v.pages.get(&(section, offset + within as u64)).cloned().unwrap_or_default()
}

/// The title views that show any of the physical bytes `[offset, offset +
/// len)` of `section`, as `(address, bytes)` ranges in address order; not
/// those of a page shown in very many views (`MANY_VIEWS`).
pub(crate) fn views_of_section(section: usize, offset: u64, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let v = views();
    let end = offset.saturating_add(len as u64);
    let mut pages: Vec<usize> = Vec::new();
    let mut at = offset - offset % K64 as u64;
    while at < end {
        if let Some(shown) = v.pages.get(&(section, at))
            && shown.len() <= crate::watch::MANY_VIEWS
        {
            pages.extend(shown.iter().copied());
        }
        match at.checked_add(K64 as u64) {
            Some(next) => at = next,
            None => break,
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for page in pages {
        match runs.last_mut() {
            Some((first, bytes)) if *first + *bytes == page => *bytes += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

/// How many bytes of `[at, at + len)` views of physical pages show; `None`
/// if no view touches it (nothing is mapped there, or memory of another
/// kind). The runtime's own record of what it mapped: no question to the
/// host.
pub(crate) fn shown_bytes(at: usize, len: usize) -> Option<u64> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let (mut there, mut any) = (0u64, false);
    for (&base, view) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from < to {
            there += (to - from) as u64;
            any = true;
        }
    }
    any.then_some(there)
}

/// What of `[at, at + len)` views of physical pages show, in order, pieces
/// that touch as one: (address, bytes). Empty: nothing, or memory of another
/// kind.
pub(crate) fn shown_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&base, view) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from >= to {
            continue;
        }
        match runs.last_mut() {
            Some((run, bytes)) if *run + *bytes == from => *bytes += to - from,
            _ => runs.push((from, to - from)),
        }
    }
    runs
}

/// How the views cover `[at, at + len)`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Cover {
    /// No view holds its first byte.
    None,
    /// Views hold a part of it only.
    Holes,
    /// Views hold all of it, from more than one place.
    Scattered,
    /// All of it is one run of one section: the section and the offset of
    /// `at` in it.
    Run(usize, u64),
}

fn cover_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> Cover {
    let end = at + len.max(1);
    let Some((&base, &(bytes, section, offset))) = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at) else {
        return Cover::None;
    };
    let first = (section, offset + (at - base) as u64);
    let (mut reached, mut one) = (base + bytes, true);
    while reached < end {
        let Some(&(bytes, s, o)) = views.get(&reached) else {
            return Cover::Holes;
        };
        one &= s == first.0 && o == first.1 + (reached - at) as u64;
        reached += bytes;
    }
    if one { Cover::Run(first.0, first.1) } else { Cover::Scattered }
}

/// [`Cover`] of `[at, at + len)` by the title's views as they are now.
pub(crate) fn cover(at: usize, len: usize) -> Cover {
    cover_in(&views().views, at, len)
}

/// The whole stretch of views around `[at, at + len)` that follow one
/// another in memory and in one section alike, if the range is one run of a
/// section ([`Cover::Run`]): its first address, its bytes, the section and
/// the offset of its first byte in it.
pub(crate) fn stretch(at: usize, len: usize) -> Option<(usize, usize, usize, u64)> {
    let v = views();
    stretch_in(&v.views, at, len)
}

fn stretch_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> Option<(usize, usize, usize, u64)> {
    let Cover::Run(section, offset) = cover_in(views, at, len) else {
        return None;
    };
    // Every view of the stretch has the same address less section offset.
    let delta = at as i128 - offset as i128;
    let follows = |a: usize, s: usize, o: u64| s == section && a as i128 - o as i128 == delta;
    let (&first, &(n, _, _)) = views.range(..=at).next_back()?;
    let mut start = first;
    for (&a, &(n, s, o)) in views.range(..first).rev() {
        if a + n != start || !follows(a, s, o) {
            break;
        }
        start = a;
    }
    let mut stop = first + n;
    for (&a, &(n, s, o)) in views.range(first + 1..) {
        if a != stop || !follows(a, s, o) {
            break;
        }
        stop = a + n;
    }
    Some((start, stop - start, section, (start as i128 - delta) as u64))
}

/// The part of `[lo, hi)` that is the same run of a committed section as the ask `[at, end)`
/// ([`stretch`], cut to `[lo, hi)`): what a window of `[lo, hi)` can be cut to and still hold the ask, read where it
/// lies (`one_copy::one_copy_trimmed`). `None` if the ask is not one run of a committed section.
pub(crate) fn run_within(at: u64, end: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
    let v = views();
    run_within_in(&v.views, &v.sections, at, end, lo, hi)
}

fn run_within_in(
    views: &BTreeMap<usize, (usize, usize, u64)>,
    sections: &BTreeMap<usize, (u64, bool)>,
    at: u64,
    end: u64,
    lo: u64,
    hi: u64,
) -> Option<(u64, u64)> {
    let (first, bytes, section, _) = stretch_in(views, at as usize, end.saturating_sub(at) as usize)?;
    if !sections.get(&section).is_some_and(|&(_, committed)| committed) {
        return None;
    }
    let start = (first as u64).max(lo);
    let stop = (first as u64 + bytes as u64).min(hi);
    (start <= at && stop >= end && stop > start).then_some((start, stop - start))
}

/// Why `[at, at + len)` is not one run of a committed section, for the one-copy line: 0 no view holds its first
/// byte (private memory, or none), 1 views hold a part of it only, 2 views of more than one place hold it, 3 one run
/// of a section not made committed.
pub(crate) fn not_run_kind(at: usize, len: usize) -> usize {
    match cover(at, len) {
        Cover::None => 0,
        Cover::Holes => 1,
        Cover::Scattered => 2,
        Cover::Run(..) => 3,
    }
}

/// Another address of the title memory `[at, at + len)`, if it is a view of
/// the title's pages, all of it one run of a section: in a view of ours of
/// the whole section, which is never guarded (`crate::watch`) nor changed.
///
/// The section's pages are reserved and the runtime commits each before it
/// shows it, which holds for every view of the section. The caller holds
/// `crate::watch::title_memory_reading`: until it lets go the title sees
/// the same pages at `at`.
pub(crate) fn beside(at: usize, len: usize) -> Option<usize> {
    let known = {
        let v = views();
        let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
            return None;
        };
        v.whole.get(&section).map(|&base| (base, offset))
    };
    if let Some((base, offset)) = known {
        return (base != 0).then(|| base + offset as usize);
    }
    let mut v = views_mut();
    let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
        return None;
    };
    let base = match v.whole.get(&section) {
        Some(&base) => base,
        None => {
            let &(bytes, _) = v.sections.get(&section)?;
            // SAFETY: the whole of a section the runtime made; a view the
            // title sees is of it, so its handle is open.
            let base = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, 0, 0, bytes as usize) }.Value as usize;
            if base == 0 {
                tracing::warn!(error = %std::io::Error::last_os_error(), "no view of the title's pages beside its own");
            }
            v.whole.insert(section, base);
            base
        }
    };
    (base != 0).then(|| base + offset as usize)
}

/// Our own address of the 64 KiB page the title sees at `page` ([`beside`]),
/// and every address the title sees it at (0: no more); `None` if the page is
/// in no view of a section, or in very many. While the caller holds
/// `crate::watch::title_memory_reading`.
pub(crate) fn beside_page(page: usize) -> Option<(usize, [usize; 8])> {
    for asked in [false, true] {
        {
            let v = views();
            let (&base, &(bytes, section, offset)) = v.views.range(..=page).next_back()?;
            let within = page.wrapping_sub(base);
            if within >= bytes || !within.is_multiple_of(K64) {
                return None;
            }
            let offset = offset + within as u64;
            if let Some(&whole) = v.whole.get(&section) {
                let mut shown = [0; 8];
                let all = v.pages.get(&(section, offset))?;
                shown.get_mut(..all.len())?.copy_from_slice(all);
                return (whole != 0).then(|| (whole + offset as usize, shown));
            }
        }
        if asked || beside(page, K64).is_none() {
            return None;
        }
    }
    None
}

/// Whether `[at, at + len)` is private memory, all committed and
/// read-write: what [`From::Part`] takes. One question to Windows (it
/// walks the page tables to the end of the pages that share the first
/// one's state: a millisecond in the title's big blocks, so ask when a
/// copy is made, not when it is used).
pub(crate) fn private_whole(at: usize, len: usize) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == mem::MEM_COMMIT
        && info.Type == mem::MEM_PRIVATE
        && info.Protect == mem::PAGE_READWRITE
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= at.saturating_add(len)
}

/// A heap opened on a committed section of the title's pages.
struct PoolHeap(ID3D12Heap);

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for PoolHeap {}

/// The committed sections the runtime made and has not let go, by handle,
/// each with its heap once one was opened ([`place_in_pool`]). Taken after
/// [`VIEWS`] where both are (as the runtime's calls take them).
static POOL_HEAPS: std::sync::Mutex<BTreeMap<usize, Option<PoolHeap>>> = std::sync::Mutex::new(BTreeMap::new());

fn pool_heaps() -> std::sync::MutexGuard<'static, BTreeMap<usize, Option<PoolHeap>>> {
    POOL_HEAPS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether view memory is placed through its section
/// (`VEXPORT_INPLACE_PAGE_POOL`): the strategy is on, `[at, at + len)` is
/// one run of a section ([`Cover::Run`]), that section is known
/// (`section`: its bytes and whether made committed) and committed, and the
/// run lies inside it. The section and the offset of `at` in it.
fn pool_way(on: bool, cover: Cover, section: Option<(u64, bool)>, len: u64) -> Option<(usize, u64)> {
    let (true, Cover::Run(handle, offset), Some((bytes, true))) = (on, cover, section) else {
        return None;
    };
    (offset.checked_add(len.max(1))? <= bytes).then_some((handle, offset))
}

/// [`pool_way`] of `[at, at + len)` by the views as they are now; `on` is
/// asked only for view memory of a committed section.
fn pool_run(at: usize, len: usize, on: impl FnOnce() -> bool) -> Option<(usize, u64)> {
    let v = views();
    let cover = cover_in(&v.views, at, len);
    let Cover::Run(section, _) = cover else {
        return None;
    };
    let known = v.sections.get(&section).copied();
    if !known.is_some_and(|(_, committed)| committed) {
        return None;
    }
    pool_way(on(), cover, known, len as u64)
}

/// Whether `[at, at + len)` still shows the run of the section [`pool_run`]
/// found: a remap since gave the address other pages (or none).
fn still_shows(at: usize, len: usize, (section, offset): (usize, u64)) -> bool {
    cover(at, len) == Cover::Run(section, offset)
}

/// Title memory `[start, start + len)`, which the views show as the bytes
/// of `section` from `offset` on ([`pool_run`]), as a buffer placed in a heap
/// opened on the whole section (once, kept until the runtime lets the
/// section go): the heap is the section's pages, not a view, so the title
/// may unmap and remap its views with it standing, and it locks nothing
/// (the probe's `section`). `Err` with nothing if the section is not one
/// the runtime made committed and still has, or the run is not inside it.
pub(crate) fn place_in_pool(device: &ID3D12Device, section: usize, offset: u64, start: u64, len: u64) -> Result<Placed, Option<windows::core::Error>> {
    let bias = offset % K64 as u64;
    let first = offset - bias;
    let bytes = (bias + len.max(1)).next_multiple_of(K64 as u64);
    let heap = {
        // The views are held while the section's handle is used: the
        // runtime lets a section go ([`title_memory_section_gone`], before
        // it closes the handle) under them.
        let v = views();
        let Some(&(size, true)) = v.sections.get(&section) else {
            return Err(None);
        };
        if first.saturating_add(bytes) > size {
            return Err(None);
        }
        let mut pool = pool_heaps();
        let Some(slot) = pool.get_mut(&section) else {
            return Err(None);
        };
        match slot {
            Some(heap) => heap.0.clone(),
            None => {
                let heap = open(device, From::Section(section)).map_err(Some)?;
                tracing::info!(
                    section = format_args!("{section:#x}"),
                    size,
                    start = format_args!("{start:#x}"),
                    "VEXPORT_INPLACE_PAGE_POOL: a committed section of the title's pages opened as a host heap"
                );
                *slot = Some(PoolHeap(heap.clone()));
                heap
            }
        }
    };
    let buffer = place(device, &heap, first, bytes).map_err(Some)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + bias;
    Ok(Placed { buffer, heap, gpu, bias })
}

fn hr<T>(result: &windows::core::Result<T>) -> String {
    match result {
        Ok(_) => "ok".to_owned(),
        Err(e) => format!("REFUSED {:#010x} ({})", e.code().0, e.message().trim()),
    }
}

/// A queue, a list and a fence of the probe's own on `device`: nothing of
/// the host's submissions is touched.
pub(crate) struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    done: u64,
    event: HANDLE,
}

impl Drop for Rig {
    fn drop(&mut self) {
        // SAFETY: our event.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.event);
        }
    }
}

impl Rig {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Rig> {
        // SAFETY: plain creation of objects of our own.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Rig { device: device.clone(), queue, allocator, list, fence, done: 0, event })
        }
    }

    /// Records with `record`, runs it and waits (ten seconds at most).
    fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> windows::core::Result<()> {
        // SAFETY: our own list and queue, one run at a time.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            record(&self.list);
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.done += 1;
            self.queue.Signal(&self.fence, self.done)?;
            self.fence.SetEventOnCompletion(self.done, self.event)?;
            if WaitForSingleObject(self.event, 10_000).0 != 0 {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            self.device.GetDeviceRemovedReason()
        }
    }

    fn committed(&self, kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE), state, None, &mut buffer)?
        };
        buffer.ok_or_else(windows::core::Error::empty)
    }

    /// What the GPU reads of `size` bytes of `resource` from `offset`.
    pub(crate) fn fetch(&mut self, resource: &ID3D12Resource, offset: u64, size: usize) -> windows::core::Result<Vec<u8>> {
        let back = self.committed(D3D12_HEAP_TYPE_READBACK, size as u64, D3D12_RESOURCE_STATE_COPY_DEST)?;
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(&back, 0, resource, offset, size as u64) })?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds `size` bytes until unmapped.
        unsafe {
            back.Map(0, None, Some(&mut data))?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), size).to_vec();
            back.Unmap(0, None);
            Ok(bytes)
        }
    }

    /// The GPU writes `bytes` at `offset` of `resource` (a copy).
    pub(crate) fn store(&mut self, resource: &ID3D12Resource, offset: u64, bytes: &[u8]) -> windows::core::Result<()> {
        let up = self.committed(D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds the buffer's bytes until unmapped.
        unsafe {
            up.Map(0, None, Some(&mut data))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
            up.Unmap(0, None);
        }
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(resource, offset, &up, 0, bytes.len() as u64) })
    }

    /// A compute shader stores, through a root unordered-access view at
    /// `gpu`, the sum of the buffer's first two words in its third.
    fn shade(&mut self, gpu: u64) -> windows::core::Result<()> {
        const SOURCE: &str = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b : register(u0);\n[RootSignature(RS)]\n[numthreads(1, 1, 1)]\nvoid main() { b.Store(8, b.Load(0) + b.Load(4)); }\n";
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; then the
        // blob's own bytes, which hold the root signature too.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("inplace"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None)?;
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        // SAFETY: an open list of ours; the view names a live buffer.
        self.run(|list| unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, gpu);
            list.Dispatch(1, 1, 1);
        })
    }

    /// Milliseconds the card takes to copy `bytes` of `from` into its own
    /// memory, the best of three.
    fn copy_ms(&mut self, from: &ID3D12Resource, bytes: u64) -> windows::core::Result<f64> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut to: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None, &mut to)?
        };
        let to = to.ok_or_else(windows::core::Error::empty)?;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            // SAFETY: two live buffers of `bytes` bytes or more.
            self.run(|list| unsafe { list.CopyBufferRegion(&to, 0, from, 0, bytes) })?;
            best = best.min(started.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(best)
    }
}

fn fill(at: *mut u8, len: usize, seed: u8) {
    for i in 0..len {
        // SAFETY: the caller's own committed memory of `len` bytes.
        unsafe { at.add(i).write((i as u8).wrapping_mul(31).wrapping_add(seed)) };
    }
}

fn same(at: *const u8, bytes: &[u8]) -> bool {
    // SAFETY: the caller's own committed memory of that length.
    unsafe { std::slice::from_raw_parts(at, bytes.len()) == bytes }
}

/// The process's working set in MB.
fn working_set_mb() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut counters, counters.cb) };
    counters.WorkingSetSize as u64 >> 20
}

/// What the probe found. The lines are the whole account; the flags are
/// what the stages build on.
#[derive(Default)]
pub(crate) struct Probe {
    pub(crate) lines: Vec<String>,
    /// A part of private, write-watched memory opens, a buffer in it shows
    /// the memory's bytes to the GPU, also those the CPU wrote afterwards.
    pub(crate) part_reads: bool,
    /// What the GPU writes there (a copy, and a shader through unordered
    /// access) the CPU reads at the memory's address.
    pub(crate) part_writes: bool,
    /// The same two for a committed section, through a view of it.
    pub(crate) section_reads: bool,
    pub(crate) section_writes: bool,
    /// The section's heap outlives the view: the GPU's write with no view
    /// mapped shows in a view mapped afterwards.
    pub(crate) section_outlives_views: bool,
    /// A section made with `SEC_RESERVE` (as `xmem` makes the page pool)
    /// was refused.
    pub(crate) reserved_section_refused: bool,
}

/// Tries the openings on memory of the probe's own, made the way `xmem`
/// makes title memory, with a queue of its own on `device`; `memory`
/// gives the card's memory account (`Host::video_memory`) where there is
/// one. Nothing of the title's is touched. `mb` is the size of the cost
/// measurement (0 leaves it out).
pub(crate) fn probe(device: &ID3D12Device, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) -> Probe {
    let mut p = Probe::default();
    let mut rig = match Rig::new(device) {
        Ok(rig) => rig,
        Err(e) => {
            p.lines.push(format!("no queue of its own: {e}"));
            return p;
        }
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query that fills our structure.
    let _ = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) };
    p.lines.push(format!(
        "the device: ID3D12Device3 {}, ID3D12Device13 {} (parts of an allocation); cross-adapter row-major textures {}; heap tier {}",
        device.cast::<ID3D12Device3>().is_ok(),
        device.cast::<ID3D12Device13>().is_ok(),
        options.CrossAdapterRowMajorTextureSupported.as_bool(),
        options.ResourceHeapTier.0
    ));
    // SAFETY: memory of the probe's own, made and released here; every
    // address used lies inside it.
    unsafe {
        private(&mut p, &mut rig);
        section(&mut p, &mut rig);
        if mb > 0 {
            cost(&mut p, &mut rig, memory, mb);
        }
    }
    p.lines.push(format!(
        "VERDICT: private memory in place: reads {}, writes {}; the page pool's section in place: reads {}, writes {}, whatever the views do {}; \
         a reserved section is refused {} (the pool must be made committed to be opened)",
        p.part_reads, p.part_writes, p.section_reads, p.section_writes, p.section_outlives_views, p.reserved_section_refused
    ));
    p
}

fn describe(heap: &ID3D12Heap) -> String {
    // SAFETY: a plain query.
    let d = unsafe { heap.GetDesc() };
    format!(
        "heap of {} KiB: type {} (4 = custom), CPU pages {} (3 = write-back), pool {} (1 = the PC's memory), alignment {}, flags {:#x} (0x1 shared, 0x20 cross-adapter, 0x200 write watch, 0x400 shader atomics)",
        d.SizeInBytes >> 10,
        d.Properties.Type.0,
        d.Properties.CPUPageProperty.0,
        d.Properties.MemoryPoolPreference.0,
        d.Alignment,
        d.Flags.0
    )
}

/// Private memory, reserved as `xmem` reserves the title's heaps
/// (committed, read-write, write-watched): a part of it opened.
unsafe fn private(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 64 * K64;
    // SAFETY (the whole function): the allocation below, `SIZE` bytes.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if base.is_null() {
            p.lines.push("private memory: none to try with".to_owned());
            return;
        }
        // The part: 16 pages from the 16th on.
        let (at, bytes) = (base.add(16 * K64), 16 * K64);
        let whole = open(&rig.device, From::Region(base as usize));
        p.lines.push(format!("private memory, the whole allocation (OpenExistingHeapFromAddress): {}", hr(&whole)));
        drop(whole);
        let opened = open(&rig.device, From::Part(at as usize, bytes));
        p.lines.push(format!("private memory, a part of it (OpenExistingHeapFromAddress1): {}", hr(&opened)));
        if let Ok(heap) = &opened {
            p.lines.push(format!("  {}", describe(heap)));
            let placed = place(&rig.device, heap, K64 as u64, 4 * K64 as u64);
            p.lines.push(format!("  a buffer placed in it (cross-adapter, unordered access): {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = at.add(K64);
                fill(memory, 4 * K64, 1);
                let first = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                fill(memory, 4 * K64, 77);
                let second = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                p.part_reads = first && second;
                p.lines.push(format!("  the GPU reads the memory's bytes: {first}; and those the CPU wrote afterwards, with no call in between: {second}"));
                mem::ResetWriteWatch(base.cast(), SIZE);
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x5a).collect();
                let copied = rig.store(buffer, 4096, &new).is_ok() && same(memory.add(4096), &new);
                let (mut found, mut count, mut granularity) = ([0usize; 64], 64usize, 0u32);
                let watched = mem::GetWriteWatch(0, base.cast(), SIZE, found.as_mut_ptr().cast(), &mut count, &mut granularity) == 0;
                memory.cast::<[u32; 3]>().write([40, 2, 0]);
                let shaded = rig.shade(buffer.GetGPUVirtualAddress());
                let shader = shaded.is_ok() && memory.cast::<[u32; 3]>().read()[2] == 42;
                p.part_writes = copied && shader;
                p.lines.push(format!(
                    "  the CPU reads at the memory's address what the GPU wrote: by a copy {copied}; by a shader through unordered access {shader} ({}); \
                     write watching saw {} of the copy's 16 pages{}",
                    hr(&shaded),
                    if watched { count } else { 0 },
                    if watched { "" } else { " (the asking failed)" }
                ));
            }
            // What the title can still do with the pages while the heap stands.
            let mut old = 0;
            let protect_in = mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
            if protect_in {
                mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READWRITE, &mut old);
            }
            let decommit_in = mem::VirtualFree(at.add(9 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            let decommit_out = mem::VirtualFree(base.add(40 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            p.lines.push(format!(
                "  with the heap standing, the title's own calls: read-only inside the part {protect_in}, decommit inside {decommit_in}, decommit outside {decommit_out} \
                 (false inside means the heap must go before the title frees or guards those pages)"
            ));
            drop(placed);
        }
        drop(opened);
        let freed = mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0;
        p.lines.push(format!("  released after the heap went: {freed}"));
    }
}

/// A section and a view of it in a placeholder, as `xmem` maps physical
/// pages: reserved (as it is made today) and committed.
unsafe fn section(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 32 * K64;
    // SAFETY (the whole function): the sections, placeholder and views
    // made below.
    unsafe {
        let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let reserved = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE, 0, SIZE as u32, std::ptr::null());
        if !reserved.is_null() {
            let opened = open(&rig.device, From::Section(reserved as usize));
            p.reserved_section_refused = opened.is_err();
            p.lines.push(format!("a section made reserved, as the page pool is today (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
            drop(opened);
            windows_sys::Win32::Foundation::CloseHandle(reserved);
        }
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, SIZE as u32, std::ptr::null());
        let hole = mem::VirtualAlloc2(process, std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
        if handle.is_null() || hole.is_null() {
            p.lines.push("a committed section: none to try with".to_owned());
            return;
        }
        // Pages 4..12 of the section at the placeholder's start.
        mem::VirtualFree(hole.cast(), 8 * K64, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
        let view = mem::MapViewOfFile3(handle, process, hole.cast(), (4 * K64) as u64, 8 * K64, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
        let opened = open(&rig.device, From::Section(handle as usize));
        p.lines.push(format!("a section made committed (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
        let mut unmapped = false;
        if let (Ok(heap), false) = (&opened, view.Value.is_null()) {
            p.lines.push(format!("  {}", describe(heap)));
            // The section's page 5 is the view's second page.
            let placed = place(&rig.device, heap, 5 * K64 as u64, 2 * K64 as u64);
            p.lines.push(format!("  a buffer placed at the section's offset of a view's pages: {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = hole.add(K64);
                fill(memory, 2 * K64, 3);
                p.section_reads = rig.fetch(buffer, 0, 2 * K64).is_ok_and(|got| same(memory, &got));
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x33).collect();
                p.section_writes = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The guard of `watch.rs`: the view read-only.
                let mut old = 0;
                let guarded = mem::VirtualProtect(memory.cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x44).collect();
                let through = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The view goes; the GPU writes; another view shows it.
                unmapped = mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x55).collect();
                let stored = rig.store(buffer, 0, &new).is_ok();
                let other = mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, (5 * K64) as u32, K64);
                p.section_outlives_views = unmapped && stored && !other.Value.is_null() && same(other.Value.cast(), &new);
                p.lines.push(format!(
                    "  the GPU reads the view's bytes {}; the CPU reads through the view what the GPU wrote {}; the view made read-only under the heap {guarded}, \
                     and the GPU writes it all the same {through}; the view unmapped under the heap {unmapped}, the GPU's write then shows in a view mapped afterwards {}",
                    p.section_reads, p.section_writes, p.section_outlives_views
                ));
                if !other.Value.is_null() {
                    mem::UnmapViewOfFile(other);
                }
            }
        }
        drop(opened);
        if !unmapped && !view.Value.is_null() {
            mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER);
        }
        windows_sys::Win32::Foundation::CloseHandle(handle);
        // The placeholder was split in two: each half is released.
        mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
        mem::VirtualFree(hole.add(8 * K64).cast(), 0, mem::MEM_RELEASE);
    }
}

/// What opening costs, on `mb` MB each of private memory never touched
/// and of a committed section never touched: the time, the working set,
/// the card's account of the PC's memory shared with it; and how fast the
/// card copies out of such a heap against a shared buffer of today's kind.
unsafe fn cost(p: &mut Probe, rig: &mut Rig, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) {
    let bytes = mb << 20;
    let shared = || memory().map_or(0, |m| m[3] >> 20);
    let ms = |speed: Option<f64>| speed.map_or("?".to_owned(), |ms| format!("{ms:.1}"));
    // SAFETY (the whole function): the allocation and the section below.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), bytes, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if !base.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Part(base as usize, bytes));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of private memory never touched: {}; opened in {took:.1} ms; working set {set} -> {} MB; shared with the card {account} -> {} MB; \
                 the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, (bytes as u64 >> 32) as u32, bytes as u32, std::ptr::null());
        if !handle.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Section(handle as usize));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let (set_opened, account_opened) = (working_set_mb(), shared());
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of a committed section never touched: {}; opened in {took:.1} ms; working set {set} -> {set_opened} -> after the card read all of it {} MB; \
                 shared with the card {account} -> {account_opened} -> {} MB; the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            windows_sys::Win32::Foundation::CloseHandle(handle);
        }
        // Today's kind of host copy, for the comparison.
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let made = rig.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(bytes as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        );
        if let (Ok(()), Some(buffer)) = (made, buffer) {
            let speed = rig.copy_ms(&buffer, bytes as u64).ok();
            p.lines.push(format!("cost, for comparison: the card copies {mb} MB out of a shared buffer of today's kind in {} ms", ms(speed)));
        }
    }
}

// The census: which of the title memory that has host copies today could
// be opened, and by which opening.

/// Counts and bytes by kind, in the order of [`KINDS`].
#[derive(Default, Clone, Copy)]
struct Tally([(u64, u64); 6]);

const KINDS: [&str; 6] = [
    "private, committed whole (a part can be opened)",
    "view memory, one run of a section (one placed buffer)",
    "view memory, scattered pages",
    "view memory with unmapped pages",
    "private but not committed whole, or guarded",
    "other",
];

fn kind_of(at: usize, len: usize, known: &mut Vec<(usize, usize)>) -> usize {
    match cover(at, len) {
        Cover::Run(..) => return 1,
        Cover::Scattered => return 2,
        Cover::Holes => return 3,
        Cover::None => {}
    }
    let end = at + len;
    if known.iter().any(|&(from, to)| from <= at && end <= to) {
        return 0;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    if n == 0 {
        return 5;
    }
    let reach = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    if info.Type == mem::MEM_PRIVATE && info.State == mem::MEM_COMMIT && info.Protect == mem::PAGE_READWRITE {
        known.push((info.BaseAddress as usize, reach));
        return if reach >= end { 0 } else { 4 };
    }
    match info.Type {
        mem::MEM_PRIVATE => 4,
        mem::MEM_MAPPED => 3,
        _ => 5,
    }
}

/// The census lines for `spans` (start, bytes, whether a window outside
/// buffers).
fn census_of(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let mut known = Vec::new();
    let (mut buffers, mut windows) = (Tally::default(), Tally::default());
    for &(start, len, window) in spans {
        let kind = kind_of(start as usize, len as usize, &mut known);
        let tally = if window { &mut windows } else { &mut buffers };
        tally.0[kind].0 += 1;
        tally.0[kind].1 += len;
    }
    let mut lines = Vec::new();
    for (name, tally) in [("title buffers", buffers), ("windows outside buffers", windows)] {
        let all = tally.0.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        lines.push(format!("census, {name}: {} of {} MB", all.0, all.1 >> 20));
        for (kind, &(n, bytes)) in KINDS.iter().zip(&tally.0) {
            if n > 0 {
                lines.push(format!("census,   {kind}: {n} of {} MB", bytes >> 20));
            }
        }
    }
    let v = views();
    let (count, bytes) = (v.views.len(), v.views.values().map(|view| view.0 as u64).sum::<u64>());
    let pages = v.views.values().filter(|view| view.0 == K64).count();
    let big = v.views.values().map(|view| view.0).max().unwrap_or(0);
    lines.push(format!(
        "census, the title's views of physical pages: {count} of {} MB; {pages} of them one 64 KiB page; the longest {} MB",
        bytes >> 20,
        big >> 20
    ));
    // (The first few: with `VEXPORT_SECTION_MB` there are thousands, all alike.)
    if v.sections.len() > 8 {
        lines.push(format!(
            "census, {} sections of {} MB in all; the first 8 follow",
            v.sections.len(),
            v.sections.values().map(|s| s.0).sum::<u64>() >> 20
        ));
    }
    for &(bytes, committed) in v.sections.values().take(8) {
        lines.push(format!(
            "census, a section of {} MB, {}",
            bytes >> 20,
            if committed { "committed: it can be opened as one heap" } else { "reserved: refused as a heap until it is made with SEC_COMMIT" }
        ));
    }
    lines
}

/// With [`probe_level`] 2: one part of the title's own private memory
/// (the start of the biggest such title buffer, 4 MiB at most) is opened
/// for a moment, a buffer placed, 64 KiB read by the GPU and compared
/// with what the CPU reads there (the title may be writing it meanwhile:
/// the count of equal bytes is given), and all of it released. While the
/// heap stands (milliseconds) a `VirtualFree` of the title's on those
/// pages would fail.
fn real_part(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let Some(host) = crate::host::host() else {
        return Vec::new();
    };
    let mut known = Vec::new();
    let found = spans
        .iter()
        .filter(|s| !s.2 && s.1 >= 2 * K64 as u64)
        .filter(|s| kind_of(s.0 as usize, s.1 as usize, &mut known) == 0)
        .max_by_key(|s| s.1);
    let Some(&(start, len, _)) = found else {
        return vec!["the title's memory: no title buffer in private, committed memory to try".to_owned()];
    };
    let at = (start as usize).next_multiple_of(K64);
    let bytes = ((start + len) as usize).saturating_sub(at).min(4 << 20) & !(K64 - 1);
    if bytes == 0 || !private_whole(at, bytes) {
        return vec!["the title's memory: the buffer found holds no whole 64 KiB page that is still committed".to_owned()];
    }
    let mut lines = Vec::new();
    let (set, started) = (working_set_mb(), std::time::Instant::now());
    let opened = open(&host.device, From::Part(at, bytes));
    lines.push(format!(
        "the title's memory, {} KiB at {at:#x} (of the title buffer {start:#x}+{len:#x}): {}; in {:.1} ms; working set {set} -> {} MB",
        bytes >> 10,
        hr(&opened),
        started.elapsed().as_secs_f64() * 1000.0,
        working_set_mb()
    ));
    if let Ok(heap) = &opened {
        let placed = place(&host.device, heap, 0, bytes as u64);
        lines.push(format!("  a buffer placed over it: {}", hr(&placed)));
        if let (Ok(buffer), Ok(mut rig)) = (&placed, Rig::new(&host.device)) {
            let mut before = vec![0u8; K64];
            crate::host::copy_mapped(before.as_mut_ptr(), at as *const u8, K64, false);
            let got = rig.fetch(buffer, 0, K64);
            let mut after = vec![0u8; K64];
            crate::host::copy_mapped(after.as_mut_ptr(), at as *const u8, K64, false);
            match got {
                Ok(got) => {
                    let equal = (0..K64).filter(|&i| got[i] == before[i] || got[i] == after[i]).count();
                    let zeros = got.iter().filter(|&&b| b == 0).count();
                    lines.push(format!(
                        "  the GPU read 64 KiB of the title's own bytes: {equal} of {K64} equal to what the CPU read just before or just after ({zeros} of them zero)"
                    ));
                }
                Err(e) => lines.push(format!("  the GPU's read failed: {e}")),
            }
        }
    }
    lines
}

/// Called once a second by the thread that submits, before a submission
/// (`host::sweep`): with [`probe_level`], the probe at the first call, the
/// census (on a thread of its own: it asks Windows about every copy) 30
/// and 150 seconds later.
pub(crate) fn tick() {
    if level() > 0 || one_copy_on() {
        say();
    }
    if probe_level() == 0 {
        return;
    }
    static STARTED: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms().max(1);
    let started = match STARTED.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            let Some(host) = crate::host::host() else {
                return;
            };
            let mb = std::env::var("VEXPORT_INPLACE_PROBE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64usize);
            let took = std::time::Instant::now();
            let probe = probe(&host.device, &|| host.video_memory(), mb.min(1024));
            for line in &probe.lines {
                tracing::info!("in place probe: {line}");
            }
            tracing::info!("in place probe: took {:.0} ms", took.elapsed().as_secs_f64() * 1000.0);
            now
        }
        Err(started) => started,
    };
    let due = match DONE.load(Ordering::Relaxed) {
        0 => now >= started + 30_000,
        1 => now >= started + 150_000,
        _ => false,
    };
    if due {
        let which = DONE.fetch_add(1, Ordering::Relaxed);
        std::thread::spawn(move || {
            let spans = crate::shadow::spans();
            for line in census_of(&spans) {
                tracing::info!("in place {line}");
            }
            if which == 0 && probe_level() >= 2 {
                for line in real_part(&spans) {
                    tracing::info!("in place probe: {line}");
                }
            }
        });
    }
}

#[cfg(test)]
mod texture_tests;

/// One copy of the title's GPU read-only memory, through its committed sections (`VEXPORT_TITLE_ONE_COPY`).
mod one_copy;
pub(crate) use one_copy::{line as one_copy_line, on as one_copy_on, one_copy_for, one_copy_trimmed, trim as one_copy_trim};

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Views as the runtime tells them: a range inside one view, or over
    /// views that continue each other in one section, is one run; over
    /// views from elsewhere it is scattered; over a gap it has holes.
    #[test]
    fn the_views_say_how_much_of_a_range_is_there() {
        const K64: usize = 64 << 10;
        // Addresses nothing has: only the record is asked.
        let at = 0x7ff1_0000_0000_usize;
        for (block, blocks) in [(0, 1), (1, 1), (4, 2)] {
            super::title_memory_view(at + block * K64, blocks * K64, 7, 0);
        }
        let shown = |from: usize, len: usize| super::shown_bytes(at + from, len);
        assert_eq!(shown(0, 8 * K64), Some(4 * K64 as u64));
        assert_eq!(shown(100, K64), Some(K64 as u64));
        assert_eq!(shown(K64 + 100, 2 * K64), Some(K64 as u64 - 100));
        assert_eq!(shown(5 * K64 + 1, 10), Some(10));
        assert_eq!(shown(2 * K64, 2 * K64), None);
        assert_eq!(shown(6 * K64, 2 * K64), None);
        // The same as runs: views that touch are one, cut to the range.
        let runs = |from: usize, len: usize| super::shown_runs(at + from, len);
        assert_eq!(runs(0, 8 * K64), vec![(at, 2 * K64), (at + 4 * K64, 2 * K64)]);
        assert_eq!(runs(100, K64), vec![(at + 100, K64)]);
        assert_eq!(runs(5 * K64 + 1, 10), vec![(at + 5 * K64 + 1, 10)]);
        assert_eq!(runs(2 * K64, 2 * K64), vec![]);
        super::views_gone(at + K64, K64);
        assert_eq!(shown(0, 2 * K64), Some(K64 as u64));
        assert_eq!(runs(0, 2 * K64), vec![(at, K64)]);
        super::views_gone(at, 8 * K64);
        assert_eq!(shown(0, 8 * K64), None);
    }

    #[test]
    fn views_say_what_one_placed_buffer_could_show() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        views.insert(at, (4 * K64, 9, 16 * K64 as u64));
        // Continues the first in the section.
        views.insert(at + 4 * K64, (2 * K64, 9, 20 * K64 as u64));
        // Follows in address, from elsewhere in the section.
        views.insert(at + 6 * K64, (K64, 9, 3 * K64 as u64));
        // After a gap of one page.
        views.insert(at + 8 * K64, (K64, 9, 4 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 2 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 5 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at, 7 * K64), Cover::Scattered);
        assert_eq!(cover_in(&views, at + 6 * K64, 3 * K64), Cover::Holes);
        assert_eq!(cover_in(&views, at + 7 * K64, K64), Cover::None);
        assert_eq!(cover_in(&views, at - K64, 2 * K64), Cover::None);
    }

    /// The stretch around a run: views on both sides that follow in memory
    /// and in the section, up to a view from elsewhere or a gap.
    #[test]
    fn a_stretch_is_the_views_around_a_run_that_follow_in_the_section() {
        let mut views = BTreeMap::new();
        let at = 0x7_2000_0000usize;
        // From elsewhere in the section, just below.
        views.insert(at - K64, (K64, 9, 40 * K64 as u64));
        for (k, n) in [(0usize, 2usize), (2, 3), (5, 1)] {
            views.insert(at + k * K64, (n * K64, 9, ((10 + k) * K64) as u64));
        }
        // Next in memory, of another section; then a gap.
        views.insert(at + 6 * K64, (K64, 8, 16 * K64 as u64));
        views.insert(at + 8 * K64, (K64, 9, 18 * K64 as u64));
        let whole = Some((at, 6 * K64, 9, 10 * K64 as u64));
        assert_eq!(stretch_in(&views, at + 3 * K64 + 5, 10), whole);
        assert_eq!(stretch_in(&views, at, 6 * K64), whole);
        assert_eq!(stretch_in(&views, at + 5 * K64, 2 * K64), None, "into the other section");
        assert_eq!(stretch_in(&views, at + 6 * K64, K64), Some((at + 6 * K64, K64, 8, 16 * K64 as u64)));
        assert_eq!(stretch_in(&views, at + 7 * K64, K64), None, "the gap");
    }

    /// A window cut to the run its ask lies in: the stretch around the ask, within the window, holding the ask; none
    /// for an ask across two places or in a section not made committed.
    #[test]
    fn a_window_is_cut_to_the_run_of_its_ask() {
        let mut views = BTreeMap::new();
        let at = 0x7_2000_0000usize;
        let k = K64 as u64;
        // Window [at, at + 8 pages): pages 0-2 one run of section 9, 3-5 of section 8, 6-7 of section 7 (not
        // committed).
        views.insert(at, (3 * K64, 9, 10 * k));
        views.insert(at + 3 * K64, (3 * K64, 8, 0));
        views.insert(at + 6 * K64, (2 * K64, 7, 0));
        let sections = BTreeMap::from([(9, (64 * k, true)), (8, (64 * k, true)), (7, (64 * k, false))]);
        let (lo, hi) = (at as u64, at as u64 + 8 * k);
        let a = at as u64;
        assert_eq!(run_within_in(&views, &sections, a + 100, a + 200, lo, hi), Some((a, 3 * k)));
        assert_eq!(run_within_in(&views, &sections, a + 4 * k, a + 5 * k, lo, hi), Some((a + 3 * k, 3 * k)));
        // Cut to the window: a window starting inside the run.
        assert_eq!(run_within_in(&views, &sections, a + 2 * k, a + 2 * k + 8, a + k, hi), Some((a + k, 2 * k)));
        assert_eq!(run_within_in(&views, &sections, a + 2 * k, a + 4 * k, lo, hi), None, "two places");
        assert_eq!(run_within_in(&views, &sections, a + 6 * k, a + 7 * k, lo, hi), None, "not committed");
        assert_eq!(run_within_in(&views, &sections, a + 9 * k, a + 10 * k, lo, hi), None, "no view");
    }

    /// What the runtime forgets when memory is mapped anew.
    #[test]
    fn remapped_memory_forgets_its_views() {
        let at = 0x7_4000_0000usize;
        title_memory_view(at, 4 * K64, 77, 0);
        title_memory_view(at + 4 * K64, K64, 77, 4 * K64 as u64);
        assert_eq!(cover(at, 5 * K64), Cover::Run(77, 0));
        // One page inside the first view goes: the whole view is forgotten
        // (the runtime maps and tells again what stays of it).
        views_gone(at + K64, K64);
        assert_eq!(cover(at, K64), Cover::None);
        assert_eq!(cover(at + 4 * K64, K64), Cover::Run(77, 4 * K64 as u64));
        views_gone(at + 4 * K64, K64);
        assert_eq!(cover(at + 4 * K64, K64), Cover::None);
    }

    /// Only private memory committed whole, read-write, is taken for a part.
    #[test]
    fn only_private_memory_committed_whole_is_a_part() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE, mem::PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert!(!private_whole(base as usize, K64), "reserved only");
            mem::VirtualAlloc(base.cast(), 4 * K64, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(private_whole(base as usize, 4 * K64));
            assert!(private_whole(base as usize + K64, 2 * K64));
            assert!(!private_whole(base as usize, 5 * K64), "reaches into the reserved half");
            let mut old = 0;
            mem::VirtualProtect(base.cast(), K64, mem::PAGE_READONLY, &mut old);
            assert!(!private_whole(base as usize, 2 * K64), "a guarded page");
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    pub(crate) fn warp() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: plain DXGI queries and device creation on the software
        // adapter; a card is never opened.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                return None;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    /// The probe, whole, on the software adapter: the same calls the card
    /// gets. The runtime's and the kernel's rules hold there; the card's
    /// driver is what a run with `VEXPORT_INPLACE_PROBE=1` adds.
    #[test]
    fn warp_probe_opens_title_like_memory_and_the_gpu_sees_its_bytes() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            eprintln!("no ID3D12Device13 here: parts of an allocation cannot be opened");
            return;
        }
        let probe = probe(&device, &|| None, 4);
        for line in &probe.lines {
            eprintln!("in place probe: {line}");
        }
        assert!(probe.part_reads, "the GPU reads private memory in place");
        assert!(probe.part_writes, "GPU writes land in private memory");
        assert!(probe.section_reads && probe.section_writes, "a committed section in place");
        assert!(probe.section_outlives_views, "the section's heap does not depend on views");
        assert!(probe.reserved_section_refused, "a reserved section is refused");
    }

    /// Stage 1's own call on the software adapter: a title buffer that
    /// begins and ends off the 64 KiB lines is placed over its pages, the
    /// GPU reads the buffer's bytes at the offset the views use, and its
    /// write lands at the title's address. Memory that is not committed
    /// whole is turned down without asking the host.
    #[test]
    fn warp_a_title_buffer_in_place_shows_its_bytes_at_its_offset() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
            let (start, len) = (base as u64 + K64 as u64 + 0x1230, 2 * K64 as u64 + 5);
            let placed = place_part(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x1230);
            assert_eq!(placed.gpu, placed.buffer.GetGPUVirtualAddress() + 0x1230);
            assert_eq!(placed.buffer.GetDesc().Width, 3 * K64 as u64, "the pages that hold the buffer");
            let mut rig = Rig::new(&device).unwrap();
            fill(start as *mut u8, len as usize, 7);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(same(start as *const u8, &got), "the GPU reads the title buffer's bytes");
            rig.store(&placed.buffer, placed.bias + 16, &[0xa5; 64]).unwrap();
            assert!(same((start + 16) as *const u8, &[0xa5; 64]), "the GPU's write is at the title's address");
            drop(placed);
            // Half of it decommitted: turned down, the host not asked.
            // The heap lets go of the pages a moment after its last
            // reference, if the adapter is busy with other tests' work.
            let gone = (0..500).any(|_| {
                let done = mem::VirtualFree(base.add(2 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
                if !done {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                done
            });
            assert!(gone, "the heap keeps the pages");
            assert!(matches!(place_part(&device, start, len), Err(None)));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    /// `VEXPORT_INPLACE_PAGE_POOL`'s decision: only with the strategy on, for
    /// one run of a section, known and made committed, and inside it.
    #[test]
    fn page_pool_views_are_placed_only_with_the_switch_and_a_committed_section() {
        let run = Cover::Run(9, 3 * K64 as u64);
        let committed = Some((8 * K64 as u64, true));
        assert_eq!(pool_way(true, run, committed, 2 * K64 as u64), Some((9, 3 * K64 as u64)));
        assert_eq!(pool_way(true, run, committed, 5 * K64 as u64), Some((9, 3 * K64 as u64)), "to the section's end");
        assert_eq!(pool_way(false, run, committed, 2 * K64 as u64), None, "the switch off");
        assert_eq!(pool_way(true, run, Some((8 * K64 as u64, false)), 2 * K64 as u64), None, "a reserved section (Windows)");
        assert_eq!(pool_way(true, run, None, 2 * K64 as u64), None, "a section the runtime did not tell of");
        assert_eq!(pool_way(true, run, committed, 5 * K64 as u64 + 1), None, "past the section's end");
        for cover in [Cover::None, Cover::Holes, Cover::Scattered] {
            assert_eq!(pool_way(true, cover, committed, K64 as u64), None, "{cover:?}");
        }
        // By the views: the strategy is asked only for view memory of a
        // committed section.
        let at = 0x7_9000_0000usize;
        let (reserved, open) = (0x7_9000_0001usize, 0x7_9000_0003usize);
        title_memory_section(reserved, 4 * K64 as u64, false);
        title_memory_section(open, 4 * K64 as u64, true);
        title_memory_view(at, 2 * K64, reserved, 0);
        title_memory_view(at + 4 * K64, 2 * K64, open, 2 * K64 as u64);
        let asked = std::cell::Cell::new(0);
        let on = || {
            asked.set(asked.get() + 1);
            true
        };
        assert_eq!(pool_run(at, K64, on), None, "reserved");
        assert_eq!(pool_run(at + 2 * K64, K64, on), None, "no view");
        assert_eq!(asked.get(), 0);
        assert_eq!(pool_run(at + 4 * K64 + 16, K64, on), Some((open, 2 * K64 as u64 + 16)));
        assert_eq!(pool_run(at + 4 * K64, 3 * K64, on), None, "past the view: holes");
        assert_eq!(asked.get(), 1);
        assert_eq!(pool_run(at + 4 * K64, K64, || false), None, "the switch off");
        assert!(still_shows(at + 4 * K64 + 16, K64, (open, 2 * K64 as u64 + 16)));
        // The title maps other pages there: what was found is not shown.
        views_gone(at + 4 * K64, 2 * K64);
        assert!(!still_shows(at + 4 * K64 + 16, K64, (open, 2 * K64 as u64 + 16)));
        title_memory_view(at + 4 * K64, 2 * K64, open, 0);
        assert!(!still_shows(at + 4 * K64 + 16, K64, (open, 2 * K64 as u64 + 16)), "other pages of the same section");
        views_gone(at, 8 * K64);
        title_memory_section_gone(reserved);
        title_memory_section_gone(open);
        assert!(!pool_heaps().contains_key(&open));
    }

    /// A view of a section made committed (as `xmem` makes the page pool
    /// under Wine), told as the runtime tells it, placed through the
    /// section on the software adapter: the GPU reads the view's bytes at
    /// the buffer's offset and its write shows in the view; a second run of
    /// the section is placed in the same heap; the title's view may go with
    /// the heap standing, and what it showed is then no longer the view's
    /// (`still_shows`); once the runtime lets the section go nothing more is
    /// placed in it.
    #[test]
    fn warp_a_view_of_a_committed_section_is_placed_through_the_section() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        // SAFETY (the whole test): the section and the views made here.
        unsafe {
            let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
            let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, 8 * K64 as u32, std::ptr::null());
            assert!(!handle.is_null());
            let section = handle as usize;
            title_memory_section(section, 8 * K64 as u64, true);
            // Pages 2..6 of the section, as the title would see them.
            let view = mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, (2 * K64) as u32, 4 * K64);
            assert!(!view.Value.is_null());
            let at = view.Value as usize;
            title_memory_view(at, 4 * K64, section, 2 * K64 as u64);
            let (start, len) = (at + K64 + 0x230, 2 * K64 + 9);
            let run = pool_run(start, len, || true).expect("one run of a committed section");
            assert_eq!(run, (section, 3 * K64 as u64 + 0x230));
            let placed = place_in_pool(&device, run.0, run.1, start as u64, len as u64).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x230);
            assert_eq!(placed.buffer.GetDesc().Width, 3 * K64 as u64, "the section's pages that hold it");
            let mut rig = Rig::new(&device).unwrap();
            fill(start as *mut u8, len, 11);
            let got = rig.fetch(&placed.buffer, placed.bias, len).unwrap();
            assert!(same(start as *const u8, &got), "the GPU reads the view's bytes");
            rig.store(&placed.buffer, placed.bias + 64, &[0x3c; 128]).unwrap();
            assert!(same((start + 64) as *const u8, &[0x3c; 128]), "the GPU's write shows in the view");
            // Another run of the same section: the heap opened once.
            let other = place_in_pool(&device, section, 2 * K64 as u64, at as u64, 100).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(other.heap.as_raw(), placed.heap.as_raw(), "one heap a section");
            assert!(still_shows(start, len, run));
            // The title unmaps its view (the heap is the section's, not the
            // view's) and the runtime forgets it: the run is not shown there.
            assert!(mem::UnmapViewOfFile(view) != 0, "the title's view can be unmapped under the heap");
            views_gone(at, 4 * K64);
            assert!(!still_shows(start, len, run));
            assert_eq!(pool_run(start, len, || true), None);
            // Past the section's end: turned down without asking the host.
            assert!(matches!(place_in_pool(&device, section, 7 * K64 as u64, 0, 2 * K64 as u64), Err(None)));
            drop((placed, other));
            title_memory_section_gone(section);
            assert!(matches!(place_in_pool(&device, section, 0, 0, K64 as u64), Err(None)), "a section let go");
            windows_sys::Win32::Foundation::CloseHandle(handle);
        }
    }

    /// The census names each kind of memory.
    #[test]
    fn census_tells_private_memory_from_views() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as u64;
            let view = 0x7_8000_0000u64;
            title_memory_view(view as usize, 2 * K64, 5, 0);
            title_memory_view(view as usize + 2 * K64, K64, 5, 9 * K64 as u64);
            let lines = census_of(&[(base, 2 * K64 as u64, false), (base + 4 * K64 as u64, K64 as u64, true), (view, K64 as u64, true), (view, 3 * K64 as u64, false)]);
            let text = lines.join("\n");
            assert!(text.contains("census, title buffers: 2 of"), "{text}");
            assert!(text.contains("census,   private, committed whole (a part can be opened): 1 of"), "{text}");
            assert!(text.contains("census,   view memory, scattered pages: 1 of"), "{text}");
            assert!(text.contains("census,   view memory, one run of a section (one placed buffer): 1 of"), "{text}");
            views_gone(view as usize, 3 * K64);
            mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }
}
