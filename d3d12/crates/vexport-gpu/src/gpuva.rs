//! The title's own GPU addresses on the PC: `VEXPORT_GPU_VA_CLAIM=1` (off by default).
//!
//! On the console a title's GPU address *is* its CPU address (`XBOX_UNIFIED_MEMORY_RESEARCH.md` 2.3: public Microsoft
//! code passes `XMemAlloc`'s pointer to `CreatePlacedResourceX` as the GPU address). On the PC the driver chooses
//! every GPU address, so this runtime translates each title address it meets (root views, descriptors, the shaders'
//! page directory). The research found, and measured on the RTX 5070 Ti with driver 621.24 (Part 1.2, 1.3, 1.14),
//! that D3D12 can put a buffer at a GPU address of our choosing: `ID3D12DeviceTools::SetNextAllocationAddress`
//! ("Recreate At GPUVA", Agility SDK 1.618 and later, no developer mode needed for the per-allocation call). That is
//! step 4.1 of its Part 4: give the host's GPU copies the title's addresses, and the translation goes.
//!
//! This module is the base of that step, and changes nothing until something maps into it:
//!
//! - [`Tools`]: the device's `ID3D12DeviceTools` (not in the `windows` crate), where `RecreateAtTier` is 1 or more.
//! - [`refused`]: the addresses that remove the device instead of failing (4 KiB alignment, 2^44 and up, 2^40 and
//!   up for reserved buffers, the driver's own bands [0, 128 MiB) and [4 GiB, 12 GiB)), checked before any is asked.
//! - [`place_at`]: set-and-create on one thread, as the setting is per thread and taken by the thread's next
//!   creation, with the result checked against the address asked; the last placement is kept for the
//!   device-removed report ([`log_last`]).
//! - **The claim** ([`claim`]): one reserved buffer per title range, made right after the device, so the driver keeps
//!   its own allocations out of the range (measured: 457 and 622 later driver allocations, none inside). Asking for
//!   an address the driver already used succeeds and silently aliases its pages, so nothing is ever placed at a
//!   title address outside a claim. A claim takes no memory until tiles are mapped into it.
//! - [`title_range`]: with the claim on, xmem hands out title addresses only inside the claimed ranges
//!   (vexport-hle `xmem.rs` `address_range`), so every page the title maps has a GPU address the same as its own.
//! - [`map`]: maps 64 KiB tiles of a heap at title addresses in a claim (`UpdateTileMappings`), as the console maps
//!   physical pages (`XMemMapPhysicalPages`, `CopyPageMappingsBatchX`): one tile at several addresses is one page at
//!   several addresses (measured, 1.3). Contiguous runs cost ~0.1-0.9 µs a tile; scattered ones 7-36 µs the first
//!   time: map runs, batched.
//!
//! Next (not built yet): the card sides of title buffer copies made as tiles of the claim at their title address
//! (`Shadow::new` and its creators), checked against the translation (`Shadow::gpu(addr) == addr`); then root views
//! and descriptors without lookups; then the shaders' directory replaced by one raw view per 4 GiB of claim.
//!
//! Ranges, chosen from what the research's address sweep accepted (1.14) and kept clear of what removed the device:
//! 32-bit title memory in [512 MiB, 4 GiB) (the title's 32-bit graphics heap at 0x34310000 lies in it); wider title
//! memory in [64 GiB, 64 GiB + `VEXPORT_GPU_VA_CLAIM_GB`) (64 by default; reserved buffers must end at or below
//! 2^40 on this driver, and the space below 2^40 is shared with the driver and the runtime's own reserved textures,
//! ~960 GiB in all, and running it out removes the device). Measured on one NVIDIA card and driver only; AMD and Intel
//! are not known (research Part 6, item 2 and 3), hence off by default.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::{GUID, IUnknown, Interface};

/// The tile and allocation unit: 64 KiB, the console's physical page, D3D12's tile and the alignment a chosen
/// address must have (4 KiB alignment removes the device, 1.2).
pub(crate) const TILE: u64 = 64 << 10;
const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Where 32-bit title memory goes with the claim on.
pub(crate) const LOW: (u64, u64) = (512 * MIB, 4 * GIB);
/// Where the rest of title memory starts with the claim on.
const WIDE_BASE: u64 = 64 * GIB;
/// Reserved buffers must end at or below this (above, the GPU hangs on first access, 1.3).
const RESERVED_TOP: u64 = 1 << 40;
/// Any chosen address must end at or below this (above, the device is removed, 1.2).
const TOP: u64 = 1 << 44;

/// Whether the claim is asked for: `VEXPORT_GPU_VA_CLAIM=1`. Read once; xmem and the device must agree for the
/// whole run, so it is not one of the switches `VEXPORT_AB` turns by turns.
pub fn claim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VEXPORT_GPU_VA_CLAIM"))
}

/// Whether card sides of title memory are made at the title's own addresses, one committed buffer each
/// (`VEXPORT_GPU_VA_SAME=1`; off by default): research 4.1's first piece. Title memory is kept in the claim's
/// ranges as with `VEXPORT_GPU_VA_CLAIM` ([`title_range`]), but nothing is reserved there (a buffer cannot be made
/// over a reservation): each card side asks for its own address ([`at_title`]) and falls back to the driver's choice
/// where it cannot have it. Read once, as the claim.
pub fn same_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VEXPORT_GPU_VA_SAME"))
}

/// The wide claim's length, `VEXPORT_GPU_VA_CLAIM_GB` (default 64, at most 512: it must end by 1 TiB, measured
/// accepted up to 512 GiB at 512 GiB), rounded to whole GiB.
fn wide_len() -> u64 {
    static LEN: OnceLock<u64> = OnceLock::new();
    *LEN.get_or_init(|| {
        let gb = std::env::var("VEXPORT_GPU_VA_CLAIM_GB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64);
        gb.clamp(1, (RESERVED_TOP - WIDE_BASE) / GIB) * GIB
    })
}

/// The ranges claimed: `[start, end)`, the 32-bit one first.
pub(crate) fn ranges() -> [(u64, u64); 2] {
    [LOW, (WIDE_BASE, WIDE_BASE + wide_len())]
}

/// Where title memory allowed in `[lowest, highest]` (inclusive, as `MEM_ADDRESS_REQUIREMENTS` has it) is handed
/// out with the claim on: the claimed range inside it, as `(lowest, highest)` inclusive; None with the claim off, or
/// where no claimed range lies wholly inside (the title's own limits are kept then, and that memory keeps
/// translated GPU addresses).
pub fn title_range(lowest: usize, highest: usize) -> Option<(usize, usize)> {
    if !claim_on() && !same_on() {
        return None;
    }
    title_range_in(&ranges(), lowest as u64, highest as u64).map(|(a, b)| (a as usize, b as usize))
}

fn title_range_in(ranges: &[(u64, u64)], lowest: u64, highest: u64) -> Option<(u64, u64)> {
    ranges.iter().find(|&&(start, end)| lowest <= start && end - 1 <= highest).map(|&(start, end)| (start, end - 1))
}

/// Why a buffer of `len` bytes at GPU address `va` must not be asked for, or None if it may. Each reason is one the
/// research saw remove the device (`DXGI_ERROR_DRIVER_INTERNAL_ERROR`) or hang the GPU on this driver, rather than
/// fail: so it is checked here, never tried.
pub(crate) fn refused(va: u64, len: u64, reserved: bool) -> Option<&'static str> {
    let Some(end) = va.checked_add(len) else { return Some("past the end of the address space") };
    if len == 0 {
        return Some("empty");
    }
    if va % TILE != 0 || len % TILE != 0 {
        return Some("not 64 KiB aligned");
    }
    if end > TOP {
        return Some("at or above 2^44");
    }
    if reserved && end > RESERVED_TOP {
        return Some("a reserved buffer at or above 2^40 (hangs the GPU)");
    }
    let overlaps = |a: u64, b: u64| va < b && a < end;
    if overlaps(0, 128 * MIB) {
        return Some("in the driver's own low band [0, 128 MiB)");
    }
    if overlaps(4 * GIB, 12 * GIB) {
        return Some("in the driver's own band [4 GiB, 12 GiB)");
    }
    None
}

/// `ID3D12DeviceTools` (d3d12.h, Agility SDK 1.618 and later): IUnknown and one method.
const IID_DEVICE_TOOLS: GUID = GUID::from_u128(0x2ea68e9c_19c3_4e47_a109_6cdadff0aca9);

#[repr(C)]
struct ToolsVtbl {
    unknown: [usize; 3],
    set_next_allocation_address: unsafe extern "system" fn(this: *mut core::ffi::c_void, va: u64),
}

/// The device's tools interface, where it places allocations at chosen addresses.
#[derive(Clone)]
pub(crate) struct Tools(IUnknown);

// SAFETY: a free-threaded COM object of the device (D3D12 objects are); the setting it holds is per thread.
unsafe impl Send for Tools {}
// SAFETY: as above.
unsafe impl Sync for Tools {}

impl Tools {
    /// The device's tools, where the runtime loaded supports placing at chosen addresses (`RecreateAtTier` 1 or
    /// more); None otherwise (an Agility SDK older than 1.618, or a driver without the feature).
    pub(crate) fn of(device: &ID3D12Device) -> Option<Tools> {
        let mut o20 = D3D12_FEATURE_DATA_D3D12_OPTIONS20::default();
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS20, (&raw mut o20).cast(), size_of_val(&o20) as u32)
        };
        if asked.is_err() || o20.RecreateAtTier.0 < D3D12_RECREATE_AT_TIER_1.0 {
            return None;
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: QueryInterface into a pointer of ours, owned by the IUnknown made from it.
        unsafe {
            device.query(&IID_DEVICE_TOOLS, &mut raw).ok().ok()?;
            (!raw.is_null()).then(|| Tools(IUnknown::from_raw(raw)))
        }
    }

    /// Sets the address the calling thread's next creation takes.
    fn set_next(&self, va: u64) {
        let this = self.0.as_raw();
        // SAFETY: `this` is a live ID3D12DeviceTools; its vtable has the method after IUnknown's three.
        unsafe {
            let vtbl = *(this as *const *const ToolsVtbl);
            ((*vtbl).set_next_allocation_address)(this, va)
        }
    }
}

/// The last address asked for and its length, for the device-removed report.
static LAST: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// Makes a resource at GPU address `va` (`len` bytes; `reserved`: a reserved buffer): sets the address, then calls
/// `create` on the same thread, which must make exactly one object. Refused without asking where [`refused`] says
/// so. The result is checked: a resource that is not at `va` (the setting taken by another creation, or not applied)
/// is an error, and the resource is dropped.
pub(crate) fn place_at(
    tools: &Tools,
    va: u64,
    len: u64,
    reserved: bool,
    create: impl FnOnce() -> windows::core::Result<ID3D12Resource>,
) -> Result<ID3D12Resource, String> {
    if let Some(why) = refused(va, len, reserved) {
        return Err(format!("{va:#x} + {len:#x}: {why}"));
    }
    LAST.0.store(va, Ordering::Relaxed);
    LAST.1.store(len, Ordering::Relaxed);
    tools.set_next(va);
    let made = create().map_err(|e| format!("{va:#x} + {len:#x}: {e}"))?;
    // SAFETY: a plain query of a live resource.
    let got = unsafe { made.GetGPUVirtualAddress() };
    if got != va {
        // A creation that did not take the setting leaves it for the thread's next one: take it back to the
        // driver's choice is not possible, so say so loudly; the next creation on this thread may land at `va`.
        tracing::error!(asked = format_args!("{va:#x}"), got = format_args!("{got:#x}"), "a GPU address not taken");
        return Err(format!("asked {va:#x}, got {got:#x}"));
    }
    Ok(made)
}

/// Logs the last chosen address asked for (from the device-removed report: a wrong address removes the device
/// rather than failing, 1.2).
pub(crate) fn log_last() {
    let (va, len) = (LAST.0.load(Ordering::Relaxed), LAST.1.load(Ordering::Relaxed));
    if len != 0 {
        tracing::error!(
            va = format_args!("{va:#x}"),
            len = format_args!("{len:#x}"),
            "the last GPU address asked for (VEXPORT_GPU_VA_CLAIM); unset it if the device was removed at the start"
        );
    }
}

/// One claimed range: a reserved buffer at the range's own address.
pub(crate) struct Claim {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) buffer: ID3D12Resource,
}

static CLAIMS: Mutex<Vec<Claim>> = Mutex::new(Vec::new());
static TOOLS: OnceLock<Option<Tools>> = OnceLock::new();

/// Makes a reserved buffer at each of `ranges` with `tools`. Stops at the first refused or failed one and returns
/// what was made, with the reason.
pub(crate) fn claim_ranges(
    device: &ID3D12Device,
    tools: &Tools,
    ranges: &[(u64, u64)],
) -> (Vec<Claim>, Option<String>) {
    let mut made = Vec::new();
    for &(start, end) in ranges {
        let len = end - start;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: len,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let placed = place_at(tools, start, len, true, || {
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: a plain creation with a description of ours.
            unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)? };
            buffer.ok_or_else(windows::core::Error::empty)
        });
        match placed {
            Ok(buffer) => made.push(Claim { start, end, buffer }),
            Err(why) => return (made, Some(why)),
        }
    }
    (made, None)
}

/// Claims the title's ranges ([`ranges`]) on the host device, right after it is made and before anything else is
/// allocated on it, if `VEXPORT_GPU_VA_CLAIM=1`. Says what it did once. Where the feature is missing the claim is
/// skipped and the title's addresses stay translated as before (xmem's ranges stay restricted, which is harmless).
pub(crate) fn claim(device: &ID3D12Device) {
    if same_on() {
        let tools = TOOLS.get_or_init(|| Tools::of(device));
        tracing::info!(
            can = tools.is_some(),
            claim_skipped = claim_on(),
            "card sides of title memory at the title's own GPU addresses (VEXPORT_GPU_VA_SAME); nothing reserved"
        );
        return;
    }
    if !claim_on() {
        return;
    }
    let tools = TOOLS.get_or_init(|| Tools::of(device));
    let Some(tools) = tools else {
        tracing::warn!(
            "VEXPORT_GPU_VA_CLAIM=1: the D3D12 runtime or driver cannot place at chosen GPU addresses \
             (RecreateAtTier 0; Agility SDK 1.618 or later needed in the D3D12 folder): nothing claimed"
        );
        return;
    };
    let started = std::time::Instant::now();
    let (made, failed) = claim_ranges(device, tools, &ranges());
    // SAFETY: a plain query.
    if let Err(e) = unsafe { device.GetDeviceRemovedReason() } {
        log_last();
        tracing::error!("VEXPORT_GPU_VA_CLAIM=1 removed the device ({e}): this driver holds part of the range; unset it");
    }
    let said: Vec<String> = made.iter().map(|c| format!("[{:#x}, {:#x})", c.start, c.end)).collect();
    match failed {
        None => tracing::info!(
            ranges = said.join(" "),
            ms = format_args!("{:.2}", started.elapsed().as_secs_f64() * 1e3),
            "the title's GPU addresses claimed (VEXPORT_GPU_VA_CLAIM): title memory gets the same GPU address as its own"
        ),
        Some(why) => tracing::warn!(made = said.join(" "), "the title's GPU address claim stopped: {why}"),
    }
    CLAIMS.lock().unwrap_or_else(|e| e.into_inner()).extend(made);
}

/// Buffers made at title addresses ([`at_title`]) that may still hold them: start → (end, a reference of ours). One
/// whose only reference is ours is gone for everyone else and is let go, which frees its addresses.
static PLACED: Mutex<std::collections::BTreeMap<u64, (u64, ID3D12Resource)>> = Mutex::new(std::collections::BTreeMap::new());

/// Made at the title's address, and made elsewhere (address refused, taken, or not had).
pub(crate) static SAME: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// References to `object` (one AddRef and its Release).
fn references(object: &ID3D12Resource) -> u32 {
    let unknown: &IUnknown = object.into();
    let raw = unknown.as_raw();
    // SAFETY: a live COM object: one reference more, then that one back.
    unsafe {
        let vtable = Interface::vtable(unknown);
        (vtable.AddRef)(raw);
        (vtable.Release)(raw)
    }
}

/// Lets go of placed buffers nobody else holds.
fn sweep(placed: &mut std::collections::BTreeMap<u64, (u64, ID3D12Resource)>) {
    placed.retain(|_, (_, buffer)| references(buffer) > 1);
}

/// Whether `[start, end)` overlaps one of `placed`.
fn overlaps(placed: &std::collections::BTreeMap<u64, (u64, ID3D12Resource)>, start: u64, end: u64) -> bool {
    placed.range(..end).next_back().is_some_and(|(_, &(e, _))| e > start)
}

/// A buffer of `len` bytes made by `create` at GPU address `va` (a title address), with `VEXPORT_GPU_VA_SAME` on:
/// None if the switch is off, the feature is missing, `va` is not 64 KiB aligned or in a band [`refused`] keeps
/// out, a buffer of ours still holds part of it, or the creation did not land there (the caller makes it anywhere).
pub(crate) fn at_title(
    va: u64,
    len: u64,
    create: impl FnOnce() -> windows::core::Result<ID3D12Resource>,
) -> Option<ID3D12Resource> {
    if !same_on() {
        return None;
    }
    let tools = TOOLS.get().and_then(Option::as_ref)?;
    let mut placed = PLACED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(buffer) = at_title_in(tools, &mut placed, va, len, create) else {
        SAME[1].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let n = SAME[0].fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_power_of_two() && n >= 1024 {
        tracing::info!(
            at_title = n,
            elsewhere = SAME[1].load(Ordering::Relaxed),
            live = placed.len(),
            "card sides at the title's own GPU address (VEXPORT_GPU_VA_SAME)"
        );
    }
    Some(buffer)
}

/// [`at_title`] with `tools` and the buffers placed so far, `placed`.
fn at_title_in(
    tools: &Tools,
    placed: &mut std::collections::BTreeMap<u64, (u64, ID3D12Resource)>,
    va: u64,
    len: u64,
    create: impl FnOnce() -> windows::core::Result<ID3D12Resource>,
) -> Option<ID3D12Resource> {
    let span = len.div_ceil(TILE) * TILE;
    if refused(va, span, false).is_some() {
        return None;
    }
    sweep(placed);
    if overlaps(placed, va, va + span) {
        return None;
    }
    let buffer = place_at(tools, va, span, false, create).ok()?;
    placed.insert(va, (va + span, buffer.clone()));
    Some(buffer)
}

/// The claim holding `[va, va + len)`, as (its buffer, the offset of `va` in it).
#[allow(dead_code)] // For the next step: card sides of title copies as tiles of the claim.
pub(crate) fn claimed(va: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
    let claims = CLAIMS.lock().unwrap_or_else(|e| e.into_inner());
    claims.iter().find(|c| c.start <= va && va + len <= c.end).map(|c| (c.buffer.clone(), va - c.start))
}

/// Maps `tiles` tiles of `heap`, from its tile `heap_tile`, at title address `va` of the claim `buffer` starting at
/// `start`, in one call on `queue` (`None` for the heap: unmaps, and the range reads zeros). The caller orders it
/// against work that reads the range, as for any `UpdateTileMappings`.
#[allow(dead_code)] // For the next step, as `claimed`; used by the GPU test.
pub(crate) fn map(
    queue: &ID3D12CommandQueue,
    buffer: &ID3D12Resource,
    start: u64,
    va: u64,
    heap: Option<&ID3D12Heap>,
    heap_tile: u32,
    tiles: u32,
) {
    debug_assert!(va >= start && (va - start) % TILE == 0);
    let coordinate = D3D12_TILED_RESOURCE_COORDINATE { X: ((va - start) / TILE) as u32, Y: 0, Z: 0, Subresource: 0 };
    let size = D3D12_TILE_REGION_SIZE { NumTiles: tiles, UseBox: false.into(), Width: 0, Height: 0, Depth: 0 };
    let flags = [if heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL }];
    let counts = [tiles];
    // SAFETY: one region and one range of `tiles` tiles, in arrays that live through the call.
    unsafe {
        queue.UpdateTileMappings(
            buffer,
            1,
            Some(&coordinate),
            Some(&size),
            heap,
            1,
            Some(flags.as_ptr()),
            Some(&heap_tile),
            Some(counts.as_ptr()),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_that_remove_the_device_are_refused() {
        // Accepted in the research's sweep (1.14).
        for va in [0x10000000u64, 0x34310000 & !(TILE - 1), 0x300000000, 0x1000000000, 0xFFF00000000] {
            assert_eq!(refused(va, TILE, false), None, "{va:#x}");
        }
        assert_eq!(refused(512 * MIB, 4 * GIB - 512 * MIB, true), None);
        assert_eq!(refused(64 * GIB, 64 * GIB, true), None);
        assert_eq!(refused(512 * GIB, 512 * GIB, true), None);
        // Removed the device or hung the GPU.
        assert!(refused(0x300001000, TILE, false).is_some(), "4 KiB aligned");
        assert!(refused(0x400000, TILE, false).is_some(), "low band");
        assert!(refused(0x100000000, TILE, false).is_some(), "4 GiB band");
        // 8 GiB took a 1 MiB buffer in the sweep, but 1 GiB reserved buffers at 8 and 11 GiB removed the device:
        // the whole [4 GiB, 12 GiB) is kept out.
        assert!(refused(0x200000000, TILE, false).is_some(), "8 GiB");
        assert!(refused(0xFFFF0000, 2 * TILE, false).is_some(), "crossing 4 GiB");
        assert!(refused(8 * GIB, 64 * GIB, true).is_some(), "64 GiB at 8 GiB");
        assert!(refused(1 << 44, TILE, false).is_some(), "2^44");
        assert!(refused(0x20000000000, TILE, true).is_some(), "reserved at 2 TiB");
        assert_eq!(refused(0x40000000000, TILE, false), None, "committed above 2^40 is fine");
        assert!(refused(u64::MAX - TILE + 1, 2 * TILE, false).is_some());
    }

    #[test]
    fn the_title_range_is_the_claim_inside_the_titles_limits() {
        let ranges = [LOW, (WIDE_BASE, WIDE_BASE + 64 * GIB)];
        // 32-bit memory: [0, 4 GiB) inclusive of 0xFFFFFFFF.
        assert_eq!(title_range_in(&ranges, 0, u32::MAX as u64), Some((LOW.0, LOW.1 - 1)));
        // 40-bit memory, as xmem asks it: [4 GiB, 2^40 - 1].
        assert_eq!(title_range_in(&ranges, 4 * GIB, (1 << 40) - 1), Some((WIDE_BASE, WIDE_BASE + 64 * GIB - 1)));
        // Limits that hold no claim whole: kept as the title asked.
        assert_eq!(title_range_in(&ranges, 4 * GIB, 32 * GIB), None);
        // The claims and the ranges they hand out are all allowed.
        for (start, end) in ranges {
            assert_eq!(refused(start, end - start, true), None);
        }
    }

    /// A device of the newest D3D12 runtime the test can load: `VEXPORT_TEST_AGILITY=<folder with D3D12Core.dll>`
    /// and `VEXPORT_TEST_AGILITY_VERSION=<n>` (e.g. 621) load that one through a device factory; otherwise Windows'
    /// own.
    fn device() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        let folder = std::env::var("VEXPORT_TEST_AGILITY").ok();
        let version = std::env::var("VEXPORT_TEST_AGILITY_VERSION").ok().and_then(|v| v.parse::<u32>().ok());
        // SAFETY: plain creations; the path string lives through the call.
        unsafe {
            if let (Some(folder), Some(version)) = (folder, version) {
                let mut config: Option<ID3D12SDKConfiguration1> = None;
                D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config).ok()?;
                let path = std::ffi::CString::new(folder).ok()?;
                let factory: ID3D12DeviceFactory =
                    config?.CreateDeviceFactory(version, windows::core::PCSTR(path.as_ptr().cast())).ok()?;
                let mut device: Option<ID3D12Device> = None;
                factory.CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                return device;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    /// On the card: the title's ranges claimed at their addresses; a 64 KiB tile of a CPU-visible heap mapped at two
    /// title addresses of the claim (one console page mapped twice); a copy into one title address read back from
    /// the other through the claim; and a driver-chosen buffer made after the claim lands outside it. Skipped where
    /// the runtime cannot place at chosen addresses (Windows' own D3D12 before Agility 1.618: run with
    /// `VEXPORT_TEST_AGILITY=<folder> VEXPORT_TEST_AGILITY_VERSION=<n>`). Ignored by default (needs a card):
    /// `cargo test -p vexport-gpu --lib gpuva -- --ignored --nocapture`.
    /// `VEXPORT_GPU_VA_SAME`'s placement on the card: a card side at a title address (not 64 KiB long) has it; a
    /// second over part of it while the first lives is refused without asking; once the first is let go by its owner,
    /// the address can be had again; a refused band is never asked. Ignored by default, as the test below.
    #[test]
    #[ignore]
    fn card_sides_at_title_addresses_on_the_card() {
        let Some(device) = device() else {
            eprintln!("SKIP: no D3D12 device");
            return;
        };
        let Some(tools) = Tools::of(&device) else {
            eprintln!("SKIP: RecreateAtTier 0 (set VEXPORT_TEST_AGILITY and VEXPORT_TEST_AGILITY_VERSION to a 1.618+ runtime)");
            return;
        };
        let create = |len: u64| {
            let device = device.clone();
            move || {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: len,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                };
                let mut made: Option<ID3D12Resource> = None;
                // SAFETY: a plain creation.
                unsafe {
                    device.CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut made,
                    )
                }?;
                made.ok_or_else(windows::core::Error::empty)
            }
        };
        let mut placed = std::collections::BTreeMap::new();
        let va = WIDE_BASE + 3 * TILE;
        let first = at_title_in(&tools, &mut placed, va, 3 * TILE + 100, create(3 * TILE + 100)).expect("the title address");
        // SAFETY: a plain query.
        assert_eq!(unsafe { first.GetGPUVirtualAddress() }, va);
        assert!(at_title_in(&tools, &mut placed, va + 2 * TILE, TILE, create(TILE)).is_none(), "over a live one");
        let low = at_title_in(&tools, &mut placed, LOW.0 + 7 * TILE, TILE, create(TILE)).expect("a 32-bit address");
        // SAFETY: a plain query.
        assert_eq!(unsafe { low.GetGPUVirtualAddress() }, LOW.0 + 7 * TILE);
        assert!(at_title_in(&tools, &mut placed, 6 * GIB, TILE, create(TILE)).is_none(), "a refused band");
        assert!(at_title_in(&tools, &mut placed, va + 4096, TILE, create(TILE)).is_none(), "not aligned");
        drop(first);
        let again = at_title_in(&tools, &mut placed, va + 2 * TILE, TILE, create(TILE)).expect("let go: had again");
        // SAFETY: a plain query.
        assert_eq!(unsafe { again.GetGPUVirtualAddress() }, va + 2 * TILE);
        // SAFETY: a plain query.
        assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    #[ignore]
    fn title_addresses_claimed_and_mapped_on_the_card() {
        let Some(device) = device() else {
            eprintln!("SKIP: no D3D12 device");
            return;
        };
        let Some(tools) = Tools::of(&device) else {
            eprintln!("SKIP: RecreateAtTier 0 (set VEXPORT_TEST_AGILITY and VEXPORT_TEST_AGILITY_VERSION to a 1.618+ runtime)");
            return;
        };
        let ranges = [LOW, (WIDE_BASE, WIDE_BASE + 64 * GIB)];
        let (claims, failed) = claim_ranges(&device, &tools, &ranges);
        assert_eq!(failed, None);
        assert_eq!(claims.len(), 2);
        for c in &claims {
            // SAFETY: plain queries.
            assert_eq!(unsafe { c.buffer.GetGPUVirtualAddress() }, c.start);
        }
        // SAFETY: plain objects of the test's own; the list is closed before it runs, and waited for.
        unsafe {
            // The driver keeps out of the claims (1.14).
            let heap_props = |kind| D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
            let buffer_desc = |len: u64| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: len,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            for _ in 0..64 {
                let mut other: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &heap_props(D3D12_HEAP_TYPE_DEFAULT),
                        D3D12_HEAP_FLAG_NONE,
                        &buffer_desc(MIB),
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut other,
                    )
                    .unwrap();
                let va = other.unwrap().GetGPUVirtualAddress();
                assert!(ranges.iter().all(|&(s, e)| va + MIB <= s || e <= va), "driver placed {va:#x} in a claim");
            }
            // One tile of an UPLOAD heap, the CPU's bytes in it.
            let heap: ID3D12Heap = {
                let mut heap: Option<ID3D12Heap> = None;
                device
                    .CreateHeap(
                        &D3D12_HEAP_DESC {
                            SizeInBytes: TILE,
                            Properties: heap_props(D3D12_HEAP_TYPE_UPLOAD),
                            Alignment: 0,
                            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                        },
                        &mut heap,
                    )
                    .unwrap();
                heap.unwrap()
            };
            let mut upload: Option<ID3D12Resource> = None;
            device
                .CreatePlacedResource(&heap, 0, &buffer_desc(TILE), D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut upload)
                .unwrap();
            let upload = upload.unwrap();
            let mut at = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut at)).unwrap();
            for i in 0..(TILE / 4) as usize {
                at.cast::<u32>().add(i).write(0xC0DE_0000 | i as u32);
            }
            upload.Unmap(0, None);

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            // Mapped at two title addresses of the wide claim, as one physical page mapped twice.
            let wide = &claims[1];
            let (a, b) = (wide.start + 5 * TILE, wide.start + 900 * TILE);
            map(&queue, &wide.buffer, wide.start, a, Some(&heap), 0, 1);
            map(&queue, &wide.buffer, wide.start, b, Some(&heap), 0, 1);

            // Read back at `b`: what the CPU wrote, seen through the claim at a title address.
            let mut back: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &heap_props(D3D12_HEAP_TYPE_READBACK),
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(TILE),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut back,
                )
                .unwrap();
            let back = back.unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.CopyBufferRegion(&back, 0, &wide.buffer, b - wide.start, TILE);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            assert!(device.GetDeviceRemovedReason().is_ok(), "device removed");
            let mut at = std::ptr::null_mut();
            back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: TILE as usize }), Some(&mut at)).unwrap();
            let read = std::slice::from_raw_parts(at.cast::<u32>(), (TILE / 4) as usize);
            assert!(read.iter().enumerate().all(|(i, &v)| v == 0xC0DE_0000 | i as u32), "{:x?}", &read[..4]);
            back.Unmap(0, None);
        }
    }
}
