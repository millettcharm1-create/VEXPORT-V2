//! Where the host keeps memory physically: the PC's own layout, kept apart from what the title is promised.
//!
//! Two things are easy to run together here, and this module is only the second:
//!
//! 1. The guest contract: the console's addresses, protections and memory classes, and what its CPU and GPU see
//!    of each other's writes (`crate::memclass`, `crate::shadow`'s copies and their copy-back, `crate::upload`'s
//!    low addresses). The title is Xbox software and keeps all of it whatever the PC is.
//! 2. Host placement: in which of the PC's memories a host resource lies. On a PC with a discrete card that is
//!    three kinds, as the runtime makes them:
//!    - the card's own memory (`D3D12_HEAP_TYPE_DEFAULT`): host textures and render targets (`crate::resource`,
//!      `crate::pool`'s texture blocks, `crate::tiles`), and the card's side of a two-sided copy of a big title
//!      buffer (`crate::shadow::cards`) or of a window (`VEXPORT_CARD_WINDOWS_MB`), filled from its CPU's side by
//!      copies recorded before each submission and compared on the card for what shaders wrote;
//!    - the PC's memory the CPU maps for transfers: upload heaps (staging of textures, `crate::pool`'s staging
//!      blocks) and read-back heaps (what comes back to the title);
//!    - the PC's memory the card reads and writes over the bus (`Host::shared_buffer`, a custom heap of the PC's
//!      memory pool L0, CPU write-back): copies of title memory too small or past the card's share for a side of
//!      their own, and windows outside buffers. This is the part that looks like the console's one memory. It is
//!      a measured choice, not an imitation: windows given a card side made the frame slower (57.0 to 66.2 ms
//!      median, `docs/findings.md`), the submitting thread then sending their bytes up each frame;
//!    - and, where the system has it (`D3D12_HEAP_TYPE_GPU_UPLOAD`, a resizable BAR), card memory the CPU writes
//!      straight into (`VEXPORT_WINDOWS_BAR_MB`).
//!
//! An integrated GPU has one memory: the PC's. A "card side" there is the same RAM as the CPU's side, so a
//! two-sided copy only doubles the bytes and adds a copy between them, and card memory the CPU maps is the PC's
//! memory again. [`note`] asks the device which it is (`D3D12_FEATURE_ARCHITECTURE1`), once, and on one memory
//! [`separate_card_memory`] turns the two-sided copies and the CPU-mapped card windows off. It does not make the
//! PC's memory into a card's: there is none to move to.

use std::sync::atomic::{AtomicU8, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

/// What the host's GPU has for memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostMemory {
    /// Memory of its own, apart from the PC's (`UMA` false).
    Discrete,
    /// The PC's memory only (`UMA` true); `cache_coherent`: the CPU's caches see the GPU's writes too.
    Integrated { cache_coherent: bool },
}

/// [`HostMemory`] from the device's two answers.
fn of(uma: bool, cache_coherent: bool) -> HostMemory {
    if uma { HostMemory::Integrated { cache_coherent } } else { HostMemory::Discrete }
}

/// 0: not asked yet; 1 discrete; 2 integrated; 3 integrated, cache-coherent.
static KIND: AtomicU8 = AtomicU8::new(0);

fn encode(memory: HostMemory) -> u8 {
    match memory {
        HostMemory::Discrete => 1,
        HostMemory::Integrated { cache_coherent: false } => 2,
        HostMemory::Integrated { cache_coherent: true } => 3,
    }
}

fn decode(kind: u8) -> Option<HostMemory> {
    match kind {
        1 => Some(HostMemory::Discrete),
        2 => Some(HostMemory::Integrated { cache_coherent: false }),
        3 => Some(HostMemory::Integrated { cache_coherent: true }),
        _ => None,
    }
}

/// What `device`'s GPU has for memory, as the device says (`D3D12_FEATURE_ARCHITECTURE1`, node 0).
fn ask(device: &ID3D12Device) -> Option<HostMemory> {
    let mut a = D3D12_FEATURE_DATA_ARCHITECTURE1 { NodeIndex: 0, ..Default::default() };
    // SAFETY: writes `a` of the given size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, (&raw mut a).cast(), size_of_val(&a) as u32)
    };
    asked.ok().map(|()| of(a.UMA.as_bool(), a.CacheCoherentUMA.as_bool()))
}

/// Asks `device` what its GPU has for memory, once, right after it is made; logged.
pub(crate) fn note(device: &ID3D12Device) {
    let Some(memory) = ask(device) else {
        tracing::warn!("host memory: the device did not say whether its GPU has memory of its own; taken as a card's");
        return;
    };
    KIND.store(encode(memory), Ordering::Relaxed);
    match memory {
        HostMemory::Discrete => tracing::info!(
            "host memory: a card with memory of its own: textures, render targets and the card's side of big title \
             buffers in it, transfers through upload and read-back memory, the rest of the copies of title memory in \
             the PC's memory the card reads over the bus (crate placement)"
        ),
        HostMemory::Integrated { cache_coherent } => tracing::info!(
            cache_coherent,
            "host memory: an integrated GPU, one memory (the PC's): no copy gets a second side in it, and no window \
             goes into card memory the CPU maps (there is none apart from the PC's)"
        ),
    }
}

/// What [`note`] found; `None` before it ran or when the device did not say.
pub(crate) fn host_memory() -> Option<HostMemory> {
    decode(KIND.load(Ordering::Relaxed))
}

/// Whether a copy may be given a side in the card's own memory: with memory of its own, or not known (as before
/// this was asked). Not on one memory.
pub(crate) fn separate_card_memory() -> bool {
    separate(host_memory())
}

fn separate(memory: Option<HostMemory>) -> bool {
    !matches!(memory, Some(HostMemory::Integrated { .. }))
}

/// `VEXPORT_UMA_COHERENT` (policy.rs `UmaCoherent`, off): whether a path that stages for a card of its own skips the
/// staging copy where D3D12 lets it (the F1 menu's and the stats panel's boxes, `host/menu.rs`, `host/panel.rs`). Only
/// on an integrated GPU whose caches see the CPU's writes, and with the strategy on: never on a card of its own, nor
/// when the device did not say (the strategy is not even asked there).
///
/// What it leaves, and why: upload and read-back heaps are write-back in the PC's memory there already (D3D12 gives
/// `D3D12_HEAP_TYPE_UPLOAD` write-back pages on cache-coherent UMA, as `GetCustomHeapProperties` says; checked on the
/// software adapter, which is such a GPU, in the tests below), so a custom heap gains nothing; texture staging would
/// need the host textures in a heap the CPU maps and `WriteToSubresource`, which writes at once, while lists in the
/// air may still sample the texture; capture read-back (diagnostics) is one copy of the swap chain's buffer, which the
/// CPU cannot map.
pub(crate) fn uma_coherent() -> bool {
    coherent(host_memory(), || crate::policy::on(crate::policy::Strategy::UmaCoherent))
}

fn coherent(memory: Option<HostMemory>, on: impl FnOnce() -> bool) -> bool {
    memory == Some(HostMemory::Integrated { cache_coherent: true }) && on()
}

/// A buffer of `size` bytes in card memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`), as
/// `crate::host::Host::mapped_card_buffer` makes one (resident, mapped, shaders may write it, the CPU should only
/// write it), but placed at the start of a heap of its own, which comes with it: other buffers may then be placed over
/// parts of its memory (`crate::shadow`'s `VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS`). `None` where the device has no such
/// memory (the caller asks `Host::mapped_card_memory` first) or refuses.
pub(crate) fn mapped_heap_buffer(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, *mut u8, ID3D12Heap)> {
    if let Some(made) = ready::take(device, size) {
        return Some(made);
    }
    make_mapped_heap_buffer(device, size)
}

/// [`mapped_heap_buffer`] made now, on the calling thread.
fn make_mapped_heap_buffer(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, *mut u8, ID3D12Heap)> {
    let bytes = size.max(1).next_multiple_of(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT));
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        return None;
    }
    let heap = heap?;
    if crate::host::resident(device, &heap).and_then(|()| crate::host::mapped(device)).is_err() {
        return None;
    }
    let (buffer, data) = placed_buffer(device, &heap, 0, size)?;
    Some((buffer, data, heap))
}

/// A buffer of `size` bytes placed at `offset` in `heap` (a heap of buffers the CPU maps: the PC's memory, or card
/// memory the CPU maps), in the state a buffer of its own starts in, shaders may write it, and mapped. The heap's
/// memory there may hold another buffer already: buffers may lie over one another, and both then show the same bytes.
/// `offset` lies on 64 KiB and the buffer within the heap, or the device refuses (`None`).
pub(crate) fn placed_buffer(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: plain creation and mapping; the heap outlives the buffer (the buffer holds it).
    let result = unsafe {
        device.CreatePlacedResource(heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made).and_then(|()| {
            made.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&mut data))
        })
    };
    match (result, made) {
        (Ok(()), Some(buffer)) if !data.is_null() => Some((buffer, data.cast())),
        (Err(e), _) => {
            tracing::debug!(error = %e, offset, size, "no buffer placed in a heap of ours");
            None
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{HostMemory, coherent, decode, encode, of, separate};

    /// On this PC's own adapters (`cargo test -p vexport-gpu adapters_say -- --ignored --nocapture`): each one's
    /// answer, printed. A hardware check, not run by default.
    #[test]
    #[ignore = "needs the PC's GPUs"]
    fn adapters_say_what_memory_they_have() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
        // SAFETY: plain creations and queries.
        unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1().unwrap();
            let mut i = 0;
            while let Ok(adapter) = factory.EnumAdapters1(i) {
                i += 1;
                let desc = adapter.GetDesc1().unwrap();
                let name = String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_owned();
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    continue;
                }
                let mut device: Option<ID3D12Device> = None;
                if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                    println!("{name}: no D3D12 device");
                    continue;
                }
                let memory = super::ask(device.as_ref().unwrap());
                println!(
                    "{name}: {memory:?}, dedicated video memory {} MB, two-sided copies {}",
                    desc.DedicatedVideoMemory >> 20,
                    separate(memory)
                );
            }
        }
    }

    #[test]
    fn the_device_s_answers_say_what_memory_the_gpu_has() {
        assert_eq!(of(false, false), HostMemory::Discrete);
        // A discrete card never says cache-coherent UMA; if it did, it is still its own memory.
        assert_eq!(of(false, true), HostMemory::Discrete);
        assert_eq!(of(true, false), HostMemory::Integrated { cache_coherent: false });
        assert_eq!(of(true, true), HostMemory::Integrated { cache_coherent: true });
        for m in [HostMemory::Discrete, of(true, false), of(true, true)] {
            assert_eq!(decode(encode(m)), Some(m));
        }
        assert_eq!(decode(0), None);
    }

    /// `VEXPORT_UMA_COHERENT` changes a path only on an integrated GPU with cache-coherent memory, and with the
    /// strategy on; on a card of its own (or nothing known) the strategy is not even asked.
    #[test]
    fn staging_is_skipped_only_on_cache_coherent_uma_with_the_switch() {
        let asked = std::cell::Cell::new(0);
        let on = |value: bool| {
            let asked = &asked;
            move || {
                asked.set(asked.get() + 1);
                value
            }
        };
        assert!(coherent(Some(HostMemory::Integrated { cache_coherent: true }), on(true)));
        assert!(!coherent(Some(HostMemory::Integrated { cache_coherent: true }), on(false)));
        assert_eq!(asked.get(), 2);
        for memory in [Some(HostMemory::Discrete), None, Some(HostMemory::Integrated { cache_coherent: false })] {
            assert!(!coherent(memory, on(true)), "{memory:?}");
        }
        assert_eq!(asked.get(), 2, "the switch is not asked where it cannot apply");
    }

    /// What `uma_coherent` leaves to the heaps: on a GPU with cache-coherent UMA (the software adapter is one),
    /// upload and read-back heaps are already write-back pages in the PC's memory, so a custom heap of that kind
    /// would be the same heap.
    #[test]
    fn upload_and_read_back_heaps_are_write_back_on_cache_coherent_uma() {
        use windows::Win32::Graphics::Direct3D12::*;
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        if super::ask(&device) != Some(HostMemory::Integrated { cache_coherent: true }) {
            eprintln!("the software adapter here is not cache-coherent UMA: {:?}", super::ask(&device));
            return;
        }
        for kind in [D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_TYPE_READBACK] {
            // SAFETY: a plain query (node mask 0: the one node).
            let p = unsafe { device.GetCustomHeapProperties(0, kind) };
            assert_eq!(p.Type, D3D12_HEAP_TYPE_CUSTOM, "{kind:?}");
            assert_eq!(p.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, "{kind:?}");
            assert_eq!(p.MemoryPoolPreference, D3D12_MEMORY_POOL_L0, "{kind:?}");
        }
    }

    /// Two-sided copies and CPU-mapped card windows only where the card's memory is its own; when nothing is
    /// known, as before.
    #[test]
    fn copies_get_a_card_side_only_where_the_card_has_memory_of_its_own() {
        assert!(separate(Some(HostMemory::Discrete)));
        assert!(separate(None));
        assert!(!separate(Some(HostMemory::Integrated { cache_coherent: false })));
        assert!(!separate(Some(HostMemory::Integrated { cache_coherent: true })));
    }
}

/// `VEXPORT_WINDOW_HEAPS_READY=<MiB>` (unset or 0: off): buffers of [`mapped_heap_buffer`] made ahead, by a thread
/// of their own, in the sizes asked for lately, up to that many MiB in all and [`ready::EACH`] of a size. A new window
/// of title memory in card memory the CPU maps is such a buffer, and a thread that needs one waited while the driver
/// made the heap, made it resident and placed and mapped the buffer: in play-1203-221842 (Series X, driving) 108 of
/// the 555 samples of the pass ahead of each frame (`crate::draw::record_passes_ahead_part`), which the submitting
/// thread waits for at each frame's first submission, and earlier 315 of the translating threads'. A buffer taken from
/// here is one never used, as a new one is; one asked for in a size none is ready of is made where it is asked, as
/// before, and the size is noted for the thread to make some ahead.
mod ready {
    use super::{ID3D12Device, ID3D12Heap, ID3D12Resource};
    use std::collections::{HashMap, VecDeque};
    use std::sync::{Condvar, Mutex, OnceLock};

    /// Ready buffers of one size at most.
    pub(super) const EACH: usize = 4;

    /// A buffer made ahead and its heap. The CPU's pointer stays valid while the buffer lives.
    struct Made(ID3D12Resource, usize, ID3D12Heap);
    // SAFETY: D3D12 objects are free-threaded; the pointer is the buffer's mapping, used by whoever takes it.
    unsafe impl Send for Made {}

    #[derive(Default)]
    struct Ready {
        /// By size: buffers made and not taken yet.
        made: HashMap<u64, Vec<Made>>,
        /// Sizes to make one more of, oldest first.
        wanted: VecDeque<u64>,
        /// Bytes of the ready buffers and of those being made.
        bytes: u64,
        /// The device the thread makes them with.
        device: Option<ID3D12Device>,
        started: bool,
    }
    // SAFETY: as `Made`.
    unsafe impl Send for Ready {}

    static READY: OnceLock<Mutex<Ready>> = OnceLock::new();
    static MORE: Condvar = Condvar::new();
    /// Since the start: taken ready, asked for with none ready, made ahead.
    pub(crate) static STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

    fn most() -> u64 {
        static MOST: OnceLock<u64> = OnceLock::new();
        *MOST.get_or_init(|| {
            let mib = std::env::var("VEXPORT_WINDOW_HEAPS_READY").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(1024);
            if mib > 0 {
                tracing::info!(mib, "buffers of new windows in card memory the CPU maps made ahead by a thread of their own (VEXPORT_WINDOW_HEAPS_READY)");
            }
            mib << 20
        })
    }

    /// Whether a size is noted for making ahead now: there is room for it beside those ready and being made, and
    /// fewer than [`EACH`] of it are ready or wanted.
    fn wants(ready: &Ready, size: u64, most: u64) -> bool {
        let there = ready.made.get(&size).map_or(0, Vec::len) + ready.wanted.iter().filter(|&&w| w == size).count();
        there < EACH && ready.bytes + size <= most
    }

    /// A buffer of `size` made ahead, if one is ready; the size noted for the thread to make another of either way.
    pub(super) fn take(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, *mut u8, ID3D12Heap)> {
        let most = most();
        if most == 0 || size == 0 || size > most / 4 {
            return None;
        }
        let mut ready = READY.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner());
        let taken = ready.made.get_mut(&size).and_then(Vec::pop);
        if let Some(Made(..)) = &taken {
            ready.bytes -= size;
        }
        use std::sync::atomic::Ordering::Relaxed;
        STATS[usize::from(taken.is_none())].fetch_add(1, Relaxed);
        if wants(&ready, size, most) {
            ready.bytes += size;
            ready.wanted.push_back(size);
            if ready.device.is_none() {
                ready.device = Some(device.clone());
            }
            if !ready.started {
                ready.started = true;
                let _ = std::thread::Builder::new().name("vexport-window-heaps".into()).spawn(work);
            }
            drop(ready);
            MORE.notify_one();
        }
        let Made(buffer, data, heap) = taken?;
        Some((buffer, data as *mut u8, heap))
    }

    fn work() {
        let lock = READY.get_or_init(Mutex::default);
        loop {
            let (size, device) = {
                let mut ready = lock.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(size) = ready.wanted.pop_front() {
                        break (size, ready.device.clone());
                    }
                    ready = MORE.wait(ready).unwrap_or_else(|e| e.into_inner());
                }
            };
            let made = device.and_then(|d| super::make_mapped_heap_buffer(&d, size));
            let mut ready = lock.lock().unwrap_or_else(|e| e.into_inner());
            match made {
                Some((buffer, data, heap)) => {
                    STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    ready.made.entry(size).or_default().push(Made(buffer, data as usize, heap));
                }
                // Refused (no room): not counted any more; asked for again at the next take of the size.
                None => ready.bytes -= size,
            }
        }
    }

    /// For the memory line: taken ready, made where asked, made ahead; and the MiB ready now.
    pub(crate) fn line() -> Option<String> {
        if most() == 0 {
            return None;
        }
        use std::sync::atomic::Ordering::Relaxed;
        let ready = READY.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner()).bytes >> 20;
        Some(format!(
            "window buffers made ahead (VEXPORT_WINDOW_HEAPS_READY), since the start: {} taken ready, {} asked for with none ready, {} made ahead; {ready} MiB ready or being made",
            STATS[0].load(Relaxed),
            STATS[1].load(Relaxed),
            STATS[2].load(Relaxed)
        ))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_size_is_wanted_while_under_its_count_and_the_room() {
            let mut ready = Ready::default();
            assert!(wants(&ready, 1 << 20, 8 << 20));
            ready.wanted.extend([1 << 20; EACH]);
            assert!(!wants(&ready, 1 << 20, 64 << 20));
            assert!(wants(&ready, 2 << 20, 64 << 20));
            ready.bytes = 7 << 20;
            assert!(!wants(&ready, 2 << 20, 8 << 20));
        }
    }
}

/// For the frame line: the window buffers made ahead (`VEXPORT_WINDOW_HEAPS_READY`).
pub(crate) fn ready_line() -> Option<String> {
    ready::line()
}
