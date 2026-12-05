//! Where write-combined memory the process maps really lies: the PC's RAM, or the card's memory seen through the
//! BAR.
//!
//! The memory map (`copystat.rs` `log_memory_map`) finds many gigabytes of private write-combined allocations
//! (play-1203-132143: 294 of 32 MB and 44 of 64 MB, 13.2 GB committed, 6.2 GB "in memory") and counts them in the
//! process's private bytes. Whether they take the PC's RAM was an open question (`docs/unified_memory.md`, "xcl's
//! other memory finding"): another port's driver showed the card's own heaps as private write-combined memory, and
//! `QueryWorkingSetEx`'s valid bit only says a page is mapped, not what is behind it.
//!
//! The CPU tells them apart by how fast it reads: through the BAR the card's memory reads at ~0.044 GB/s, the PC's
//! write-combined memory at ~0.31 GB/s, cached memory at tens of GB/s (`XBOX_UNIFIED_MEMORY_RESEARCH.md` 1.9, RTX
//! 5070 Ti). So [`read_ns`] times reading one 4 KiB page (93 µs from the card, 13 µs from the PC's write-combined
//! memory), and [`on_card`] draws the line between at [`CARD_NS`]. The read goes through `crate::safecopy`, so a
//! page that goes away meanwhile fails the read instead of faulting; reading changes nothing.

/// The bytes read for one answer.
pub(crate) const PROBE: usize = 4096;

/// Above this many nanoseconds for [`PROBE`] bytes, the page is the card's: between 13 µs (the PC's write-combined
/// memory, 0.31 GB/s) and 93 µs (the card's through the BAR, 0.044 GB/s), measured on one card; a geometric middle.
pub(crate) const CARD_NS: u64 = 35_000;

/// Nanoseconds the CPU takes to read [`PROBE`] bytes at `page` (the least of two reads), or None if a page of
/// it cannot be read.
pub(crate) fn read_ns(page: usize) -> Option<u64> {
    if !crate::safecopy::on() {
        return None;
    }
    let mut buffer = [0u8; PROBE];
    let mut best = u64::MAX;
    for _ in 0..2 {
        let began = std::time::Instant::now();
        // SAFETY: our own buffer of `PROBE` bytes; a source page that is not there fails the copy (safecopy).
        if !unsafe { crate::safecopy::copy(buffer.as_mut_ptr(), page as *const u8, PROBE) } {
            return None;
        }
        best = best.min(began.elapsed().as_nanos() as u64);
    }
    std::hint::black_box(&buffer);
    Some(best)
}

/// Whether a read of [`PROBE`] bytes that took `ns` came from the card's memory.
pub(crate) fn on_card(ns: u64) -> bool {
    ns > CARD_NS
}

/// Whether the page at `address` is in the process's working set (`QueryWorkingSetEx`'s valid bit).
pub(crate) fn resident(address: usize) -> bool {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut asked = [address, 0usize];
    // SAFETY: one entry of two words, as the call fills it in.
    let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), 16) } != 0;
    ok && asked[1] & 1 != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};

    fn buffer(device: &ID3D12Device, props: &D3D12_HEAP_PROPERTIES, len: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: len,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a plain creation.
        unsafe { device.CreateCommittedResource(props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.unwrap();
        made.unwrap()
    }

    /// The process's private bytes (its commit charge).
    fn private() -> u64 {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: plain data filled in by the query.
        let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
        c.cb = size_of_val(&c) as u32;
        // SAFETY: a valid out pointer of the size given.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
        c.PrivateUsage as u64
    }

    /// What one mapped buffer is: its region's type and protection, whether a page is resident, how fast it reads,
    /// and the card's own memory in use before and after it was made and written.
    fn look(name: &str, adapter: &windows::Win32::Graphics::Dxgi::IDXGIAdapter3, device: &ID3D12Device, props: D3D12_HEAP_PROPERTIES, len: u64) -> (bool, u64) {
        use windows::Win32::Graphics::Dxgi::{DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO};
        let local = || {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: a plain query.
            unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.unwrap();
            info.CurrentUsage
        };
        let before = local();
        let private_before = private();
        let b = buffer(device, &props, len, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut at = std::ptr::null_mut();
        // SAFETY: a CPU-visible buffer of ours, written whole.
        unsafe {
            b.Map(0, None, Some(&mut at)).unwrap();
            std::ptr::write_bytes(at.cast::<u8>(), 7, len as usize);
        }
        let card_mb = (local().saturating_sub(before)) >> 20;
        let private_mb = (private().saturating_sub(private_before)) >> 20;
        let page = at as usize + (len as usize / 2 & !(PROBE - 1));
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery(page as *const _, &mut m, size_of_val(&m)) };
        let ns = read_ns(page).expect("readable");
        eprintln!(
            "{name}: type {:#x} protect {:#x} allocation {} MB, resident {}, 4 KiB read {:.1} µs, card memory +{card_mb} MB, private bytes +{private_mb} MB",
            m.Type,
            m.Protect,
            {
                // The allocation's whole size: its regions from its base.
                let base = m.AllocationBase as usize;
                let mut size = 0usize;
                let mut a = base;
                loop {
                    // SAFETY: as above.
                    let mut r: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                    if unsafe { VirtualQuery(a as *const _, &mut r, size_of_val(&r)) } == 0 || r.AllocationBase as usize != base {
                        break;
                    }
                    size += r.RegionSize;
                    a += r.RegionSize;
                }
                size >> 20
            },
            resident(page),
            ns as f64 / 1e3,
        );
        std::mem::forget(b); // kept alive to the end of the process, so later buffers do not reuse its place
        (on_card(ns), card_mb)
    }

    /// On the card: where buffers of known placement show up in the process, and whether [`on_card`] tells them
    /// apart. UPLOAD buffers go to the card's memory for the first ~1.75 GB on NVIDIA (research 1.7), a CUSTOM
    /// write-back L0 buffer stays in the PC's memory, a GPU_UPLOAD buffer is the card's. Prints each; asserts only
    /// what holds on any discrete card: write-back memory reads as the PC's. Ignored by default:
    /// `cargo test -p vexport-gpu --lib wcwhere -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn write_combined_memory_on_the_card_and_in_the_pc() {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory4};
        use windows::core::Interface;
        // SAFETY: plain creations.
        let (adapter, device) = unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
            let adapter: IDXGIAdapter3 = factory.EnumAdapters1(0).unwrap().cast().unwrap();
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                eprintln!("SKIP: no D3D12 device");
                return;
            }
            (adapter, device.unwrap())
        };
        let upload = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let custom = |page| D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: page,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let (wb_card, _) = look("CUSTOM L0 write-back 64 MiB", &adapter, &device, custom(D3D12_CPU_PAGE_PROPERTY_WRITE_BACK), 64 << 20);
        assert!(!wb_card, "write-back L0 memory read as the card's");
        look("UPLOAD 32 MiB", &adapter, &device, upload, 32 << 20);
        look("UPLOAD 256 MiB", &adapter, &device, upload, 256 << 20);
        look("CUSTOM L0 write-combine 256 MiB", &adapter, &device, custom(D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE), 256 << 20);
        let mut o16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        // SAFETY: a plain query.
        let gpu_upload = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, (&raw mut o16).cast(), size_of_val(&o16) as u32)
        }
        .is_ok()
            && o16.GPUUploadHeapSupported.as_bool();
        if gpu_upload {
            let (card, _) = look("GPU_UPLOAD 32 MiB", &adapter, &device, D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() }, 32 << 20);
            assert!(card, "card memory through the BAR read as the PC's");
        }
        // Past the ~1.75 GB the driver puts in the card: write-combined buffers that are the PC's.
        for i in 0..8 {
            look(&format!("UPLOAD 256 MiB #{}", i + 2), &adapter, &device, upload, 256 << 20);
        }
    }
}
