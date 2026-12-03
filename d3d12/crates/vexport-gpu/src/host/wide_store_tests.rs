//! On the card: stores into a buffer in the PC's memory (CUSTOM heap, write-back, L0), as title memory opened in
//! place or a shared buffer the card reads lies, through a **root UAV** and through a **descriptor table**.
//!
//! `XBOX_UNIFIED_MEMORY_RESEARCH.md` Part 1.10 measured 16-byte stores through a root UAV at 0.10 GB/s against 23.8
//! through a descriptor table, and one 4-byte store a lane at 23.8 through a root UAV. It suggested splitting the
//! translator's wide stores. This test also times what such a split writes: four 4-byte stores a lane at the lane's
//! own 16 bytes (each store instruction 16 bytes apart across the lanes), and the same bytes stored contiguously
//! across the lanes. Measured here (2026-12-03, RTX 5070 Ti, driver 621.24, 16 MiB, best of three, the CPU's clock
//! around a waited submission):
//!
//! | through | lane writes | GB/s |
//! |---|---|---|
//! | root UAV | `Store4` at its own 16 bytes | 0.10 |
//! | root UAV | four `Store`s at its own 16 bytes (the split) | 0.10 |
//! | root UAV | four `Store`s, each contiguous across the lanes | 23.2 |
//! | descriptor table | `Store4` at its own 16 bytes | 22.9 |
//! | descriptor table | four `Store`s at its own 16 bytes | 23.1 |
//!
//! So the root-UAV path is slow for lanes that each write more than one dword of their own, whatever the store's
//! width: splitting the stores does not help (a split was written, measured with this test, and taken out), and the
//! translator cannot move where the title's lanes write. A descriptor table is fast for both. The test
//! asserts only what holds on any card: nothing removed the device, and the descriptor table is not slower than the
//! root UAV. Ignored by default (it times the card):
//! `cargo test -p vexport-gpu --lib stores_into_the_pcs_memory -- --ignored --nocapture`.

use super::*;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_SAMPLE_DESC};
use windows::core::s;

const LEN: u64 = 16 << 20;
/// Threads: one per 16 bytes.
const THREADS: u64 = LEN / 16;

/// A compute program with its own root signature `rs` (one UAV, `u0`, as a root view or in a table).
fn program(device: &ID3D12Device, rs: &str, body: &str) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let source = format!(
        "#define RS \"{rs}\"\nRWByteAddressBuffer b : register(u0);\n[RootSignature(RS)]\n[numthreads(256, 1, 1)]\n\
         void main(uint i : SV_DispatchThreadID) {{ uint at = i * 16; {body} }}\n"
    );
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; then the blob's own bytes.
    unsafe {
        D3DCompile(source.as_ptr().cast(), source.len(), s!("stores"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None)
            .unwrap();
        let code = code.unwrap();
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).unwrap();
        let pso = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })
            .unwrap();
        (root, pso)
    }
}

/// The best of three runs of `pso` (one thread per 16 bytes), `bind` setting its view, in GB/s of the buffer.
fn rate(
    device: &ID3D12Device,
    (root, pso): &(ID3D12RootSignature, ID3D12PipelineState),
    bind: &dyn Fn(&ID3D12GraphicsCommandList),
) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..3 {
        // SAFETY: plain objects of the test's own; the list is closed before it runs, and waited for.
        let seconds = unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, pso).unwrap();
            list.SetComputeRootSignature(root);
            bind(&list);
            list.Dispatch((THREADS / 256) as u32, 1, 1);
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let started = std::time::Instant::now();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            assert!(device.GetDeviceRemovedReason().is_ok(), "the card was lost");
            started.elapsed().as_secs_f64()
        };
        best = best.min(seconds);
    }
    LEN as f64 / best / 1e9
}

#[test]
#[ignore = "times the card"]
fn stores_into_the_pcs_memory_through_a_root_uav_and_a_table() {
    let Some(host) = crate::host::host() else {
        eprintln!("skipped: no host GPU");
        return;
    };
    let device: ID3D12Device = host.device.cast().unwrap();
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: LEN,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut target: Option<ID3D12Resource> = None;
    // SAFETY: a plain buffer of the test's own.
    unsafe {
        device
            .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut target)
            .unwrap();
    }
    let target = target.unwrap();
    // A shader-visible heap with one raw view of the whole buffer, for the table.
    // SAFETY: a heap and a view of the test's own, of a live buffer.
    let heap: ID3D12DescriptorHeap = unsafe {
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        device.CreateUnorderedAccessView(
            &target,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: (LEN / 4) as u32,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    },
                },
            }),
            heap.GetCPUDescriptorHandleForHeapStart(),
        );
        heap
    };
    let gpu = unsafe { target.GetGPUVirtualAddress() };
    // SAFETY (both): an open list; the address and the table name live objects of the test's own.
    let as_root = |list: &ID3D12GraphicsCommandList| unsafe { list.SetComputeRootUnorderedAccessView(0, gpu) };
    let as_table = |list: &ID3D12GraphicsCommandList| unsafe {
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
    };
    let quarter = LEN / 4;
    let wide = "b.Store4(at, uint4(i, i, i, i));";
    let split = "b.Store(at, i); b.Store(at + 4, i); b.Store(at + 8, i); b.Store(at + 12, i);";
    let across = format!(
        "uint q = i * 4; b.Store(q, i); b.Store({quarter} + q, i); b.Store({} + q, i); b.Store({} + q, i);",
        2 * quarter,
        3 * quarter
    );
    let root_wide = rate(&device, &program(&device, "UAV(u0)", wide), &as_root);
    let root_split = rate(&device, &program(&device, "UAV(u0)", split), &as_root);
    let root_across = rate(&device, &program(&device, "UAV(u0)", &across), &as_root);
    let table_wide = rate(&device, &program(&device, "DescriptorTable(UAV(u0))", wide), &as_table);
    let table_split = rate(&device, &program(&device, "DescriptorTable(UAV(u0))", split), &as_table);
    eprintln!(
        "16 MiB into the PC's memory (CUSTOM, write-back, L0), GB/s: root UAV Store4 {root_wide:.2}, root UAV four \
         Stores at the lane's 16 bytes {root_split:.2}, root UAV four Stores across the lanes {root_across:.2}; \
         table Store4 {table_wide:.2}, table four Stores {table_split:.2}"
    );
    assert!(table_wide >= root_wide * 0.8, "the table was slower: {table_wide:.2} against {root_wide:.2} GB/s");
}
