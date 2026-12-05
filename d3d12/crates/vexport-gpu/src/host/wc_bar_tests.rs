//! On the card: a copy whose card side lies in card memory the CPU maps (`VEXPORT_WC_IN_BAR`,
//! `crate::policy::Strategy::WriteCombinedInBar`). Its refreshes write that side straight, and `card_before` only
//! hashes the pieces again; the compare after a submission must then flag what a shader wrote and nothing the CPU
//! wrote, and the merge must land the shader's bytes. Synthetic bytes only; skipped where the card has no such
//! memory (no resizable BAR, or an integrated GPU).

use super::*;
use crate::shadow::{PIECE_SHIFT, Shadow, card_hash_bytes};

const PIECE: usize = 1 << PIECE_SHIFT;

/// Records `f` into a list of the test's own, runs it and waits for it. Each call is its own submission, so
/// buffers are back in the common state between them.
fn run(host: &Host, f: impl FnOnce(&ID3D12GraphicsCommandList)) {
    // SAFETY: plain objects of the test's own; the list is closed before it runs, and waited for.
    unsafe {
        let device = &host.device;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        f(&list);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        // No event: returns when the fence is there.
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        assert!(device.GetDeviceRemovedReason().is_ok(), "the card was lost");
    }
}

/// Title memory of the test's own: committed, private.
fn title_memory(len: usize) -> usize {
    use windows_sys::Win32::System::Memory as mem;
    // SAFETY: a plain allocation of our own.
    unsafe { mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize }
}

#[test]
fn a_card_side_the_cpu_maps_is_written_straight_and_compared_against_what_the_cpu_wrote() {
    let Some(host) = crate::host::host() else {
        eprintln!("skipped: no host GPU");
        return;
    };
    if !host.mapped_card_memory() || !crate::placement::separate_card_memory() {
        eprintln!("skipped: no card memory the CPU maps apart from the PC's");
        return;
    }
    const LEN: usize = 4 * PIECE;
    let start = title_memory(LEN);
    assert_ne!(start, 0);
    // SAFETY: the test's own title memory, `LEN` bytes.
    let title = || unsafe { std::slice::from_raw_parts_mut(start as *mut u8, LEN) };
    for (i, b) in title().iter_mut().enumerate() {
        *b = (i * 13 + i / 977) as u8;
    }
    let Some((card, bar)) = host.mapped_card_buffer(LEN as u64, true) else {
        eprintln!("skipped: no buffer in card memory the CPU maps");
        return;
    };
    let (staging, data) = host.shared_buffer(LEN as u64).unwrap();
    let copy = Shadow::with_bar(start as u64, LEN as u64, Some((card.clone(), staging)), data, bar);
    assert!(copy.in_bar());

    // The first refresh: everything straight into the card's side, nothing to send.
    copy.refresh_whole_for_test(start, start + LEN);
    assert_eq!(copy.take_for_test(1), (vec![(0, LEN)], Some(Vec::new())));

    let (root, pso) = host.make_card_compare(PIECE_SHIFT).unwrap();
    let hashes = host.uav_buffer(card_hash_bytes(LEN as u64)).unwrap();
    let (differs, flags) = host.shared_buffer(4096).unwrap();
    let size = copy.card_hash_size() as u32;
    let pass = |list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, mode: u32| {
        // SAFETY: an open list; live buffers; the compare's own root signature and pipeline.
        unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootShaderResourceView(1, card.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, hashes.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, differs.GetGPUVirtualAddress());
            card_pass(list, span, size, 0, mode);
        }
    };
    // Hashed whole, as `card_before` does for a copy declared written the first time.
    run(host, |list| pass(list, &copy.card_run(0, usize::MAX, PIECE_SHIFT), 0));

    // The title's CPU changes pieces 1 and 3; the refresh writes them straight, and `card_before` only hashes
    // them again.
    for at in (PIECE + 40..2 * PIECE).chain(3 * PIECE..3 * PIECE + 8) {
        title()[at] ^= 0x5a;
    }
    copy.refresh_whole_for_test(start + PIECE, start + 2 * PIECE);
    copy.refresh_whole_for_test(start + 3 * PIECE, start + 4 * PIECE);
    let (changed, sends) = copy.take_for_test(2);
    assert_eq!(changed, [(PIECE, 2 * PIECE), (3 * PIECE, 4 * PIECE)]);
    assert_eq!(sends, Some(Vec::new()), "nothing is copied on the card");
    let runs = crate::shadow::joined_piece_runs(changed.iter().map(|&(a, b)| copy.card_run(a, b, PIECE_SHIFT)).collect());
    run(host, |list| {
        for run in &runs {
            pass(list, run, 0);
        }
    });

    // A shader's stand-in writes piece 0 on the card.
    let shader: Vec<u8> = (0..256u32).map(|i| (i * 3 + 1) as u8).collect();
    let (upload, up) = host.upload_buffer(shader.len() as u64).unwrap();
    // SAFETY: the upload buffer's mapping, of that size.
    unsafe { std::ptr::copy_nonoverlapping(shader.as_ptr(), up, shader.len()) };
    // SAFETY: an open list; live buffers.
    run(host, |list| unsafe { list.CopyBufferRegion(&card, 512, &upload, 0, shader.len() as u64) });

    // The compare after the lists: only the shader's piece differs from what was last hashed.
    // SAFETY: the results' mapping, a dword a piece; written by the compare, which has run when read.
    unsafe { std::ptr::write_bytes(flags, 0, 4096) };
    run(host, |list| pass(list, &copy.card_span(start, start + LEN, PIECE_SHIFT).unwrap(), 1));
    // SAFETY: as above.
    let flagged: Vec<bool> = (0..4).map(|p| unsafe { flags.cast::<u32>().add(p).read() } & 1 != 0).collect();
    assert_eq!(flagged, [true, false, false, false], "the CPU's straight writes were hashed as sent");

    // What the card's side holds: the CPU's writes and the shader's.
    let (back, down) = host.shared_buffer(LEN as u64).unwrap();
    // SAFETY: an open list; live buffers.
    run(host, |list| unsafe { list.CopyBufferRegion(&back, 0, &card, 0, LEN as u64) });
    // SAFETY: the read-back's mapping; its copy has run.
    let held = unsafe { std::slice::from_raw_parts(down, LEN) }.to_vec();
    let mut expected = title().to_vec();
    expected[512..512 + shader.len()].copy_from_slice(&shader);
    assert!(held == expected, "the card holds the title's bytes as the CPU wrote them, and the shader's");

    // The merge of the flagged piece, as the fetch after a submission makes it: the shader's bytes land in title
    // memory, and only they (read from the CPU's side, never the mapping).
    let mut scratch = Vec::new();
    let landed = copy.card_merge(0, &held[..PIECE], &mut scratch);
    assert!(landed > 0);
    assert!(title() == expected.as_slice(), "title memory has the shader's bytes and its own");
    // (The merge's result goes up on the card in the queue's order, not straight.)
    assert_eq!(copy.take_for_test(3), (vec![(512, 512 + shader.len())], Some(vec![(512, 512 + shader.len())])));
}
