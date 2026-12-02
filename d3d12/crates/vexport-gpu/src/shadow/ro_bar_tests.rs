//! Copies of GPU read-only title memory in card memory the CPU maps (`VEXPORT_GPU_READ_ONLY_IN_BAR`,
//! `crate::policy::Strategy::GpuReadOnlyInBar`): one buffer, no CPU side. What is decided when such a copy is made,
//! what a refresh does with it, that shader writes declared over it are left out, and on the card that the bytes a
//! refresh wrote straight are what shaders read. Synthetic bytes only; the card's test is skipped where there is no
//! such memory (no resizable BAR, or an integrated GPU).

use super::{PIECE, ro_bar_fits};
use crate::memclass::Class;

/// Title memory of the test's own: committed, private.
fn title_memory(len: usize) -> usize {
    use windows_sys::Win32::System::Memory as mem;
    // SAFETY: a plain allocation of our own.
    unsafe { mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize }
}

/// Only a copy that would get a side in the card's memory, of memory wholly GPU read-only, with GPU read-only shader
/// writes left out of the copy-back, on a card of its own.
#[test]
fn only_big_copies_of_gpu_read_only_memory_go_to_card_memory_the_cpu_maps() {
    const LEAST: u64 = 1 << 20;
    let ro = Some(Class::GpuReadOnly);
    // (separate, cards, size, least, all, no_back, class)
    assert!(ro_bar_fits(true, true, LEAST, LEAST, false, true, ro));
    assert!(ro_bar_fits(true, true, 64 << 20, LEAST, false, true, ro));
    // Small copies stay one side in the PC's memory, unless every copy gets two (`VEXPORT_CARD_ALL=1`).
    assert!(!ro_bar_fits(true, true, LEAST - (64 << 10), LEAST, false, true, ro));
    assert!(ro_bar_fits(true, true, 64 << 10, LEAST, true, true, ro));
    // Not 1 GiB or more (no card side is made of that either).
    assert!(!ro_bar_fits(true, true, 1 << 30, LEAST, false, true, ro));
    // Not on one memory, nor without card sides.
    assert!(!ro_bar_fits(false, true, LEAST, LEAST, false, true, ro));
    assert!(!ro_bar_fits(true, false, LEAST, LEAST, false, true, ro));
    // Not while shader writes over GPU read-only memory are copied back: the mapping is never read.
    assert!(!ro_bar_fits(true, true, LEAST, LEAST, false, false, ro));
    // Only memory wholly GPU read-only (`class_of` is `None` for memory of several classes or none).
    for class in [None, Some(Class::CpuOnly), Some(Class::WriteCombined), Some(Class::Shared)] {
        assert!(!ro_bar_fits(true, true, LEAST, LEAST, false, true, class), "{class:?}");
    }
}

/// A refresh writes title memory straight into the one buffer, and the copy has nothing to send up; shader writes
/// declared over it are left out: no range pending, so no snapshot is read from the mapping and later refreshes
/// are not held back.
#[test]
fn a_refresh_writes_straight_and_declared_writes_are_left_out() {
    const LEN: usize = 3 * PIECE;
    let start = title_memory(LEN);
    assert_ne!(start, 0);
    // SAFETY: the test's own title memory, `LEN` bytes.
    let title = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, LEN) };
    for (i, b) in title.iter_mut().enumerate() {
        *b = (i * 7 + i / 4093) as u8;
    }
    // The "mapping": plain memory here.
    let mut mapping = vec![0u8; LEN];
    let copy = super::Shadow::ro_bar_for_test(start as u64, LEN as u64, None, mapping.as_mut_ptr());
    assert!(copy.ro_bar_for_tests());
    assert!(!copy.carded() && !copy.in_bar(), "one side: no card side, nothing sent up on the card");

    copy.refresh_whole_for_test(start, start + LEN);
    assert!(mapping == *title, "the refresh wrote title memory into the buffer");

    title[PIECE + 100] ^= 0xff;
    copy.refresh_whole_for_test(start + PIECE, start + 2 * PIECE);
    assert_eq!(mapping[PIECE + 100], title[PIECE + 100]);

    copy.writing(start, LEN);
    assert!(!copy.writes_pending(), "shader writes over such a copy are not kept to be copied back");
    assert!(!copy.writes_pending_in(start, start + LEN));
}

/// On the card: what a refresh wrote straight through the mapping is what the card's lists read from the buffer.
#[test]
fn on_the_card_the_buffer_holds_what_the_refresh_wrote() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;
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
    let title = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, LEN) };
    for (i, b) in title.iter_mut().enumerate() {
        *b = (i * 13 + i / 977) as u8;
    }
    let Some((buffer, at)) = host.mapped_card_buffer(LEN as u64, true) else {
        eprintln!("skipped: no buffer in card memory the CPU maps");
        return;
    };
    let copy = super::Shadow::ro_bar_for_test(start as u64, LEN as u64, Some(buffer.clone()), at);
    copy.refresh_whole_for_test(start, start + LEN);
    for at in (2 * PIECE + 8..2 * PIECE + 4000).step_by(3) {
        title[at] = title[at].wrapping_add(1);
    }
    copy.refresh_whole_for_test(start + 2 * PIECE, start + 3 * PIECE);

    let (back, down) = host.shared_buffer(LEN as u64).unwrap();
    // SAFETY: plain objects of the test's own; the list is closed before it runs, and waited for.
    unsafe {
        let device = &host.device;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        list.CopyBufferRegion(&back, 0, &buffer, 0, LEN as u64);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        assert!(device.GetDeviceRemovedReason().is_ok(), "the card was lost");
    }
    // SAFETY: the read-back's mapping; its copy has run.
    let held = unsafe { std::slice::from_raw_parts(down, LEN) };
    assert!(held == &title[..], "the card reads the title's bytes as the refreshes wrote them");
}
