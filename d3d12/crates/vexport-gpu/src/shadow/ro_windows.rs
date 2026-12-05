//! Windows of GPU read-only title memory: kept in step once, and in the card's memory.
//!
//! A window is a copy of title memory outside title buffers (`super::loose`), on a grid (`VEXPORT_WINDOW_KB`) or a
//! tail of its 4 MiB cell (`VEXPORT_WINDOW_TAILS`), with one side: the PC's memory the card reads over the bus, or card
//! memory the CPU maps (`VEXPORT_WINDOWS_BAR_MB`). Refreshing one is a copy of what the title wrote straight into the
//! buffer shaders read: nothing is recorded or copied on the card for it, unlike a title buffer's copy with a card
//! side. What made the class's windows cost is how many there are of the same bytes: views of the title's ring
//! memory make windows that lie in larger ones (1 MiB windows inside a 4 MiB one or a tail), and every window
//! holding a byte took it from title memory at each refresh and kept it in memory of its own (gameplay logs of
//! 2026-11-30 and 12-01: 5.7 GB of windows over 3.1 GB of title memory, 2.1 GB of them wholly inside a larger one).
//! `VEXPORT_WINDOW_SHARE` gives a window's name the copy of a larger one that begins where it begins, and
//! `VEXPORT_WINDOW_SLOT_MOVE` (off) moved the slots that show one: that churned.
//!
//! Two strategies here, both for memory wholly GPU read-only (`crate::memclass`), which no shader writes on the
//! console, so that nothing of it comes back (`VEXPORT_GPU_READ_ONLY_NO_BACK`):
//!
//! - [`alias_in`] (`VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS`, `crate::policy::Strategy::GpuReadOnlyWindowAlias`): a new
//!   such window that lies inside a window made earlier is a buffer placed over the larger window's memory at its
//!   offset, not a copy. Its descriptors, views and offsets are those of a window of its own (the buffer begins
//!   where it begins), but its bytes are the larger window's: a refresh of it is the larger window's refresh of the
//!   same range (`Shadow::update`), which the guards answer for the larger window, so bytes the larger window took
//!   since the title last wrote them are not taken again; and it takes no memory. For that the larger window must
//!   have been placed in a heap of ours, which windows made while the switch is on are ([`roots`]): a shared buffer
//!   in a block of the small buffers' pool (`crate::pool::small::shared_in_block`) or a heap of its own in card
//!   memory the CPU maps (`crate::placement::mapped_heap_buffer`). A window with a card side is none
//!   (`VEXPORT_CARD_WINDOWS_MB`: its buffer is not where the CPU writes). The larger window is held by the one placed
//!   over it, so its memory stays while the smaller one lives (a slot or list that holds the smaller buffer holds the
//!   smaller copy, as for any window: `let_go_idle`).
//! - [`bar_line_wanted`] (`VEXPORT_GPU_READ_ONLY_WINDOWS_BAR`, `crate::policy::Strategy::GpuReadOnlyWindowsInBar`):
//!   such a window takes card memory the CPU maps up to the line windows have while the PC is short of memory
//!   (`VEXPORT_WINDOWS_BAR_LINE`), at all times; other windows stop at 80 hundredths of the card's budget while the
//!   PC is not short. In recent runs the card stood at 82-86 %, so new windows were the PC's.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{LIVE, SHARE_REACH, Shadow, Windows, gpu_ro_no_back, host};

/// Whether windows are made in heaps of ours now, so that later ones may be placed over them
/// (`crate::policy::Strategy::GpuReadOnlyWindowAlias`).
pub(super) fn roots() -> bool {
    crate::policy::on(crate::policy::Strategy::GpuReadOnlyWindowAlias)
}

/// Whether a window of `[start, start + len)` may be placed over a larger one: memory wholly GPU read-only, shader
/// writes over it left out, the strategy on.
fn wanted(start: u64, len: u64) -> bool {
    roots() && gpu_ro_no_back() && crate::memclass::class_of(start, len) == Some(crate::memclass::Class::GpuReadOnly)
}

/// Whether the window `[start, start + len)` takes the windows' line under pressure in card memory the CPU maps at
/// all times (`crate::policy::Strategy::GpuReadOnlyWindowsInBar`): memory wholly GPU read-only.
pub(super) fn bar_line_wanted(start: u64, len: u64) -> bool {
    crate::policy::on(crate::policy::Strategy::GpuReadOnlyWindowsInBar)
        && crate::memclass::class_of(start, len) == Some(crate::memclass::Class::GpuReadOnly)
}

/// Placements over a larger window's memory must lie on 64 KiB in its heap.
const ALIGN: u64 = 64 << 10;

/// Whether a new GPU read-only window with no larger one to be placed over first makes one for its whole 4 MiB
/// cell(s), and is placed over that (`VEXPORT_GPU_READ_ONLY_WINDOW_CELLS=1`, off unless set).
///
/// [`alias_in`] places a window only over one made before it. In play-1204-151812 (Series X, an RTX 5070 Ti, a
/// 32 GB PC) 12,917 GPU read-only windows (25.4 GB) found none, and the 3,831 MB of windows alive lay over 2,396 MB
/// of title memory: 1,426 MB of them wholly inside a larger window that came after them, each copied and refreshed
/// once for each window holding it. A window for the cell, made first, holds every window asked for in it later (on
/// the 1 MiB grid, a tail of the cell, a length that ends in another MiB). It is filled only where they are refreshed
/// (a page never copied is copied at its first refresh: `CopiedState`), so the cell costs room in card memory the CPU
/// maps, not copies; and only there: in the PC's memory a cell would cost the PC's memory the finer grid saved.
pub(super) fn cells() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_GPU_READ_ONLY_WINDOW_CELLS").is_some_and(|v| v == "1"))
}

/// The window made for the cell(s) of a new window `[start, start + len)` ([`cells`]), if it is to be one: the cells
/// of `cell` bytes it lies in, cut to the run of GPU read-only memory around it, on [`ALIGN`]. `None` when the
/// window is not to be placed over another ([`wanted`]) or the cut leaves nothing larger than it.
pub(super) fn cell_root(start: u64, len: u64, cell: u64) -> Option<(u64, u64)> {
    if !cells() || !wanted(start, len) {
        return None;
    }
    let from = start & !(cell - 1);
    let to = (start + len).next_multiple_of(cell);
    let parts = crate::memclass::parts_where(from, to, |c| c == crate::memclass::Class::GpuReadOnly);
    root_span(&parts, start, start + len)
}

/// Of `parts` (GPU read-only runs, in order), the span on [`ALIGN`] of the run (touching parts joined) that holds
/// `[start, end)`; `None` if none holds it, if it would not lie on [`ALIGN`] from the span's start or the span is no
/// larger.
fn root_span(parts: &[(u64, u64)], start: u64, end: u64) -> Option<(u64, u64)> {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for &(from, to) in parts {
        match runs.last_mut() {
            Some(last) if last.1 == from => last.1 = to,
            _ => runs.push((from, to)),
        }
    }
    let &(from, to) = runs.iter().find(|&&(from, to)| from <= start && end <= to)?;
    let root_start = from.next_multiple_of(ALIGN).min(start);
    let root_end = (to / ALIGN * ALIGN).max(end);
    ((start - root_start) % ALIGN == 0 && root_end - root_start > end - start).then_some((root_start, root_end - root_start))
}

/// A window made for a cell ([`cell_root`]) of `len` bytes.
pub(super) fn cell_made(len: u64) {
    count(CELLS, len);
}

/// Of `windows` ((start, bytes) and whether it may be placed over: in a heap of ours, of one side, a copy of its
/// own), the one the window `(start, len)` is placed over: the longest that holds it, other than itself, at an offset
/// on [`ALIGN`].
fn root_of(windows: impl Iterator<Item = ((u64, u64), bool)>, (start, len): (u64, u64)) -> Option<(u64, u64)> {
    windows
        .filter(|&((s, bytes), may)| {
            may && (s, bytes) != (start, len) && s <= start && start + len <= s + bytes && (start - s) % ALIGN == 0
        })
        .map(|(key, _)| key)
        .max_by_key(|&(s, bytes)| (bytes, std::cmp::Reverse(s)))
}

/// A window `[start, start + len)` placed over the memory of a larger window of `map` that holds it, if it is to
/// be one ([`wanted`]) and one is there; `None`: the caller makes a copy of its own, as before.
pub(super) fn alias_in(map: &Windows, start: u64, len: u64) -> Option<Shadow> {
    if !wanted(start, len) {
        return None;
    }
    let there = map
        .range((start.saturating_sub(SHARE_REACH), 0)..=(start, u64::MAX))
        .map(|(&key, s)| (key, s.heap.is_some() && s.alias.is_none() && s.card.is_none() && s.place.is_none()));
    let Some(key) = root_of(there, (start, len)) else {
        count(NO_ROOT, len);
        return None;
    };
    let root = map.get(&key)?.clone();
    let (heap, at) = root.heap.as_ref()?;
    let device = &host()?.device;
    let Some((buffer, _)) = crate::placement::placed_buffer(device, heap, at + (start - root.start), len) else {
        count(REFUSED, len);
        return None;
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} over {:#x}+{:#x}", root.start, root.len));
    Some(alias_of(&root, buffer, start, len))
}

/// The window `[start, start + len)` whose buffer `buffer` lies over `root`'s memory at its offset.
pub(super) fn alias_of(root: &Arc<Shadow>, buffer: ID3D12Resource, start: u64, len: u64) -> Shadow {
    debug_assert!(root.start <= start && start + len <= root.start + root.len);
    let gpu = if root.gpu == 0 {
        0
    } else {
        // SAFETY: a live buffer (a test's root has none, and its own has none either).
        unsafe { buffer.GetGPUVirtualAddress() }
    };
    // SAFETY: inside the larger window's mapping, which lives as long as this copy holds the window.
    let data = unsafe { root.data.add((start - root.start) as usize) };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    // Not a copy of its own: not counted with them (`Drop for Shadow`).
    LIVE[0].fetch_sub(1, Ordering::Relaxed);
    LIVE[1].fetch_sub(len, Ordering::Relaxed);
    crate::memclass::copy_gone(shadow.class, len);
    shadow.window = true;
    shadow.alias = Some(root.clone());
    count(MADE, len);
    ALIVE[0].fetch_add(1, Ordering::Relaxed);
    ALIVE[1].fetch_add(len, Ordering::Relaxed);
    shadow
}

/// A window placed over a larger one, of `len` bytes, is gone.
pub(super) fn alias_gone(len: u64) {
    ALIVE[0].fetch_sub(1, Ordering::Relaxed);
    ALIVE[1].fetch_sub(len, Ordering::Relaxed);
}

/// A refresh of a window placed over a larger one took `bytes` (the larger one's refresh of its range).
pub(super) fn forwarded(bytes: usize) {
    count(FORWARDED, bytes as u64);
}

/// A window wholly GPU read-only went into card memory the CPU maps past the line other windows had then.
pub(super) fn bar_placed(len: u64) {
    count(BAR_PLACED, len);
}

/// A window wholly GPU read-only found the card filled to the line it may take.
pub(super) fn bar_refused(len: u64) {
    count(BAR_REFUSED, len);
}

/// Since the start (pairs: how many, bytes): windows placed over a larger one; new windows of such memory with no
/// larger one to be placed over; placements the device refused; refreshes of placed windows and the bytes the larger
/// ones' refreshes took for them; GPU read-only windows in card memory the CPU maps past the line, and turned away at
/// theirs.
static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
const MADE: usize = 0;
const NO_ROOT: usize = 2;
const REFUSED: usize = 4;
const FORWARDED: usize = 6;
const BAR_PLACED: usize = 8;
const BAR_REFUSED: usize = 10;
const CELLS: usize = 12;

/// Placed windows alive and their bytes.
static ALIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn count(what: usize, bytes: u64) {
    COUNTS[what].fetch_add(1, Ordering::Relaxed);
    COUNTS[what + 1].fetch_add(bytes, Ordering::Relaxed);
}

/// The window line's part: empty while neither strategy did anything.
pub(super) fn text() -> String {
    let n: [u64; 14] = std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed));
    text_of(&n, [ALIVE[0].load(Ordering::Relaxed), ALIVE[1].load(Ordering::Relaxed)])
}

fn text_of(n: &[u64; 14], alive: [u64; 2]) -> String {
    let mb = |i: usize| n[i] >> 20;
    let mut parts = Vec::new();
    if n[MADE] + n[NO_ROOT] + n[REFUSED] > 0 {
        parts.push(format!(
            "GPU read-only windows placed over a larger window's memory (VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS): {} alive ({} MB \
             neither copied nor kept twice), {} made ({} MB) since the start, {} with no larger window to be placed over ({} \
             MB), {} refused by the device; their {} refreshes took {} MB, as the larger windows' refreshes",
            alive[0],
            alive[1] >> 20,
            n[MADE],
            mb(MADE + 1),
            n[NO_ROOT],
            mb(NO_ROOT + 1),
            n[REFUSED],
            n[FORWARDED],
            mb(FORWARDED + 1),
        ));
    }
    if n[BAR_PLACED] + n[BAR_REFUSED] > 0 {
        parts.push(format!(
            "GPU read-only windows in card memory the CPU maps past the usual line (VEXPORT_GPU_READ_ONLY_WINDOWS_BAR): {} ({} \
             MB) since the start, {} ({} MB) turned away at their own line",
            n[BAR_PLACED],
            mb(BAR_PLACED + 1),
            n[BAR_REFUSED],
            mb(BAR_REFUSED + 1),
        ));
    }
    if n[CELLS] > 0 {
        parts.push(format!(
            "GPU read-only windows made for their whole 4 MiB cell, for later windows in it to be placed over              (VEXPORT_GPU_READ_ONLY_WINDOW_CELLS): {} ({} MB) since the start",
            n[CELLS],
            mb(CELLS + 1),
        ));
    }
    parts.join("; ")
}

#[cfg(test)]
mod tests {
    use super::{ALIGN, BAR_PLACED, CELLS, MADE, root_of, text_of};
    use crate::shadow::{PIECE, Shadow};

    /// Title memory of the test's own: committed, private.
    fn title_memory(len: usize) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: a plain allocation of our own.
        unsafe { mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize }
    }

    const M: u64 = 1 << 20;

    /// The longest window that holds the new one and may be placed over, at an offset on 64 KiB; never itself.
    #[test]
    fn a_window_is_placed_over_the_longest_that_holds_it() {
        let w = |start: u64, len: u64, may: bool| ((start, len), may);
        let windows = [w(0, 4 * M, true), w(M, 3 * M, true), w(M, M, true), w(8 * M, M, true)];
        assert_eq!(root_of(windows.into_iter(), (M, M)), Some((0, 4 * M)));
        assert_eq!(root_of(windows.into_iter(), (2 * M, 2 * M)), Some((0, 4 * M)));
        // Reaching past every window: none.
        assert_eq!(root_of(windows.into_iter(), (3 * M, 2 * M)), None);
        // Not one that may not be placed over (a card side, in no heap of ours, placed itself).
        let windows = [w(0, 4 * M, false), w(M, 3 * M, true)];
        assert_eq!(root_of(windows.into_iter(), (2 * M, M)), Some((M, 3 * M)));
        assert_eq!(root_of(windows.into_iter(), (0, M)), None);
        // Not itself, nor at an offset off 64 KiB.
        assert_eq!(root_of([w(M, M, true)].into_iter(), (M, M)), None);
        assert_eq!(root_of([w(0, 4 * M, true)].into_iter(), (ALIGN / 2, M)), None);
        assert_eq!(root_of([w(0, 4 * M, true)].into_iter(), (ALIGN, M)), Some((0, 4 * M)));
    }

    /// A placed window's refresh is the larger window's of the same range: it writes the larger window's memory,
    /// which is the placed one's, and once the larger window holds the bytes the placed one has them too.
    #[test]
    fn a_placed_window_shows_the_bytes_the_larger_ones_refresh_takes() {
        const LEN: usize = 4 * PIECE;
        let start = title_memory(LEN);
        assert_ne!(start, 0);
        // SAFETY: the test's own title memory, `LEN` bytes.
        let title = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, LEN) };
        for (i, b) in title.iter_mut().enumerate() {
            *b = (i * 11 + i / 4091) as u8;
        }
        let mut memory = vec![0u8; LEN];
        let root = Shadow::unbacked(start as u64, memory.as_mut_ptr(), LEN as u64, false);
        // (Memory the test owns is not asked about: a refresh copies all it asks for.)
        root.watched.store(crate::shadow::NOT_WATCHED, std::sync::atomic::Ordering::Relaxed);
        let inner = (start + PIECE) as u64;
        // SAFETY: an interface pointer nothing calls (the root has no buffer either).
        let none = unsafe { std::mem::transmute::<usize, windows::Win32::Graphics::Direct3D12::ID3D12Resource>(8) };
        let placed = std::sync::Arc::new(super::alias_of(&root, none, inner, 2 * PIECE as u64));
        // Never let go: there is no buffer to release.
        std::mem::forget(placed.clone());
        assert!(placed.alias.is_some() && placed.window);
        // SAFETY: the placed window's bytes lie in `memory`.
        let shown = || unsafe { std::slice::from_raw_parts(placed.data.cast_const(), 2 * PIECE) }.to_vec();

        let took = placed.update(inner as usize, 2 * PIECE);
        assert_eq!(took, 2 * PIECE);
        assert_eq!(shown(), title[PIECE..3 * PIECE], "the larger window's refresh put the bytes where the placed one shows them");
        assert!(memory[..PIECE].iter().all(|&b| b == 0), "only the range asked for was taken");
        // Asked past its end: only its own range.
        title[3 * PIECE + 5] ^= 0x5a;
        placed.update(inner as usize, 4 * PIECE);
        assert_eq!(memory[3 * PIECE + 5], 0, "nothing past the placed window was taken for it");

        title[PIECE + 77] ^= 0xff;
        root.update(start, LEN);
        assert_eq!(shown()[77], title[PIECE + 77], "what the larger window takes, the placed one shows");

        // Shader writes declared over it are left out: nothing pending, nothing to snapshot.
        placed.writing(inner as usize, PIECE);
        assert!(!placed.writes_pending());
        assert!(!root.writes_pending(), "nor on the larger window");
        assert_eq!(placed.unwatched(), root.unwatched());
    }

    #[test]
    fn the_line_says_what_was_placed() {
        let mut n = [0u64; 14];
        assert_eq!(text_of(&n, [0, 0]), "");
        n[MADE] = 3;
        n[MADE + 1] = 3 * M;
        let line = text_of(&n, [2, 2 * M]);
        assert!(line.contains("2 alive (2 MB") && line.contains("3 made (3 MB)"), "{line}");
        assert!(!line.contains("past the usual line"), "{line}");
        n[BAR_PLACED] = 1;
        n[BAR_PLACED + 1] = M;
        assert!(text_of(&n, [2, 2 * M]).contains("past the usual line (VEXPORT_GPU_READ_ONLY_WINDOWS_BAR): 1 (1 MB)"));
        n[CELLS] = 2;
        n[CELLS + 1] = 8 * M;
        assert!(text_of(&n, [2, 2 * M]).contains("(VEXPORT_GPU_READ_ONLY_WINDOW_CELLS): 2 (8 MB)"));
    }

    #[test]
    fn a_cell_window_spans_the_read_only_run_on_64_kib() {
        use super::root_span;
        const MIB: u64 = 1 << 20;
        let cell = 0x4000_0000u64;
        // The whole cell read-only, in two touching parts: the cell, for a 1 MiB window in it.
        let parts = [(cell, cell + 2 * MIB), (cell + 2 * MIB, cell + 4 * MIB)];
        assert_eq!(root_span(&parts, cell + MIB, cell + 2 * MIB), Some((cell, 4 * MIB)));
        // A run that begins and ends off 64 KiB: cut inward to it, never past the window.
        let parts = [(cell + 0x1_8000, cell + 3 * MIB + 0x100)];
        assert_eq!(root_span(&parts, cell + MIB, cell + 2 * MIB), Some((cell + 0x2_0000, 3 * MIB - 0x2_0000)));
        // The window is the run: nothing larger.
        let parts = [(cell + MIB, cell + 2 * MIB)];
        assert_eq!(root_span(&parts, cell + MIB, cell + 2 * MIB), None);
        // Not read-only around it, or only in a run that does not hold it.
        assert_eq!(root_span(&[], cell, cell + MIB), None);
        let parts = [(cell, cell + MIB), (cell + 3 * MIB, cell + 4 * MIB)];
        assert_eq!(root_span(&parts, cell + MIB, cell + 2 * MIB), None);
        // A window off 64 KiB from where the span would begin: none (placements lie on 64 KiB).
        let parts = [(cell, cell + 4 * MIB)];
        assert_eq!(root_span(&parts, cell + 0x1000, cell + 0x2000), None);
        // Every window placed over it lies on 64 KiB from its start.
        for start in (0..4 * MIB).step_by(256 << 10) {
            let (s, _) = root_span(&parts, cell + start, cell + 4 * MIB).unwrap_or((cell, 0));
            assert_eq!((cell + start - s) % ALIGN, 0);
        }
    }

    /// On the card (an RTX 5070 Ti here): a buffer placed over a window's memory, in a block of shared buffers and
    /// in card memory the CPU maps, shows on the card the bytes the window's refresh wrote. Skipped without a card
    /// or such memory.
    #[test]
    fn on_the_card_a_placed_window_reads_what_the_larger_window_holds() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;
        let Some(host) = crate::host::host() else {
            eprintln!("skipped: no host GPU");
            return;
        };
        const LEN: usize = 4 * PIECE;
        let start = title_memory(LEN);
        assert_ne!(start, 0);
        // SAFETY: the test's own title memory, `LEN` bytes.
        let title = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, LEN) };
        for (i, b) in title.iter_mut().enumerate() {
            *b = (i * 29 + i / 1009) as u8;
        }
        let device = &host.device;
        let mut kinds: Vec<(&str, ID3D12Resource, *mut u8, ID3D12Heap, u64)> = Vec::new();
        if let Some((buffer, data, heap, at)) = crate::pool::small::shared_in_block(device, LEN as u64) {
            kinds.push(("a block of shared buffers", buffer, data, heap, at));
        } else {
            eprintln!("no block of shared buffers (VEXPORT_SMALL_BUFFER_POOL=0?)");
        }
        if host.mapped_card_memory() && crate::placement::separate_card_memory() {
            if let Some((buffer, data, heap)) = crate::placement::mapped_heap_buffer(device, LEN as u64) {
                kinds.push(("card memory the CPU maps", buffer, data, heap, 0));
            }
        } else {
            eprintln!("no card memory the CPU maps apart from the PC's");
        }
        for (what, buffer, data, heap, at) in kinds {
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut root = Shadow::new(buffer, data, gpu, start as u64, LEN as u64);
            root.window = true;
            root.heap = Some((heap.clone(), at));
            *root.watched.get_mut() = crate::shadow::NOT_WATCHED;
            let root = std::sync::Arc::new(root);
            let inner = start + PIECE;
            let (over, _) = crate::placement::placed_buffer(device, &heap, at + PIECE as u64, 2 * PIECE as u64).expect("placed over");
            let placed = std::sync::Arc::new(super::alias_of(&root, over.clone(), inner as u64, 2 * PIECE as u64));
            // SAFETY: both live buffers.
            assert_eq!(unsafe { over.GetGPUVirtualAddress() }, gpu + PIECE as u64, "{what}: over the window's memory");
            placed.update(inner, 2 * PIECE);
            for at in (PIECE + 3..PIECE + 3000).step_by(7) {
                title[at] = title[at].wrapping_add(1);
            }
            root.update(start, LEN);

            let (back, down) = host.shared_buffer(2 * PIECE as u64).unwrap();
            // SAFETY: plain objects of the test's own; the list is closed before it runs, and waited for.
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                    .unwrap();
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
                list.CopyBufferRegion(&back, 0, &over, 0, 2 * PIECE as u64);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                queue.Signal(&fence, 1).unwrap();
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
                assert!(device.GetDeviceRemovedReason().is_ok(), "the card was lost");
            }
            // SAFETY: the read-back's mapping; its copy has run.
            let held = unsafe { std::slice::from_raw_parts(down, 2 * PIECE) };
            assert!(held == &title[PIECE..3 * PIECE], "{what}: the card reads through the placed buffer what the window holds");
            eprintln!("{what}: the placed window reads the window's bytes");
            drop(placed);
            drop(over);
        }
    }
}
