//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

// With `mimalloc` the process allocates through mimalloc. On Windows with
// diagnostics, copystat's counting allocator wraps the same backend instead.
#[cfg(all(feature = "mimalloc", not(all(windows, feature = "diagnostics"))))]
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(windows)]
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(all(windows, feature = "diagnostics"))]
mod census;
#[cfg(windows)]
mod compose;
/// Vexport: the title's interface drawn smaller, each part by its own edge (`VEXPORT_UI_SCALE`).
#[cfg(windows)]
mod ui_scale;
/// Vexport: where host memory lies physically (a card's own memory or the PC's), apart from the guest contract.
#[cfg(windows)]
mod placement;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
/// Where our own allocations come from (`VEXPORT_ALLOC_SITES`).
#[cfg(all(windows, feature = "diagnostics"))]
pub mod allocsites;
/// Who made the big private allocations the memory map lists (`VEXPORT_BIG_ALLOC_TRACE`).
#[cfg(any(test, all(windows, feature = "diagnostics")))]
mod bigalloc;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
#[cfg(any(windows, test))]
mod drops;
#[cfg(windows)]
mod rootcache;
pub mod dxgi;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod host;

/// LOCAL (11/26): the F1 settings menu is shown (host/menu.rs): the title gets no keyboard.
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Leonida: the game window holds the mouse for mouse look (vexport-hle `gameinput`): its window procedures hide the
/// cursor over the client area while this is set.
pub static MOUSE_CAPTURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub mod aspect;
#[cfg(windows)]
pub mod streamline;
#[cfg(windows)]
mod fg;
/// Leonida: AMD FSR 3 frame generation where DLSS Frame Generation does not run (`VEXPORT_FSR_FRAMEGEN`).
#[cfg(windows)]
mod fsr;
#[cfg_attr(not(windows), allow(dead_code))]
mod smooth;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port_journal;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
pub mod port_descriptors;
#[cfg(windows)]
mod land;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod stretch;
#[cfg(all(windows, feature = "dlss"))]
mod dlss;
#[cfg(windows)]
mod safecopy;
/// Where write-combined memory the process maps lies: the PC's or the card's (`wcwhere`).
#[cfg(all(windows, any(test, feature = "diagnostics")))]
mod wcwhere;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod memclass;
#[cfg(windows)]
mod gpuva;
#[cfg(windows)]
mod hashslab;
#[cfg(windows)]
mod policy;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod tiles;
pub mod signature;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::on_failure;

/// Whether `switch` is on now, if it is one of those `VEXPORT_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// Starts the trace of big private allocations (`bigalloc`) that names their owners on the memory map's line,
/// unless `VEXPORT_BIG_ALLOC_TRACE=0` or `VEXPORT_MEMORY_MAP=0`; `VEXPORT_BIG_ALLOC_TRACE=<n>` traces allocations
/// of `n` MB and more (64 by default). Call it first thing in `main`, before the graphics runtime and the driver
/// load. Returns whether the trace is on.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn trace_big_allocations() -> bool {
    if std::env::var_os("VEXPORT_MEMORY_MAP").is_some_and(|v| v == "0") {
        return false;
    }
    let value = std::env::var("VEXPORT_BIG_ALLOC_TRACE").ok();
    bigalloc::threshold_from(value.as_deref()).is_some_and(bigalloc::install)
}

/// Gives the calling thread's freed allocator memory back to the PC now (mimalloc's `mi_collect`; nothing without
/// the `mimalloc` feature). mimalloc purges a thread's freed pages only when that thread allocates again, so a
/// worker that goes idle after a burst of big buffers keeps them committed and in memory however short
/// `VEXPORT_ALLOC_PURGE_MS` is (`dstorage.rs` `work`, `VEXPORT_DSTORAGE_COLLECT`).
pub fn allocator_collect() {
    #[cfg(feature = "mimalloc")]
    {
        unsafe extern "C" {
            fn mi_collect(force: bool);
        }
        // SAFETY: mimalloc's documented call; it acts on the calling thread's heap and the abandoned segments.
        unsafe { mi_collect(true) };
    }
}

/// How soon the process allocator (mimalloc, the `mimalloc` feature) gives freed memory back to the PC,
/// `VEXPORT_ALLOC_PURGE_MS=<n>`: freed pages are decommitted `n` ms after their last use, arenas included (their
/// own delay is mimalloc's times 10 by default: 10 s). Unset: mimalloc's defaults. Call it first thing in `main`.
///
/// Why: the memory map's owners line (session play-1202-215947) named mimalloc's arena allocations
/// (`prim/windows/prim.c`) as three of the nine private allocations of 1024 MB, 2.1 GB committed, made on the
/// DirectStorage threads, whose requests take buffers of the source's and the destination's size each
/// (`dstorage.rs` read_source, the inflate buffer, `into_destination`). While the title streams without pause, a
/// freed buffer stays committed for its 10 s and the next is cut from fresh pages. Not measured yet: a short delay
/// costs a decommit and a page fault per page when a freed range is used again. Returns the delay set.
pub fn tune_allocator() -> Option<i32> {
    let ms: i32 = std::env::var("VEXPORT_ALLOC_PURGE_MS").ok()?.trim().parse().ok()?;
    #[cfg(feature = "mimalloc")]
    {
        unsafe extern "C" {
            fn mi_option_set(option: std::ffi::c_int, value: std::ffi::c_long);
        }
        // mimalloc v3's `mi_option_t` (include/mimalloc.h): purge_delay and arena_purge_mult.
        const PURGE_DELAY: std::ffi::c_int = 15;
        const ARENA_PURGE_MULT: std::ffi::c_int = 24;
        // SAFETY: mimalloc's documented option setters, with values in their ranges; mimalloc reads options at
        // each purge, so setting them after its first allocation takes effect from then on.
        unsafe {
            mi_option_set(PURGE_DELAY, ms.max(0) as std::ffi::c_long);
            mi_option_set(ARENA_PURGE_MULT, 1);
        }
        tracing::info!(purge_ms = ms, "allocator: freed memory given back after this delay, arenas too (VEXPORT_ALLOC_PURGE_MS)");
    }
    #[cfg(not(feature = "mimalloc"))]
    tracing::info!("allocator: VEXPORT_ALLOC_PURGE_MS has no effect without the mimalloc feature (the system heap)");
    Some(ms)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}
/// Whether `xmem` makes the title's physical-page sections committed so they can be opened as heaps
/// (`VEXPORT_TITLE_ONE_COPY`, policy.rs `TitleOneCopy`): on by its variable or switched by `VEXPORT_AB` at some time
/// in the run, since a section's kind is decided once, when it is made.
#[cfg(windows)]
pub fn title_one_copy_sections() -> bool {
    policy::ever_on(policy::Strategy::TitleOneCopy)
}
#[cfg(windows)]
pub use inplace::{title_memory_freeing,title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use memclass::{Class as MemoryClass, title_memory_class, title_memory_gpu_never_writes};
pub use shadow::{title_memory_buffer_straddles, title_memory_held_hook, title_memory_held_runs_hook};
pub use watch::title_memory_became_private;

/// Frames the title has begun so far (its frame waits that ended): what a watch for a hang looks at.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// The title's window, if it has made one (a visible top-level window of this process), as the handle's value:
/// what a watch for a hang asks whether it still answers.
#[cfg(windows)]
pub fn title_window_handle() -> Option<isize> {
    host::title_window_handle()
}

/// Bytes of title memory the GPU side gave up watching and copies whole from now on.
pub fn title_memory_unwatched_bytes() -> u64 {
    shadow::UNWATCHED_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Ranges the GPU side asked a part at a time because xmem holds runs of them (`VEXPORT_PAGES_WATCHED_PARTS`).
pub fn title_memory_parts_asked() -> u64 {
    shadow::PARTS_ASKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the GPU side reads or writes title memory in place (`VEXPORT_INPLACE`): then it opens title pages by
/// their section, and xmem's write-watched copies of them (`VEXPORT_PAGES_WATCHED`) would not be what it sees.
pub fn title_memory_in_place() -> bool {
    inplace::level() > 0
}
/// The title's own GPU addresses (`VEXPORT_GPU_VA_CLAIM`, `gpuva`): xmem asks where to hand out title memory.
#[cfg(windows)]
pub use gpuva::{claim_on as gpu_va_claim_on, title_range as gpu_va_title_range};
#[cfg(windows)]
pub use host::set_window_look;
#[cfg(windows)]
pub use watch::{
    kernel_writing, remap_boost, title_memory_allocated, title_memory_freed, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_remapping_of, title_memory_splitting, title_memory_unmapping, title_memory_written,
    writing as kernel_will_write,
};
