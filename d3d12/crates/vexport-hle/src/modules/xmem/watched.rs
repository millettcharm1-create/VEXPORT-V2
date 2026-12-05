//! Physical pages the title maps at one address held as write-watched memory of their own (`VEXPORT_PAGES_WATCHED=1`;
//! off by default). `XBOX_UNIFIED_MEMORY_RESEARCH.md` 4.3.
//!
//! A physical page lives in a section, and the title sees it through views of that section ([`super::show`]). The
//! GPU side cannot ask Windows' write watch about a view (`MEM_WRITE_WATCH` is refused for views, measured), so what
//! the title writes there is found with guards: the page made read-only, a fault on the first write (1.9-2.9 µs
//! each), the block opened, and made read-only again at the next asking (`VirtualProtect`, which runs one at a time
//! in the process). The research measured that a placeholder can instead be replaced by private memory with
//! `MEM_WRITE_WATCH` (`VirtualAlloc2` with `MEM_REPLACE_PLACEHOLDER`), and the GPU side's write watch then reports
//! what the title wrote there with no fault and no change of protection (watch.rs `kernel_written`).
//!
//! That is only right while nothing else needs the page's bytes in its section, and it only pays where a mapping
//! stays: taking and giving back copy the bytes, and a run moved back while mapped is copied to the card again
//! whole. The first design took every run at `XMemMapPhysicalPages`, and the title, which maps the same pages again
//! at other addresses all the time, moved 4,486 back while mapped in a few minutes: 12 GB of refreshes and 928,000
//! page faults a frame, 1-4 frames a second (play-1203-162132). So now:
//!
//! - a run is **promoted**, by a thread of ours, only once it has stayed mapped at one address for
//!   `VEXPORT_PAGES_WATCHED_AFTER_MS` (5000), no other address shows its pages and nothing writes them in their
//!   section: the view is made read-only, unmapped, replaced by write-watched private memory, the section's bytes
//!   are copied in and the section's copy is reset (its RAM freed; its commit stays, so at most
//!   `VEXPORT_PAGES_WATCHED_MB`, 2048, are held at once);
//! - a page that had to go back while mapped is **never taken again** ([`State::bounced`]): each page moves back
//!   at most once.
//!
//! A held run becomes a view of its section again, bytes copied back, when the title unmaps or maps over it
//! ([`release`]), and before one of its pages is shown at another address or DirectStorage writes into it
//! ([`to_section`]). A promotion or a move while the title may use the run makes it read-only, then a
//! placeholder, then the new mapping; a thread that touches it meanwhile waits in a vectored handler, first in the
//! chain, and goes on ([`handler`]). The GPU side is told as for any remapping, so it copies the range again (once
//! per promotion, at most once per page moved back).
//!
//! Not with lazy pages (`VEXPORT_LAZY_PAGES`), one copy of title memory (`VEXPORT_TITLE_ONE_COPY`, which opens
//! sections as heaps the card reads), the section windows off (`VEXPORT_SECTION_WINDOW=0`), or under Wine. At most
//! `VEXPORT_PAGES_WATCHED_MB` (2048) are held so at once: their commit is charged twice (private and section).

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, Once};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESET,
    MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3, UnmapViewOfFile2, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualAlloc2,
    VirtualFree, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::{MEM_WRITE_WATCH, PAGE, Physical, Slice};

const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

#[cfg(test)]
thread_local! {
    /// Tests: the switch for mappings made on this thread (plain data, no destructor).
    pub(super) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Bytes of runs [`promote`] turned away, by why: held, bounced, busy or over the cap; shown at another address
/// too; their memory's class; inside a larger buffer of the GPU side's; a kernel write's target.
static REFUSED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const R_STATE: usize = 0;
const R_SHOWN: usize = 1;
const R_CLASS: usize = 2;
const R_STRADDLE: usize = 3;
const R_KERNEL: usize = 4;

/// Every 10 s from the thread of [`note_mapped`]: what is held and what was turned away.
fn status() {
    let mb = |a: &AtomicU64| a.load(Ordering::Relaxed) >> 20;
    let (held_mb, runs, candidates) = {
        let state = state();
        (state.bytes >> 20, state.runs.len(), state.mapped.len())
    };
    tracing::info!(
        held_mb,
        runs,
        candidates,
        taken = COUNTS[TAKEN].load(Ordering::Relaxed),
        taken_mb = COUNTS[TAKEN_BYTES].load(Ordering::Relaxed) >> 20,
        given_back = COUNTS[RELEASED].load(Ordering::Relaxed),
        moved_while_mapped = COUNTS[MOVED].load(Ordering::Relaxed),
        gpu_asked_in_parts = vexport_gpu::title_memory_parts_asked(),
        gpu_asked_while_moving = COUNTS[ASKED_MOVING].load(Ordering::Relaxed),
        gpu_gave_up_mb = vexport_gpu::title_memory_unwatched_bytes() >> 20,
        refused_mb_state = mb(&REFUSED[R_STATE]),
        refused_mb_shown_twice = mb(&REFUSED[R_SHOWN]),
        refused_mb_class = mb(&REFUSED[R_CLASS]),
        refused_mb_straddle = mb(&REFUSED[R_STRADDLE]),
        refused_mb_kernel = mb(&REFUSED[R_KERNEL]),
        "pages watched status (VEXPORT_PAGES_WATCHED)"
    );
}

/// `VEXPORT_PAGES_WATCHED_GPU_WRITTEN=1`: runs of memory shaders write are promoted too ([`promote`]).
fn gpu_written() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VEXPORT_PAGES_WATCHED_GPU_WRITTEN").is_some_and(|v| v == "1"));
    *ON
}

/// `VEXPORT_PAGES_WATCHED_PARTS` (on; `0` off): the GPU side asks a range that is part held runs, part views, a
/// part at a time (`vexport_gpu::title_memory_held_runs_hook`), so runs inside its larger buffers may be promoted.
fn parts() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VEXPORT_PAGES_WATCHED_PARTS").is_none_or(|v| v != "0"));
    *ON
}

/// The held runs in `[from, to)`, in address order (`vexport_gpu::title_memory_held_runs_hook`): none with
/// `VEXPORT_PAGES_WATCHED_PARTS=0`, or when the state is busy (the GPU side then gives them back instead).
fn held_runs_in(from: usize, to: usize) -> Vec<(usize, usize)> {
    if !parts() || HELD.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let Ok(state) = STATE.try_lock() else { return Vec::new() };
    state.runs.range(..to).filter(|(base, (len, _))| *base + *len > from).map(|(&base, (len, _))| (base, *len)).collect()
}

/// Tests: called by [`promote`] once the new memory is there and before its bytes are, with its address.
#[cfg(test)]
pub(super) static TEST_GAP: Mutex<Option<Box<dyn FnOnce(usize) + Send>>> = Mutex::new(None);

/// Tests: promote whatever the class (the tests' pages have none noted).
fn test_any_class() -> bool {
    #[cfg(test)]
    if TEST_ON.with(|t| t.get()) {
        return true;
    }
    false
}

/// Whether runs may be taken (`VEXPORT_PAGES_WATCHED=1`, and none of what rules it out, above).
pub(super) fn on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let asked = std::env::var_os("VEXPORT_PAGES_WATCHED").is_some_and(|v| v == "1");
        let window = std::env::var_os("VEXPORT_SECTION_WINDOW").is_none_or(|v| v != "0");
        let on = asked && window && !super::on_wine() && !super::lazy::on() && !vexport_gpu::title_one_copy_sections();
        if asked {
            tracing::info!(
                on,
                most_mb = most() >> 20,
                "physical pages mapped at one address held as write-watched memory (VEXPORT_PAGES_WATCHED); not with \
                 VEXPORT_LAZY_PAGES, VEXPORT_TITLE_ONE_COPY, VEXPORT_SECTION_WINDOW=0 or Wine"
            );
        }
        on
    });
    // (Lazy pages are asked each time: tests switch them per thread.)
    if super::lazy::on() {
        return false;
    }
    #[cfg(test)]
    if TEST_ON.with(|t| t.get()) {
        return true;
    }
    *ON
}

/// The most bytes held at once (`VEXPORT_PAGES_WATCHED_MB`, 2048 by default).
fn most() -> usize {
    static MOST: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("VEXPORT_PAGES_WATCHED_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(2048) << 20
    });
    *MOST
}

/// 64 KiB pages of title memory (by address) the kernel has been told to write into (`ReadFile`, `fread`,
/// DirectStorage's reads into memory): never promoted. A read the kernel goes on with after the call writes into the
/// pages it locked at its start; were they a view promoted meanwhile, the bytes would land in the section's copy, which
/// the promotion gives back, and the title's would keep what was there (session play-1203-163855: the title crashed
/// on a null pointer 85 s in). Held with the lock for the whole of a promotion, so a write is either known before a
/// promotion starts or waits until it is done.
static KERNEL_TARGETS: LazyLock<Mutex<std::collections::HashSet<usize>>> = LazyLock::new(Default::default);

fn kernel_targets() -> MutexGuard<'static, std::collections::HashSet<usize>> {
    KERNEL_TARGETS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The kernel is about to write `[at, at + len)` (before the call is made): its pages are never promoted, and runs
/// held there go back to their section first, so whatever the kernel writes later lands where the title reads.
pub(super) fn kernel_target(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let (first, last) = (at / PAGE, (at + len - 1) / PAGE);
    {
        let mut targets = kernel_targets();
        targets.extend(first..=last);
    }
    if HELD.load(Ordering::Acquire) == 0 {
        return;
    }
    let held: Vec<usize> = {
        let state = state();
        state
            .runs
            .range(..=last * PAGE)
            .filter(|(base, (len, _))| *base + *len > first * PAGE)
            .map(|(&base, _)| base)
            .collect()
    };
    for base in held {
        move_back(base);
    }
}

/// Tests: forget that the kernel wrote `[at, at + len)` (other tests get the same addresses again).
#[cfg(test)]
pub(super) fn forget_kernel_targets(at: usize, len: usize) {
    let mut targets = kernel_targets();
    for p in at / PAGE..=(at + len - 1) / PAGE {
        targets.remove(&p);
    }
}

/// The title calls `VirtualFree` on `[at, at + size)` (its own placeholders: split, joined, decommitted or
/// released). On a view such a call fails and changes nothing; on a held run, which is private memory, it would
/// succeed and throw its bytes away. So held runs the range touches go back to their section first and are never
/// taken again, and the call meets views, as always.
pub(super) fn title_freeing(at: usize, size: usize) {
    if HELD.load(Ordering::Acquire) == 0 {
        return;
    }
    // `size` 0 frees the allocation at `at`: a held run is an allocation of its own, so only one at `at` itself.
    let end = if size == 0 { at + 1 } else { at.saturating_add(size) };
    let held: Vec<usize> = {
        let state = state();
        state.runs.range(..end).filter(|(base, (len, _))| *base + *len > at).map(|(&base, _)| base).collect()
    };
    for base in held {
        move_back(base);
    }
}

/// How long a run stays mapped at one address before it is promoted (`VEXPORT_PAGES_WATCHED_AFTER_MS`, 5000).
fn after() -> Duration {
    static AFTER: LazyLock<Duration> = LazyLock::new(|| {
        let ms = std::env::var("VEXPORT_PAGES_WATCHED_AFTER_MS").ok().and_then(|v| v.trim().parse::<u64>().ok());
        Duration::from_millis(ms.unwrap_or(5000))
    });
    *AFTER
}

/// A section page: the section (by address) and the page's index in it.
type Key = (usize, usize);

fn key(slice: &Slice, k: usize) -> Key {
    (Arc::as_ptr(&slice.section) as usize, slice.index + k)
}

#[derive(Default)]
struct State {
    /// Runs held: address → (bytes, what they show).
    runs: BTreeMap<usize, (usize, Slice)>,
    /// The address of the run holding each section page held.
    pages: HashMap<Key, usize>,
    /// Section pages something of ours is writing in their section now (DirectStorage), with how many writers.
    busy: HashMap<Key, u32>,
    /// Bytes held.
    bytes: usize,
    /// Section pages that went back to their section while mapped: never taken again.
    bounced: std::collections::HashSet<Key>,
    /// Runs the title mapped that may be promoted: address → (bytes, what they show, when mapped).
    mapped: BTreeMap<usize, (usize, Slice, Instant)>,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(Default::default);
/// Whether any run is held, read without the lock.
static HELD: AtomicUsize = AtomicUsize::new(0);

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs being moved back into their section: a thread that faults in one waits ([`handler`]).
static MOVING: LazyLock<(Mutex<Vec<(usize, usize)>>, Condvar)> = LazyLock::new(Default::default);
static MOVING_ANY: AtomicUsize = AtomicUsize::new(0);

/// Taken, given back, moved back while mapped, and threads that waited for a move.
pub(super) static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const TAKEN: usize = 0;
const TAKEN_BYTES: usize = 1;
const RELEASED: usize = 2;
const MOVED: usize = 3;
const WAITED: usize = 4;
/// GPU-side askings that failed on a run in the middle of its move ([`give_back_in`]).
const ASKED_MOVING: usize = 5;

fn install() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: a handler that only acts on faults inside runs being moved (first in the chain, so ahead of the
        // guards' and the safe copy's handlers: a thread that reads a run while it moves waits for it instead of
        // failing).
        unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
    });
}

/// A fault inside a run being moved waits for the move to end, then the access is tried again.
unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    if MOVING_ANY.load(Ordering::Acquire) == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the system's exception record.
    let address = unsafe {
        let record = &*(*info).ExceptionRecord;
        if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        record.ExceptionInformation[1]
    };
    let inside = |moving: &Vec<(usize, usize)>| moving.iter().any(|&(at, len)| (at..at + len).contains(&address));
    let (lock, done) = &*MOVING;
    let mut moving = lock.lock().unwrap_or_else(|e| e.into_inner());
    if !inside(&moving) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    COUNTS[WAITED].fetch_add(1, Ordering::Relaxed);
    while inside(&moving) {
        moving = done.wait_timeout(moving, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
    }
    EXCEPTION_CONTINUE_EXECUTION
}

/// Whether `base` is a run held here.
pub(super) fn is_held(base: usize) -> bool {
    HELD.load(Ordering::Acquire) != 0 && state().runs.contains_key(&base)
}

/// The title mapped `[base, base + len)` to `slice`'s pages: a candidate for promotion once it has stayed
/// ([`promote_due`]). The thread that promotes is started with the first.
pub(super) fn note_mapped(base: usize, len: usize, slice: &Slice) {
    if !on() {
        return;
    }
    state().mapped.insert(base, (len, slice.clone(), Instant::now()));
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        vexport_gpu::title_memory_held_hook(give_back_in);
        vexport_gpu::title_memory_held_runs_hook(held_runs_in);
    });
    #[cfg(test)]
    if TEST_ON.with(|t| t.get()) {
        return; // tests promote on their own thread
    }
    static THREAD: Once = Once::new();
    THREAD.call_once(|| {
        let _ = std::thread::Builder::new().name("vexport pages watched".into()).spawn(|| {
            let mut tick = 0u32;
            loop {
                std::thread::sleep(Duration::from_millis(50));
                give_back_asked();
                tick += 1;
                if tick % 10 == 0 {
                    promote_due(after());
                }
                if tick % 200 == 0 {
                    status();
                }
            }
        });
    });
}

/// A section is dropped: what [`State::bounced`] says of its pages goes (a later section may get its address).
/// Only noted here: a section can be dropped with [`STATE`] held (a run or candidate let go of under it); the notes
/// go at the next promotion ([`forget_gone`]), before any page of a later section at the address is looked at.
pub(super) fn section_gone(section: usize) {
    if !ANY_BOUNCED.load(Ordering::Relaxed) {
        return; // nothing to forget (and the switch off: nothing kept)
    }
    GONE.lock().unwrap_or_else(|e| e.into_inner()).push(section);
}

/// Whether any page was ever bounced ([`State::bounced`]).
static ANY_BOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sections dropped since [`forget_gone`] last ran.
static GONE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Forgets what [`State::bounced`] says of dropped sections' pages.
fn forget_gone(state: &mut State) {
    let gone = std::mem::take(&mut *GONE.lock().unwrap_or_else(|e| e.into_inner()));
    if !gone.is_empty() && !state.bounced.is_empty() {
        let gone: std::collections::HashSet<usize> = gone.into_iter().collect();
        state.bounced.retain(|(s, _)| !gone.contains(s));
    }
}

/// Held runs the GPU side asked to have back ([`give_back_in`]), by address.
static GIVE_BACK: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The GPU side found `[from, to)` neither all views nor one allocation because of held runs in it
/// (`vexport_gpu::title_memory_held_hook`): they go back to being views and are never taken again. Called on the
/// GPU side's threads, with its locks held, so it only notes them: the thread of [`note_mapped`] moves them within
/// 50 ms ([`give_back_asked`]). Whether there were any.
pub(super) fn give_back_in(from: usize, to: usize) -> bool {
    // A run being promoted or moved back is neither a view nor held in the middle of its move: the asking failed
    // because of that moment, and the range is asked again next time. (Told "nothing held" instead, the GPU side
    // copied it whole for good: play-1203-175824, the title's 174 MB heap, 1.4 fps.)
    if MOVING_ANY.load(Ordering::Acquire) != 0 {
        match MOVING.0.try_lock() {
            Ok(moving) => {
                if moving.iter().any(|&(at, len)| at < to && from < at + len) {
                    COUNTS[ASKED_MOVING].fetch_add(1, Ordering::Relaxed);
                    return true;
                }
            }
            Err(_) => return true,
        }
    }
    if HELD.load(Ordering::Acquire) == 0 {
        return false;
    }
    let held: Vec<usize> = {
        let Ok(state) = STATE.try_lock() else {
            return true; // busy: the range is asked again next time, which costs a whole copy at most
        };
        state.runs.range(..to).filter(|(base, (len, _))| *base + *len > from).map(|(&base, _)| base).collect()
    };
    if held.is_empty() {
        return false;
    }
    GIVE_BACK.lock().unwrap_or_else(|e| e.into_inner()).extend(held);
    true
}

/// Moves back the runs [`give_back_in`] noted.
pub(super) fn give_back_asked() {
    let mut asked = std::mem::take(&mut *GIVE_BACK.lock().unwrap_or_else(|e| e.into_inner()));
    asked.sort_unstable();
    asked.dedup();
    if !asked.is_empty() {
        tracing::info!(runs = asked.len(), "held runs the GPU side could not watch go back to being views (VEXPORT_PAGES_WATCHED)");
    }
    for base in asked {
        move_back(base);
    }
}

/// The most bytes promoted in one pass of the thread (`VEXPORT_PAGES_WATCHED_TICK_MB`, 32): a promotion copies its
/// bytes with the mapping lock held, which the title's own mapping calls wait for.
fn tick_most() -> usize {
    static MOST: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("VEXPORT_PAGES_WATCHED_TICK_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(32) << 20
    });
    *MOST
}

/// Promotes runs mapped at least `stayed` ago that may be ([`promote`]), oldest first, up to [`tick_most`] bytes
/// (all of them when `stayed` is zero: tests); drops candidates that are gone. The mapping lock is taken for each.
pub(super) fn promote_due(stayed: Duration) {
    let most = if stayed.is_zero() { usize::MAX } else { tick_most() };
    let physical = super::physical();
    let now = Instant::now();
    let due: Vec<(usize, usize, Slice)> = {
        let mut state = state();
        // Still mapped as noted (the same view at the same address), or forgotten.
        state.mapped.retain(|base, (len, slice, _)| {
            physical.views.get(base).is_some_and(|(l, s)| {
                *l == *len && Arc::ptr_eq(&s.section, &slice.section) && s.index == slice.index
            })
        });
        let mut due: Vec<(Instant, usize, usize, Slice)> = state
            .mapped
            .iter()
            .filter(|(_, (_, _, at))| now.duration_since(*at) >= stayed)
            .map(|(&base, (len, slice, at))| (*at, base, *len, slice.clone()))
            .collect();
        due.sort_by_key(|d| d.0);
        due.into_iter().map(|(_, base, len, slice)| (base, len, slice)).collect()
    };
    drop(physical);
    let mut done = 0usize;
    for (base, len, slice) in due {
        if done >= most {
            break;
        }
        let mut physical = super::physical();
        // Still the view noted (it may have changed while the lock was let go).
        let same = physical.views.get(&base).is_some_and(|(l, s)| {
            *l == len && Arc::ptr_eq(&s.section, &slice.section) && s.index == slice.index
        });
        state().mapped.remove(&base);
        if same && promote(&mut physical, base, len, &slice) {
            done += len;
        }
    }
}

/// Replaces the view `[base, base + len)` of `slice`'s pages by write-watched private memory holding its bytes, if
/// no other address shows those pages, none of them went back while mapped or is being written in its section,
/// and the cap allows. Called with the mapping lock held (`physical`), so no mapping changes meanwhile; the
/// title's threads may use the range, and wait while it changes ([`handler`]). True if promoted.
fn promote(physical: &mut Physical, base: usize, len: usize, slice: &Slice) -> bool {
    let refuse = |why: usize| {
        REFUSED[why].fetch_add(len as u64, Ordering::Relaxed);
        false
    };
    if !on() || len == 0 || len % PAGE != 0 {
        return false;
    }
    let n = len / PAGE;
    {
        let mut state = state();
        forget_gone(&mut state);
        if state.runs.contains_key(&base)
            || state.bytes + len > most()
            || (0..n).any(|k| {
                let key = key(slice, k);
                state.pages.contains_key(&key) || state.busy.contains_key(&key) || state.bounced.contains(&key)
            })
        {
            return refuse(R_STATE);
        }
    }
    {
        let shown = super::SHOWN.read().unwrap_or_else(|e| e.into_inner());
        let only_here = |k: usize| {
            let at = shown.at(&Slice { section: slice.section.clone(), index: slice.index + k });
            at.len() == 1 && at[0].0 == base + k * PAGE
        };
        if !(0..n).all(only_here) {
            return refuse(R_SHOWN);
        }
    }
    if physical.views.get(&base).is_none_or(|(l, _)| *l != len) {
        return false;
    }
    // Memory shaders write only with `VEXPORT_PAGES_WATCHED_GPU_WRITTEN=1`: a promotion tells the GPU side the
    // bytes are the same (`title_memory_became_private`), so nothing is sent again but what may have been written;
    // before that it was told of a new mapping, which sends the range again from the title's bytes and so undoes,
    // in memory shaders write and that is not copied back, what they wrote (two crashes on null pointers in the
    // title's data, play-1203-163855 and play-1203-164421, either that or the title's `VirtualFree`). Never with the
    // GPU side using title memory in place (`VEXPORT_INPLACE`): it opens the pages by their section.
    if !test_any_class()
        && !vexport_gpu::title_memory_gpu_never_writes(base, len)
        && (!gpu_written() || vexport_gpu::title_memory_in_place())
    {
        return refuse(R_CLASS);
    }
    // Nor a run inside a larger buffer the GPU side copies, unless it asks such ranges a part at a time
    // (`VEXPORT_PAGES_WATCHED_PARTS`, on): its range would be part views and part this run, which neither the guards
    // nor the kernel's write watch can watch alone, and it was copied whole every time (play-1203-165247, 1.2 fps).
    // Bounced: not asked about again.
    if !parts() && vexport_gpu::title_memory_buffer_straddles(base, len) {
        let mut state = state();
        for i in 0..len / PAGE {
            ANY_BOUNCED.store(true, Ordering::Relaxed);
            state.bounced.insert(key(slice, i));
        }
        return refuse(R_STRADDLE);
    }
    // Held to the end: a kernel write announced meanwhile waits for the run to be held, then moves it back.
    let targets = kernel_targets();
    if (base / PAGE..(base + len) / PAGE).any(|p| targets.contains(&p)) {
        return refuse(R_KERNEL);
    }
    // Every page committed in the section (a view's pages are already; this also says where they are).
    let Some(from) = slice.section.window(slice.index, n) else { return false };
    // As `XMemMapPhysicalPages` does around a change: no read of title memory in place falls into the gap, and the
    // GPU side's guards over the range go first (outside our state lock: it may take locks of the GPU side).
    let _changing = vexport_gpu::title_memory_remapping_of(&[(base, len)]);
    begin_moving(base, len);
    let mut old = 0;
    // SAFETY: the title's view of our section; reads go on, writes wait ([`handler`]).
    unsafe { VirtualProtect(base as *const c_void, len, PAGE_READONLY, &mut old) };
    // The same bytes from now on: the GPU side forgets its guards over the range and says which blocks it did not
    // know unwritten. (After the range is read-only and the title's writes wait: a write to a block the guards
    // forgot meanwhile meets our handler, not theirs.)
    let unknown = vexport_gpu::title_memory_became_private(base, len);
    // SAFETY: our view, unmapped to the placeholder it was mapped over, then that placeholder replaced by committed
    // private memory with the write watch.
    // Made no-access: new memory reads as zeros, and a title thread reading the range before our copy is in would
    // read them (a null pointer: play-1203-175146, three threads at once, and likely the two crashes before). With
    // no access it faults, and waits in [`handler`] until the move is over.
    let replaced = unsafe {
        UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut c_void }, MEM_PRESERVE_PLACEHOLDER);
        VirtualAlloc2(
            GetCurrentProcess(),
            base as *const c_void,
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        )
    } as usize
        == base;
    if !replaced {
        // The view back as it was.
        // SAFETY: our section, over the placeholder left at `base`.
        let back = unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        end_moving(base, len);
        tracing::warn!(base = format_args!("{base:#x}"), back = back.Value as usize == base, "a run could not be promoted");
        vexport_gpu::title_memory_remapped(base, len);
        if back.Value as usize == base {
            vexport_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
        }
        return false;
    }
    // Our thread has to write the bytes in, and a protection is the process's, not a thread's: the process's other
    // threads are held while the run is writable and not yet filled ([`Paused`]), so none sees it so.
    #[cfg(test)]
    if let Some(gap) = TEST_GAP.lock().unwrap_or_else(|e| e.into_inner()).take() {
        gap(base);
    }
    let paused = Paused::others();
    // SAFETY: the section's committed pages through its own view, into the private run just made; then the
    // section's copy is given back (not read again before the bytes come back, `copy_back`). Nothing here takes a
    // lock or allocates: the threads held may hold any.
    unsafe {
        VirtualProtect(base as *const c_void, len, PAGE_READWRITE, &mut old);
        std::ptr::copy_nonoverlapping(from as *const u8, base as *mut u8, len);
        VirtualAlloc(from as *const c_void, len, MEM_RESET, PAGE_READWRITE);
        // Our copy is no write of the title's: the write watch starts clean, but for the blocks the GPU side did
        // not know unwritten, whose pages are written again as they are (the title's writes still wait), so that its
        // next asking finds them as a guard asking would have.
        windows_sys::Win32::System::Memory::ResetWriteWatch(base as *const c_void, len);
        for &block in &unknown {
            let block_at = block * PAGE;
            if block_at < base || block_at >= base + len {
                continue;
            }
            for page in (block_at..block_at + PAGE).step_by(4096) {
                let p = page as *mut u8;
                p.write_volatile(p.read_volatile());
            }
        }
    }
    drop(paused);
    {
        let mut state = state();
        for k in 0..n {
            state.pages.insert(key(slice, k), base);
        }
        state.runs.insert(base, (len, slice.clone()));
        state.bytes += len;
        HELD.store(state.runs.len(), Ordering::Release);
    }
    end_moving(base, len);
    install();
    let n = COUNTS[TAKEN].fetch_add(1, Ordering::Relaxed);
    COUNTS[TAKEN_BYTES].fetch_add(len as u64, Ordering::Relaxed);
    if n < 32 {
        tracing::info!(at = format_args!("{base:#x}"), len, "a run promoted to write-watched memory (VEXPORT_PAGES_WATCHED)");
    }
    said();
    true
}

/// Says once, then every 4096th run, what is held.
fn said() {
    let n = COUNTS[TAKEN].load(Ordering::Relaxed);
    if n == 1 || n % 4096 == 0 {
        tracing::info!(
            runs_taken = n,
            taken_mb = COUNTS[TAKEN_BYTES].load(Ordering::Relaxed) >> 20,
            held_mb = state_bytes() >> 20,
            given_back = COUNTS[RELEASED].load(Ordering::Relaxed),
            moved_while_mapped = COUNTS[MOVED].load(Ordering::Relaxed),
            threads_waited = COUNTS[WAITED].load(Ordering::Relaxed),
            "physical pages held as write-watched memory (VEXPORT_PAGES_WATCHED)"
        );
    }
}

fn state_bytes() -> usize {
    STATE.try_lock().map(|s| s.bytes).unwrap_or(0)
}

/// Copies a run's bytes back into its section (committing its pages there first). False if the section has no
/// view or will not commit.
fn copy_back(base: usize, len: usize, slice: &Slice) -> bool {
    let Some(to) = slice.section.window(slice.index, len / PAGE) else { return false };
    // SAFETY: the run's private bytes, readable, into committed pages of the section's own view.
    unsafe { std::ptr::copy_nonoverlapping(base as *const u8, to as *mut u8, len) };
    true
}

/// The title unmaps `[base, base + len)`: if it is a run held here, its bytes go back to its section and the range
/// becomes a placeholder again (as an unmapped view leaves it). True if it was one (the caller unmaps nothing);
/// false otherwise.
pub(super) fn release(base: usize, len: usize) -> bool {
    if HELD.load(Ordering::Acquire) == 0 {
        return false;
    }
    let mut state = state();
    let Some(&(held, ref slice)) = state.runs.get(&base) else { return false };
    let slice = slice.clone();
    if held != len {
        tracing::error!(base = format_args!("{base:#x}"), len, held, "a held run unmapped by another length");
    }
    // Other title threads may still use parts of the run that the caller maps again as views (an unmapping of part
    // of it): their writes wait out the copy ([`handler`]), and then meet the gap the caller's remapping covers.
    begin_moving(base, held);
    let mut old = 0;
    // SAFETY: our private run; reads go on, writes wait.
    unsafe { VirtualProtect(base as *const c_void, held, PAGE_READONLY, &mut old) };
    let copied = copy_back(base, held, &slice);
    if !copied {
        tracing::error!(base = format_args!("{base:#x}"), "a held run's bytes could not go back to its section");
    }
    // SAFETY: our private allocation over the title's placeholder; it becomes a placeholder again.
    unsafe { VirtualFree(base as *mut c_void, held, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
    end_moving(base, held);
    forget(&mut state, base, held, &slice);
    COUNTS[RELEASED].fetch_add(1, Ordering::Relaxed);
    true
}

fn forget(state: &mut State, base: usize, len: usize, slice: &Slice) {
    for k in 0..len / PAGE {
        state.pages.remove(&key(slice, k));
    }
    state.runs.remove(&base);
    state.bytes -= len;
    HELD.store(state.runs.len(), Ordering::Release);
}

/// The section pages of `runs` (each a first slice and a count of pages) are wanted in their section: any held here
/// go back to being views of it, in place, with the title possibly using them ([`move_back`]).
pub(super) fn to_section(runs: &[(Slice, usize)]) {
    if HELD.load(Ordering::Acquire) == 0 {
        return;
    }
    let held: Vec<usize> = {
        let state = state();
        let mut held: Vec<usize> = runs
            .iter()
            .flat_map(|(slice, n)| (0..*n).filter_map(|k| state.pages.get(&key(slice, k)).copied()))
            .collect();
        held.sort_unstable();
        held.dedup();
        held
    };
    for base in held {
        move_back(base);
    }
}

/// Moves the run at `base` back to a view of its section at the same address. The GPU side's guards over it go first
/// (`title_memory_unmapping`, outside our lock: it may take locks of the GPU side); during the move the run is
/// read-only, then a placeholder, then the view; a thread that faults in it meanwhile waits ([`handler`]). The GPU
/// side is told afterwards: a remapping (it copies the range again) and the view.
fn move_back(base: usize) {
    let len = match state().runs.get(&base) {
        Some(&(len, _)) => len,
        None => return,
    };
    vexport_gpu::title_memory_unmapping(base, len);
    let mut state = state();
    let Some((len, slice)) = state.runs.get(&base).cloned() else { return };
    begin_moving(base, len);
    let mut old = 0;
    // SAFETY: our private run; reads go on, writes wait ([`handler`]).
    unsafe { VirtualProtect(base as *const c_void, len, PAGE_READONLY, &mut old) };
    let copied = copy_back(base, len, &slice);
    // SAFETY: our private allocation, back to a placeholder; then the section's view over it.
    let view = unsafe {
        VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        MapViewOfFile3(
            slice.section.handle,
            GetCurrentProcess(),
            base as *const c_void,
            (slice.index * PAGE) as u64,
            len,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    let mapped = view.Value as usize == base;
    if !copied || !mapped {
        tracing::error!(
            base = format_args!("{base:#x}"),
            copied,
            mapped,
            error = %std::io::Error::last_os_error(),
            "a held run did not go back to its section"
        );
    }
    forget(&mut state, base, len, &slice);
    // Shown elsewhere or written in its section while mapped: never taken again.
    for k in 0..len / PAGE {
        ANY_BOUNCED.store(true, Ordering::Relaxed);
            state.bounced.insert(key(&slice, k));
    }
    drop(state);
    end_moving(base, len);
    COUNTS[MOVED].fetch_add(1, Ordering::Relaxed);
    if mapped {
        vexport_gpu::title_memory_remapped(base, len);
        vexport_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
    }
}

/// The process's other threads, suspended until dropped (each known suspended: `GetThreadContext` waits for it).
/// Everything is asked and allocated before the first is held, and nothing after; the holder must take no lock and
/// allocate nothing until it drops this, since a held thread may hold any lock. Kernel locks are never held by a
/// suspended thread (suspension takes it on its way back to user mode).
struct Paused(Vec<windows_sys::Win32::Foundation::HANDLE>);

impl Paused {
    fn others() -> Paused {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
        };
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcessId, GetCurrentThreadId, OpenThread, SuspendThread, THREAD_GET_CONTEXT,
            THREAD_SUSPEND_RESUME,
        };
        let (me, process) = unsafe { (GetCurrentThreadId(), GetCurrentProcessId()) };
        let mut threads = Vec::with_capacity(512);
        // SAFETY: a snapshot of the system's threads, walked and closed; ours opened for suspending.
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snapshot == INVALID_HANDLE_VALUE {
                return Paused(threads);
            }
            let mut entry: THREADENTRY32 = std::mem::zeroed();
            entry.dwSize = size_of::<THREADENTRY32>() as u32;
            let mut more = Thread32First(snapshot, &mut entry) != 0;
            while more {
                if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
                    let thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, entry.th32ThreadID);
                    if !thread.is_null() {
                        threads.push(thread);
                    }
                }
                more = Thread32Next(snapshot, &mut entry) != 0;
            }
            CloseHandle(snapshot);
        }
        // Held from here: no allocation (a thread that fails to suspend is closed when dropped, with the others).
        let mut held = Paused(threads);
        // SAFETY: threads of ours, opened above.
        unsafe {
            for thread in &mut held.0 {
                if SuspendThread(*thread) == u32::MAX {
                    CloseHandle(*thread);
                    *thread = std::ptr::null_mut();
                    continue;
                }
                // Suspension is asked, not done: this returns once the thread is.
                let mut context: CONTEXT = std::mem::zeroed();
                context.ContextFlags = 0x0010_0001; // CONTEXT_CONTROL (AMD64)
                GetThreadContext(*thread, &mut context);
            }
        }
        held
    }
}

impl Drop for Paused {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::ResumeThread;
        // SAFETY: threads this suspended.
        unsafe {
            for &thread in &self.0 {
                if !thread.is_null() {
                    ResumeThread(thread);
                    CloseHandle(thread);
                }
            }
        }
    }
}

/// `[base, base + len)` is being moved: faults in it wait ([`handler`]).
fn begin_moving(base: usize, len: usize) {
    install();
    let mut moving = MOVING.0.lock().unwrap_or_else(|e| e.into_inner());
    moving.push((base, len));
    MOVING_ANY.fetch_add(1, Ordering::AcqRel);
}

/// The move of `[base, base + len)` is over: those waiting go on.
fn end_moving(base: usize, len: usize) {
    let mut moving = MOVING.0.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = moving.iter().position(|&r| r == (base, len)) {
        moving.swap_remove(i);
    }
    MOVING_ANY.fetch_sub(1, Ordering::AcqRel);
    MOVING.1.notify_all();
}

/// Section pages being written in their section by us (DirectStorage), from [`busy`] until dropped: none of them is
/// taken meanwhile.
pub(super) struct Busy(Vec<Key>);

/// Marks the pages of `runs` busy, after moving back any held (their bytes are about to be written in the section).
pub(super) fn busy(runs: &[(Slice, usize)]) -> Option<Busy> {
    if !on() {
        return None;
    }
    to_section(runs);
    let keys: Vec<Key> = runs.iter().flat_map(|(slice, n)| (0..*n).map(|k| key(slice, k))).collect();
    let mut state = state();
    // (A run taken between the move above and this lock is moved back too.)
    let late: Vec<usize> = keys.iter().filter_map(|k| state.pages.get(k).copied()).collect();
    for k in &keys {
        *state.busy.entry(*k).or_default() += 1;
    }
    drop(state);
    for base in late {
        move_back(base);
    }
    Some(Busy(keys))
}

impl Drop for Busy {
    fn drop(&mut self) {
        let mut state = state();
        for k in &self.0 {
            if let Some(n) = state.busy.get_mut(k) {
                *n -= 1;
                if *n == 0 {
                    state.busy.remove(k);
                }
            }
        }
    }
}
