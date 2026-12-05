//! Physical pages committed on first use (`VEXPORT_LAZY_PAGES=1`; off by default).
//!
//! Without it, mapping physical pages commits them at once ([`super::show`] →
//! `Section::commit_shown`). A title maps pages wherever it reserved address space and places
//! resources there, render targets and depth buffers too, which the PC keeps in video memory:
//! the CPU never touches those pages, yet each one is charged to the commit limit. Another port
//! of the same console family measured 5.4 GB of such mapped pages next to its video-memory
//! targets in a retail game, past the system's commit (XCL, `crates/xcl/src/hle/kernelx/lazy.rs`,
//! GPL-3.0-or-later; ported here with its design, adapted to sections that one page can be
//! shown through at several addresses).
//!
//! With the switch, a mapped page whose section page is not committed yet stays reserved
//! address space: the first access, from any thread, faults; the handler commits the page
//! through the faulting view (which commits the section page, so every view of it shows it),
//! marks it committed in its section and lets the access go on. The page holds zeros, as an
//! uncommitted pagefile page does.
//!
//! What a fault does not cover, and how it is covered:
//! - Kernel calls do not fault into the title's handler, they fail: the title's `ReadFile`
//!   (`files.rs`) and DirectStorage's reads (`dstorage.rs`) commit their destination first
//!   ([`ensure`]); DirectStorage's writes through a section's own view commit what they write
//!   already (`Section::window`).
//! - `XMemVirtualQuery` says a lazy page is committed, as the console would ([`is_lazy`]).
//! - The runtime's guards cannot protect a page that is not committed, which leaves its block
//!   unguarded; the page cannot be written without faulting here, and each such commit is told
//!   to the GPU side as a write at every address that shows the page (by a thread of its own:
//!   the handler may run on a thread that holds the GPU side's locks).
//! - Reads that never fault (`ReadProcessMemory`, working-set queries) find the page not there,
//!   which the runtime's readers already take as memory with nothing in it.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, LazyLock, Mutex, Once, RwLock, Weak};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
    PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualAlloc, VirtualQuery,
};

use super::{PAGE, Section, Slice};

const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

/// Addresses of mapped pages (64 KiB) not committed yet, and the section page each shows.
static LAZY: RwLock<BTreeMap<usize, (Weak<Section>, usize)>> = RwLock::new(BTreeMap::new());

/// Pages committed on first use, and pages left lazy at mapping, since the start.
pub(super) static COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(test)]
thread_local! {
    /// Tests: the switch for mappings made on this thread (plain data, no destructor).
    pub(super) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether mappings leave uncommitted pages lazy (`VEXPORT_LAZY_PAGES=1`). Not under Wine,
/// where sections are committed whole.
pub(super) fn on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var_os("VEXPORT_LAZY_PAGES").is_some_and(|v| v == "1") && !super::on_wine();
        if on {
            tracing::info!("physical pages: committed on first use (VEXPORT_LAZY_PAGES=1)");
        }
        on
    });
    #[cfg(test)]
    if TEST_ON.with(|t| t.get()) {
        return true;
    }
    *ON
}

fn lazy_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, (Weak<Section>, usize)>> {
    LAZY.read().unwrap_or_else(|e| e.into_inner())
}

fn lazy_write() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, (Weak<Section>, usize)>> {
    LAZY.write().unwrap_or_else(|e| e.into_inner())
}

fn install() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: a handler that only acts on addresses in `LAZY` (first in the chain, so ahead of
        // the guards' handler, which never sees these pages: they cannot be protected).
        unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
        // The thread that tells the GPU side and writes the 30 s line, from the start.
        let _ = notifier();
    });
}

/// Pages committed here go to the GPU side as writes, from a thread of their own.
fn notifier() -> &'static Mutex<Sender<(Weak<Section>, usize)>> {
    static TX: LazyLock<Mutex<Sender<(Weak<Section>, usize)>>> = LazyLock::new(|| {
        let (tx, rx) = channel::<(Weak<Section>, usize)>();
        std::thread::Builder::new()
            .name("vexport lazy pages".into())
            .spawn(move || {
                let mut last = std::time::Instant::now();
                loop {
                    let got = rx.recv_timeout(std::time::Duration::from_secs(5));
                    if matches!(got, Err(std::sync::mpsc::RecvTimeoutError::Disconnected)) {
                        break;
                    }
                    if last.elapsed() >= std::time::Duration::from_secs(30) {
                        last = std::time::Instant::now();
                        let c = counts();
                        tracing::info!(
                            committed_on_first_use_mb = c.first_use * 64 / 1024,
                            never_committed_mb = c.distinct_lazy_pages * 64 / 1024,
                            never_committed_pages = c.distinct_lazy_pages,
                            lazy_mappings = c.lazy_mappings,
                            "physical pages committed on first use (VEXPORT_LAZY_PAGES): never_committed_mb is the commit saved now (distinct pages, each counted once however many addresses show it)"
                        );
                    }
                    let Ok((section, index)) = got else { continue };
                    let Some(section) = section.upgrade() else { continue };
                    let shown = super::SHOWN.read().unwrap_or_else(|e| e.into_inner()).at(&Slice { section, index });
                    for (at, len) in shown {
                        vexport_gpu::title_memory_written(at, len, true);
                    }
                }
            })
            .expect("the lazy pages' thread");
        Mutex::new(tx)
    });
    &TX
}

/// The view `[base, base + len)` shows `slice`'s pages: each whose section page is not
/// committed yet is left lazy instead of committed. True (nothing can fail here).
pub(super) fn mark(base: usize, len: usize, slice: &Slice) -> bool {
    install();
    let section = &slice.section;
    let mut lazy = lazy_write();
    for k in 0..len / PAGE {
        let index = slice.index + k;
        if index >= section.pages {
            break;
        }
        let committed = section.committed[index / 64].load(Ordering::Acquire) >> (index % 64) & 1 != 0;
        let at = base + k * PAGE;
        if committed {
            lazy.remove(&at);
        } else {
            lazy.insert(at, (Arc::downgrade(section), index));
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
        }
    }
    true
}

/// The view `[base, base + len)` is unmapped: its pages are no longer anyone's to commit.
pub(super) fn forget(base: usize, len: usize) {
    let mut lazy = lazy_write();
    if lazy.is_empty() {
        return;
    }
    let gone: Vec<usize> = lazy.range(base..base.saturating_add(len)).map(|(&at, _)| at).collect();
    for at in gone {
        lazy.remove(&at);
    }
}

/// Whether the page at `at` is mapped and not committed yet (it reads as zeros, on first use).
pub(crate) fn is_lazy(at: usize) -> bool {
    let lazy = lazy_read();
    !lazy.is_empty() && lazy.contains_key(&(at & !(PAGE - 1)))
}

/// Commits the page at `page` if it is a lazy one; true if it was. Under the write lock, so that
/// two threads first touching it together commit it once (the second finds it committed).
///
/// # Safety
/// `page` is a 64 KiB-aligned address.
unsafe fn commit(page: usize) -> bool {
    let mut lazy = lazy_write();
    let Some((section, index)) = lazy.remove(&page) else {
        return false;
    };
    // SAFETY: `page` is a view of a reserved section (recorded at mapping, removed at unmapping):
    // committing it commits the section page, for every view.
    if unsafe { VirtualAlloc(page as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        tracing::warn!(at = format_args!("{page:#x}"), error = %std::io::Error::last_os_error(), "a lazy physical page could not be committed");
        return false;
    }
    if let Some(s) = section.upgrade() {
        s.committed[index / 64].fetch_or(1 << (index % 64), Ordering::AcqRel);
    }
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    if let Ok(tx) = notifier().lock() {
        let _ = tx.send((section, index));
    }
    true
}

/// The lazy pages of `[at, at + len)` committed: memory a kernel call is about to write or read.
pub(crate) fn ensure(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let pages: Vec<usize> = {
        let lazy = lazy_read();
        if lazy.is_empty() {
            return;
        }
        lazy.range((at & !(PAGE - 1))..at.saturating_add(len)).map(|(&p, _)| p).collect()
    };
    for page in pages {
        // SAFETY: aligned addresses taken from the table.
        unsafe { commit(page) };
    }
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes a valid record.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let (access, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
    let page = at & !(PAGE - 1);
    let lazy = lazy_read().contains_key(&page);
    // Ours: commit it. Not (or no longer) ours: the access goes on only if it is allowed now,
    // which is the case when another thread committed the same page a moment ago (XCL's rule).
    // A guard's fault (a read-only page written) is not allowed and goes on to the guards.
    // SAFETY: an aligned address from the table; plain queries.
    if lazy && unsafe { commit(page) } || unsafe { allows(access, at) } {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

/// Whether the access `access` (0 read, 1 write) at `at` is allowed now.
///
/// # Safety
/// Plain system queries.
unsafe fn allows(access: usize, at: usize) -> bool {
    // SAFETY: plain data, zeroed.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    if unsafe { VirtualQuery(at as *const c_void, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0
        || m.State != MEM_COMMIT
        || m.Protect & PAGE_GUARD != 0
    {
        return false;
    }
    let writes = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    let reads = writes | PAGE_READONLY | PAGE_EXECUTE_READ;
    match access {
        0 => m.Protect & reads != 0,
        1 => m.Protect & writes != 0,
        _ => false,
    }
}

/// What the switch has done so far ([`counts`]).
pub(crate) struct Counts {
    /// Pages committed on their first use.
    pub(crate) first_use: u64,
    /// Distinct section pages that are mapped and still not committed: the commit saved now.
    pub(crate) distinct_lazy_pages: u64,
    /// Mapped addresses still lazy (one page can be shown at many).
    pub(crate) lazy_mappings: u64,
}

/// For the log: see [`Counts`].
pub(crate) fn counts() -> Counts {
    let lazy = lazy_read();
    let mut distinct = std::collections::HashSet::new();
    for (section, index) in lazy.values() {
        if let Some(s) = section.upgrade()
            && s.committed[index / 64].load(Ordering::Acquire) >> (index % 64) & 1 == 0
        {
            distinct.insert((Arc::as_ptr(&s) as usize, *index));
        }
    }
    Counts { first_use: COUNTS[0].load(Ordering::Relaxed), distinct_lazy_pages: distinct.len() as u64, lazy_mappings: lazy.len() as u64 }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::{TEST_ON, ensure, is_lazy};

    fn host_state(at: *mut c_void) -> u32 {
        // SAFETY: plain data, zeroed; a valid out pointer.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        assert_ne!(unsafe { windows_sys::Win32::System::Memory::VirtualQuery(at, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) }, 0);
        m.State
    }

    fn title_state(at: *mut c_void) -> u32 {
        // SAFETY: plain data, zeroed.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle.
        assert_eq!(XMemVirtualQuery(unsafe { GetCurrentProcess() }, at, &mut info), 1);
        info.host.State
    }

    /// Pages and a reservation of 64 KiB pages, mapped with the switch on.
    fn lazily_mapped(n: usize) -> (Vec<usize>, *mut c_void) {
        TEST_ON.with(|t| t.set(true));
        let mut pages = vec![0usize; n];
        let mut count = n;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, n, pages.as_ptr()), a);
        (pages, a)
    }

    /// Mapped pages stay uncommitted until used; the title sees them committed all along; the
    /// first access reads zeros and commits the section page, which a second view then shows.
    #[test]
    fn a_lazy_page_is_committed_on_first_use_and_shows_everywhere() {
        if on_wine() {
            return;
        }
        let (pages, a) = lazily_mapped(3);
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        for k in 0..3 {
            assert_eq!(host_state(at(a, k)), MEM_RESERVE, "page {k} left lazy");
            assert!(is_lazy(at(a, k) as usize));
            assert_eq!(title_state(at(a, k)), MEM_COMMIT, "the title sees page {k} committed");
        }
        // SAFETY: mapped read-write (committed on this first touch).
        unsafe {
            assert_eq!(at(a, 2).cast::<u32>().add(5).read_volatile(), 0);
            at(a, 2).cast::<u32>().add(5).write_volatile(0xC0FFEE);
        }
        assert_eq!(host_state(at(a, 2)), MEM_COMMIT);
        assert!(!is_lazy(at(a, 2) as usize));
        assert_eq!(host_state(at(a, 0)), MEM_RESERVE, "untouched pages stay lazy");
        // The same page at a second address: committed there already, with the bytes.
        let b = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert_eq!(XMemMapPhysicalPages(b, 1, pages[2..].as_ptr()), b);
        assert!(!is_lazy(b as usize));
        // SAFETY: mapped and committed.
        assert_eq!(unsafe { b.cast::<u32>().add(5).read_volatile() }, 0xC0FFEE);
        // Unmapping a lazy page forgets it.
        assert_eq!(XMemMapPhysicalPages(at(a, 0), 1, std::ptr::null()), at(a, 0));
        assert!(!is_lazy(at(a, 0) as usize));
        assert!(is_lazy(at(a, 1) as usize));
        TEST_ON.with(|t| t.set(false));
    }

    /// What a kernel call writes is committed first, with no fault.
    #[test]
    fn ensure_commits_without_a_fault() {
        if on_wine() {
            return;
        }
        let (_pages, a) = lazily_mapped(2);
        ensure(a as usize + PAGE + 100, 8);
        assert_eq!(host_state(a.wrapping_byte_add(PAGE)), MEM_COMMIT);
        assert_eq!(host_state(a), MEM_RESERVE, "only the pages asked for");
        TEST_ON.with(|t| t.set(false));
    }

    /// Eight threads first touching the same lazy pages together all go on, and every write stays.
    #[test]
    fn threads_first_touching_one_lazy_page_together_all_go_on() {
        if on_wine() {
            return;
        }
        const THREADS: usize = 8;
        const N: usize = 32;
        let (_pages, a) = lazily_mapped(N);
        let base = a as usize;
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    for i in 0..N {
                        barrier.wait();
                        // SAFETY: mapped pages, committed on first touch by whichever thread is first.
                        unsafe { ((base + i * PAGE + t * 64) as *mut u64).write_volatile((i * THREADS + t) as u64) };
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("no access was refused");
        }
        for i in 0..N {
            for t in 0..THREADS {
                // SAFETY: committed by now.
                assert_eq!(unsafe { ((base + i * PAGE + t * 64) as *const u64).read_volatile() }, (i * THREADS + t) as u64);
            }
        }
        TEST_ON.with(|t| t.set(false));
    }
}
