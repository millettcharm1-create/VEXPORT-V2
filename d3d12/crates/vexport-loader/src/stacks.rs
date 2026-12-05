//! Where every thread is: `VEXPORT_STACKS=<seconds>[,<seconds>...]` prints
//! each thread's unwound stack as `module+rva` that many seconds after
//! [`dump_stacks_on_schedule`], to find what a title waits on.

use std::ffi::c_void;
use std::io::Write as _;
use std::os::windows::io::AsRawHandle as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation, ThreadQuerySetWin32StartAddress,
};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext,
};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA};
use windows_sys::Win32::System::SystemInformation::GetLocalTime;
use windows_sys::Win32::Foundation::SYSTEMTIME;
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, OpenThread, ResumeThread,
    SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

use crate::crash::{MAX_FRAMES, unwind_into};
use crate::symbols::Symbols;

/// Reads `VEXPORT_STACKS` and, if set, starts a thread that prints every
/// thread's stack at each listed time (seconds from now).
pub fn dump_stacks_on_schedule() {
    let Ok(list) = std::env::var("VEXPORT_STACKS") else {
        return;
    };
    let times = schedule(&list);
    let start = std::time::Instant::now();
    std::thread::spawn(move || {
        for at in times {
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            dump_stacks();
        }
    });
}

/// The times in a `VEXPORT_STACKS` list (seconds, comma-separated), in
/// order. Negative times are now; times no `Duration` holds (`inf`, `NaN`,
/// `1e20`) are left out instead of panicking the dump thread.
fn schedule(list: &str) -> Vec<std::time::Duration> {
    let mut times: Vec<_> = list
        .split(',')
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .filter(|t| !t.is_nan())
        .filter_map(|t| std::time::Duration::try_from_secs_f64(t.max(0.0)).ok())
        .collect();
    times.sort();
    times
}

/// `THREAD_BASIC_INFORMATION` (ntddk).
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

/// `GetThreadContext` wants a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// The ids of this process's threads but the caller's.
pub(crate) fn other_threads() -> Vec<u32> {
    // SAFETY: plain queries and a snapshot of this process's threads.
    let (me, process, snapshot) = unsafe {
        (
            GetCurrentThreadId(),
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return Vec::new();
    }
    let mut ids = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    ids
}

/// Prints every other thread's stack to stderr.
pub fn dump_stacks() {
    eprint!("{}", stacks_text("stacks"));
}

/// Every other thread's stack as text, the program's functions by name and
/// the others by `module+rva` of their start with the offset. Each thread is
/// suspended only while its context is read and unwound into a buffer
/// allocated beforehand (it may hold the heap lock); the text is built after
/// it runs again. The walk is strict: see [`unwind_into`].
fn stacks_text(reason: &str) -> String {
    use std::fmt::Write as _;
    let symbols = Symbols::global();
    let ids = other_threads();
    let mut text = String::new();
    let _ = writeln!(text, "Vexport: {reason}: stacks of {} threads", ids.len());
    for id in ids {
        // SAFETY: opens a thread of our own process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        if thread.is_null() {
            continue;
        }
        let (frames, (priority, base, affinity), suspended) = frames_of_strict(thread);
        let _ = writeln!(
            text,
            "  thread {id} \"{}\" start {} priority {priority} (base {base}) affinity {affinity:#x} (suspended {suspended} us)",
            name_of(thread),
            symbols.describe(start_of(thread) as u64, false)
        );
        for (i, pc) in frames.into_iter().enumerate() {
            let _ = writeln!(text, "    #{i:<2} {}", symbols.describe(pc, i > 0));
        }
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
    }
    text
}

/// The folder the hang dumps go to: `%LOCALAPPDATA%\Vexport\logs`, where the
/// launcher's logs are.
fn logs_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("Vexport").join("logs");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// `hang-<yyyyMMdd-HHmmss>-<pid>-<n>` in the logs folder, a new one at each call.
fn hang_stem() -> Option<PathBuf> {
    static COUNT: AtomicU32 = AtomicU32::new(0);
    // SAFETY: a zeroed SYSTEMTIME is valid; the call writes it.
    let mut now: SYSTEMTIME = unsafe { std::mem::zeroed() };
    // SAFETY: writes `now`.
    unsafe { GetLocalTime(&mut now) };
    let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    // SAFETY: a plain query.
    let pid = unsafe { GetCurrentProcessId() };
    Some(logs_dir()?.join(format!(
        "hang-{:04}{:02}{:02}-{:02}{:02}{:02}-{pid}-{n}",
        now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond
    )))
}

/// Keeps the newest `keep` of the `hang-*<extension>` files in `dir`: the
/// names begin with the time, so the order of the names is the order of the
/// dumps.
fn prune(dir: &Path, extension: &str, keep: usize) {
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<PathBuf> = read
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            name.starts_with("hang-") && name.ends_with(extension)
        })
        .collect();
    files.sort();
    let old = files.len().saturating_sub(keep);
    for file in &files[..old] {
        let _ = std::fs::remove_file(file);
    }
}

/// Writes every other thread's stack, symbolized, to a new `hang-*.txt` in
/// `%LOCALAPPDATA%\Vexport\logs`, then prints a line saying where and the same
/// text to stderr. The file comes first and is written straight to its handle
/// and synced, so a stderr lock held by a stuck thread cannot keep it from
/// being written. The newest 20 are kept.
pub fn dump_stacks_to_file(reason: &str) -> Option<PathBuf> {
    let text = stacks_text(reason);
    let path = hang_stem().map(|s| s.with_extension("txt"));
    let written = path.as_ref().filter(|path| {
        let Ok(mut file) = std::fs::File::create(path) else {
            return false;
        };
        file.write_all(text.as_bytes()).is_ok() && file.sync_all().is_ok()
    });
    if let Some(path) = written {
        if let Some(dir) = path.parent() {
            prune(dir, ".txt", 20);
        }
        eprintln!("Vexport: {reason}: the stacks are in {}", path.display());
    }
    eprint!("{text}");
    written.cloned()
}

/// Writes a minidump (`MiniDumpNormal | MiniDumpWithThreadInfo |
/// MiniDumpWithUnloadedModules`) of the process beside the text dump
/// `text`, with the same name and the extension `.dmp`, on a thread of its own
/// so one that hangs does not stop the next text dump. `VEXPORT_HANG_DUMP=0`
/// turns it off. The newest 3 are kept.
pub fn write_minidump_beside(text: &Path) {
    if std::env::var("VEXPORT_HANG_DUMP").is_ok_and(|v| v.trim() == "0") {
        return;
    }
    let path = text.with_extension("dmp");
    let _ = std::thread::Builder::new().name("hang-minidump".into()).spawn(move || {
        if write_minidump(&path) {
            eprintln!("Vexport: the minidump is in {}", path.display());
            if let Some(dir) = path.parent() {
                prune(dir, ".dmp", 3);
            }
        }
    });
}

fn write_minidump(path: &Path) -> bool {
    type Write = unsafe extern "system" fn(HANDLE, u32, HANDLE, u32, *const c_void, *const c_void, *const c_void) -> i32;
    // SAFETY: the system's own library and function, by name and signature.
    let write: Write = unsafe {
        let module = LoadLibraryExA(c"dbghelp.dll".as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
        let Some(f) = (!module.is_null()).then(|| GetProcAddress(module, c"MiniDumpWriteDump".as_ptr().cast())).flatten()
        else {
            return false;
        };
        std::mem::transmute(f)
    };
    let Ok(file) = std::fs::File::create(path) else {
        return false;
    };
    // SAFETY: our own process and an open file; no exception, user streams or callback.
    let ok = unsafe {
        write(
            GetCurrentProcess(),
            GetCurrentProcessId(),
            file.as_raw_handle(),
            0x0 | 0x1000 | 0x20,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        )
    } != 0;
    ok && file.sync_all().is_ok()
}

/// The thread's frames and its current and base scheduling priority (0-31).
/// The walk is not strict: see [`unwind_into`].
#[cfg(test)]
pub(crate) fn frames_of(thread: HANDLE) -> (Vec<u64>, (i32, i32, usize)) {
    let (frames, info, _) = sample(thread, false);
    (frames, info)
}

/// [`frames_of`] for a thread that was running (the profiler, the hang dumps):
/// the walk stops at a frame with no unwind data. The third value is how long
/// the thread stayed suspended, in microseconds.
pub(crate) fn frames_of_strict(thread: HANDLE) -> (Vec<u64>, (i32, i32, usize), u64) {
    sample(thread, true)
}

fn sample(thread: HANDLE, strict: bool) -> (Vec<u64>, (i32, i32, usize), u64) {
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    let mut info: BasicInfo = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // Suspended first: a running thread may exit and free its TEB between
    // the query and the read below.
    // SAFETY: a thread of this process that is not this one.
    if unsafe { SuspendThread(thread) } == u32::MAX {
        return (frames, (0, 0, 0), 0);
    }
    let suspended = std::time::Instant::now();
    // SAFETY: writes `info`, whose layout and size are the system's.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || info.teb.is_null() {
        // SAFETY: suspended above.
        unsafe { ResumeThread(thread) };
        return (frames, (0, 0, 0), suspended.elapsed().as_micros() as u64);
    }
    // SAFETY: the TEB of a suspended thread of this process: its NT_TIB
    // holds the stack base at +8 and the stack limit at +0x10.
    let (high, low) = unsafe { (info.teb.add(1).read(), info.teb.add(2).read()) };
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    // SAFETY: reads and resumes the thread suspended above; nothing until
    // the resume allocates or takes a lock the thread could hold besides
    // the unwinder's own.
    unsafe {
        if GetThreadContext(thread, &mut context.0) != 0 {
            unwind_into(context.0, low, high, &mut frames, strict);
        }
        ResumeThread(thread);
    }
    let micros = suspended.elapsed().as_micros() as u64;
    (frames, (info.priority, info.base_priority, info.affinity), micros)
}

pub(crate) fn start_of(thread: HANDLE) -> usize {
    let mut start = 0usize;
    // SAFETY: writes one pointer-sized start address.
    unsafe {
        NtQueryInformationThread(
            thread,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    start
}

pub(crate) fn name_of(thread: HANDLE) -> String {
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(thread, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast::<c_void>());
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_threads_stack_unwinds_to_its_start() {
        let (tx, rx) = std::sync::mpsc::channel();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let parked = std::thread::spawn(move || {
            // SAFETY: plain query.
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            stop_rx.recv().ok();
        });
        let id = rx.recv().unwrap();
        // SAFETY: a thread of this process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        assert!(!thread.is_null());
        let (frames, _) = frames_of(thread);
        // Waiting in the kernel, several frames down from the thread start.
        assert!(frames.len() >= 3, "{frames:?}");
        assert!(start_of(thread) != 0);
        // SAFETY: opened above.
        unsafe { CloseHandle(thread) };
        dump_stacks();
        stop_tx.send(()).unwrap();
        parked.join().unwrap();
    }

    /// A strict walk of a thread that spins returns real frames: at least two,
    /// none of them zero, and the suspension is timed.
    #[test]
    fn a_strict_walk_of_a_running_thread_has_frames() {
        let (tx, rx) = std::sync::mpsc::channel();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        let spinner = std::thread::spawn(move || {
            // SAFETY: plain query.
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            while !flag.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            }
        });
        let id = rx.recv().unwrap();
        // SAFETY: a thread of this process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        assert!(!thread.is_null());
        let (frames, _, micros) = frames_of_strict(thread);
        assert!(frames.len() >= 2, "{frames:?}");
        assert!(frames.iter().all(|&f| f != 0), "{frames:?}");
        assert!(micros < 5_000_000);
        // SAFETY: opened above.
        unsafe { CloseHandle(thread) };
        stop.store(true, Ordering::Relaxed);
        spinner.join().unwrap();
    }

    /// Times no `Duration` holds are left out instead of panicking the dump
    /// thread (`from_secs_f64` panicked on `inf`); the rest come in order.
    #[test]
    fn schedules_skip_times_out_of_range() {
        let secs = |list| {
            schedule(list)
                .iter()
                .map(|d| d.as_secs_f64())
                .collect::<Vec<_>>()
        };
        assert_eq!(secs("30, 5,x,-2,inf,NaN,1e20"), [0.0, 5.0, 30.0]);
        assert!(schedule("").is_empty());
    }
}
