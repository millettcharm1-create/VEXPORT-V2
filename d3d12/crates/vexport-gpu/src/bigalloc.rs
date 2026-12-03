//! Who made the process's big private allocations (diagnostics builds; `VEXPORT_BIG_ALLOC_TRACE`).
//!
//! Why: in session play-1202-175944 (32 GB PC, ~29 GB private, the PC's memory used up) the memory map found nine
//! private allocations of exactly 1024 MB at host addresses and 63 of 8 MB that nothing the runtime counts
//! explains. Their sizes do not say whose they are; the caller at the moment they are made does.
//!
//! How: every private allocation of the process goes through one of two system calls in `ntdll.dll`,
//! `NtAllocateVirtualMemory` (`VirtualAlloc`, `VirtualAllocEx`, the heaps' big blocks) and
//! `NtAllocateVirtualMemoryEx` (`VirtualAlloc2`), whoever calls them: the driver, the graphics runtime, the
//! C runtime, our own code. [`install`] puts a jump into each one's stub that comes here, and [`traced`] keeps,
//! for each allocation of at least the threshold (64 MB by default) made in this process, its address and size,
//! a dozen return addresses of the stack that asked for it and the name of the thread. Nothing in that path
//! allocates or takes a lock: a fixed table of atomics, `RtlCaptureStackBackTrace` and a query of the thread's
//! name into a buffer on the stack. Return addresses are turned into `module+offset` only when the memory map
//! asks ([`owners`]), long after.
//!
//! The patch, made once at the start of `main` (diagnostics builds only): a system-call stub of x64 Windows 10
//! and 11 starts `mov r10, rcx` (3 bytes), `mov eax, <number>` (5 bytes). The second instruction is replaced by
//! a 5-byte `jmp` to a relay page within 2 GB of `ntdll.dll`, in one aligned 8-byte store, so a thread running
//! the stub at any moment sees either the whole old instruction or the whole new one. The relay jumps to the
//! hook, and the original is reached through a trampoline there (`mov r10, rcx; mov eax, <number>; jmp` back
//! to the stub's `syscall`): the system call is still made from `ntdll.dll`. A stub whose bytes are not the
//! expected ones (another tool hooked it first, a Windows build that differs) is left alone and the trace says
//! so; nothing is ever undone (the hook lives as long as the process).

// Under `cargo test` without `diagnostics` the parts the memory map uses are compiled for their tests only.
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::collections::HashMap;

/// The smallest allocation traced by default: 64 MB.
pub(crate) const DEFAULT_MIN_MB: usize = 64;

/// The threshold in bytes `VEXPORT_BIG_ALLOC_TRACE` asks for: `None` when off (`0`); unset or anything not a
/// number of at least 1 MB: [`DEFAULT_MIN_MB`]; a number `n` (`8`, `64`): allocations of `n` MB and more.
pub(crate) fn threshold_from(value: Option<&str>) -> Option<usize> {
    match value.map(str::trim) {
        Some("0") => None,
        Some(v) => Some(
            v.parse::<usize>()
                .ok()
                .filter(|&n| n >= 1)
                .unwrap_or(DEFAULT_MIN_MB)
                << 20,
        ),
        None => Some(DEFAULT_MIN_MB << 20),
    }
}

/// Modules whose frames are the way to the system call, not who asked for the memory.
const SYSTEM: [&str; 9] = [
    "ntdll.dll",
    "kernelbase.dll",
    "kernel32.dll",
    "ucrtbase.dll",
    "ucrtbased.dll",
    "msvcrt.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "vcruntime140d.dll",
];

/// The owner of an allocation from its frames (module name, offset in it; nearest first): the first frame
/// outside the system's allocation path, as `module+0xoffset`, and the next module other than that one below it
/// on the stack (who called the owner), if any. `None` when every frame is the system's (or there are none).
pub(crate) fn pick_owner(frames: &[(String, usize)]) -> Option<(String, Option<String>)> {
    let system = |m: &str| SYSTEM.iter().any(|s| s.eq_ignore_ascii_case(m));
    let at = frames.iter().position(|(m, _)| !system(m))?;
    let (module, offset) = &frames[at];
    let from = frames[at + 1..]
        .iter()
        .map(|(m, _)| m)
        .find(|m| !m.eq_ignore_ascii_case(module) && !system(m))
        .cloned();
    Some((format!("{module}+{offset:#x}"), from))
}

/// Who made one allocation: where (`module+0xoffset`), who called that module, and on which thread.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Owner {
    pub(crate) site: String,
    pub(crate) from: Option<String>,
    pub(crate) thread: String,
}

/// The big allocations of the map (whole size, committed bytes, owner if traced) grouped by size and owner,
/// largest committed first: `"9 of 1024.00 MB, 6912 MB committed: nvwgf2umx.dll+0x5a1c20 from d3d12core.dll on
/// thread vexport-pipeline-3"`. Threads of one group are named up to three, then counted.
pub(crate) fn group_owners(allocations: &[(usize, u64, Option<Owner>)]) -> Vec<String> {
    type Key = (usize, Option<(String, Option<String>)>);
    let mut groups: HashMap<Key, (u64, u64, Vec<String>)> = HashMap::new();
    for (size, committed, owner) in allocations {
        let key = (
            *size,
            owner.as_ref().map(|o| (o.site.clone(), o.from.clone())),
        );
        let g = groups.entry(key).or_default();
        g.0 += 1;
        g.1 += committed;
        if let Some(o) = owner
            && !g.2.contains(&o.thread)
        {
            g.2.push(o.thread.clone());
        }
    }
    let mut groups: Vec<(Key, (u64, u64, Vec<String>))> = groups.into_iter().collect();
    // Largest committed first; ties by size, then by owner, so the line reads the same run to run.
    groups.sort_by(|a, b| {
        b.1.1
            .cmp(&a.1.1)
            .then(b.0.0.cmp(&a.0.0))
            .then(a.0.1.cmp(&b.0.1))
    });
    groups
        .into_iter()
        .map(|((size, owner), (n, committed, mut threads))| {
            let head = format!(
                "{n} of {:.2} MB, {} MB committed",
                size as f64 / (1 << 20) as f64,
                committed >> 20
            );
            match owner {
                None => format!("{head}: owner not traced"),
                Some((site, from)) => {
                    threads.sort();
                    let from = from.map(|f| format!(" from {f}")).unwrap_or_default();
                    let more = threads.len().saturating_sub(3);
                    threads.truncate(3);
                    let threads = match (threads.len(), more) {
                        (1, _) => format!("thread {}", threads[0]),
                        (_, 0) => format!("threads {}", threads.join(", ")),
                        _ => format!("threads {} and {more} more", threads.join(", ")),
                    };
                    format!("{head}: {site}{from} on {threads}")
                }
            }
        })
        .collect()
}

#[cfg(windows)]
pub(crate) use hook::{install, owners, threshold, traced};

#[cfg(windows)]
mod hook {
    use super::Owner;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicUsize};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        FlushInstructionCache, RtlCaptureStackBackTrace,
    };
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW, GetModuleHandleW, GetProcAddress,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, GetProcessId,
    };

    const FRAMES: usize = 12;
    const NAME: usize = 32;
    const SLOTS: usize = 1024;

    /// One traced allocation. `ready` is 0 while it is written, 1 once it can be read.
    struct Slot {
        base: AtomicUsize,
        size: AtomicUsize,
        ready: AtomicU32,
        tid: AtomicU32,
        frames: [AtomicUsize; FRAMES],
        name: [AtomicU16; NAME],
    }

    static TABLE: [Slot; SLOTS] = [const {
        Slot {
            base: AtomicUsize::new(0),
            size: AtomicUsize::new(0),
            ready: AtomicU32::new(0),
            tid: AtomicU32::new(0),
            frames: [const { AtomicUsize::new(0) }; FRAMES],
            name: [const { AtomicU16::new(0) }; NAME],
        }
    }; SLOTS];
    /// Where the next allocation goes once the table is full (the oldest are written over).
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    /// Allocations traced since the start.
    static TRACED: AtomicU64 = AtomicU64::new(0);
    /// The threshold in bytes (0: not installed).
    static MIN: AtomicUsize = AtomicUsize::new(0);
    /// The originals, through their trampolines.
    static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
    static ORIGINAL_EX: AtomicUsize = AtomicUsize::new(0);
    /// `NtQueryInformationThread`, for the thread's name.
    static QUERY_THREAD: AtomicUsize = AtomicUsize::new(0);

    type Nt =
        unsafe extern "system" fn(isize, *mut *mut c_void, usize, *mut usize, u32, u32) -> i32;
    type NtEx = unsafe extern "system" fn(
        isize,
        *mut *mut c_void,
        *mut usize,
        u32,
        u32,
        *mut c_void,
        u32,
    ) -> i32;
    type QueryThread = unsafe extern "system" fn(isize, i32, *mut c_void, u32, *mut u32) -> i32;
    /// `ThreadNameInformation` of `NtQueryInformationThread` (what `GetThreadDescription` reads).
    const THREAD_NAME_INFORMATION: i32 = 38;

    /// How many allocations were traced, and the threshold (0 when the trace is not installed).
    pub(crate) fn traced() -> (u64, usize) {
        (TRACED.load(Relaxed), MIN.load(Relaxed))
    }

    /// The threshold in bytes the trace was installed with, if it was.
    pub(crate) fn threshold() -> Option<usize> {
        Some(MIN.load(Relaxed)).filter(|&m| m != 0)
    }

    /// Notes an allocation of `size` bytes at `base` made by the current thread. A call that made no new
    /// allocation (`fresh` false: a commit into a reservation, a reset) is noted only if nothing is noted for
    /// that address yet, so the owner stays whoever reserved it.
    #[inline(never)]
    fn record(base: usize, size: usize, fresh: bool) {
        if !fresh && TABLE.iter().any(|s| s.base.load(Relaxed) == base) {
            return;
        }
        // Frames first, from here: frame 0 is in this function, 1 in `after`, 2 in the hook, 3 on in the caller of
        // the system call. None of the three calls is in tail position and neither callee is inlined, so the
        // frames are there (the test checks that the first one kept is in the system's DLLs).
        let mut frames = [std::ptr::null_mut::<c_void>(); FRAMES];
        // SAFETY: a buffer of `FRAMES` pointers.
        let n = unsafe {
            RtlCaptureStackBackTrace(3, FRAMES as u32, frames.as_mut_ptr(), std::ptr::null_mut())
        };
        let mut name = [0u16; NAME];
        let query = QUERY_THREAD.load(Relaxed);
        if query != 0 {
            // A UNICODE_STRING (16 bytes) and the name after it.
            let mut buf = [0u64; 64];
            let mut len = 0u32;
            // SAFETY: `NtQueryInformationThread` of this process's ntdll; the pseudo handle of this thread and a
            // buffer of the size given. It neither allocates nor takes a lock of ours.
            let status = unsafe {
                std::mem::transmute::<usize, QueryThread>(query)(
                    -2,
                    THREAD_NAME_INFORMATION,
                    buf.as_mut_ptr().cast(),
                    size_of_val(&buf) as u32,
                    &mut len,
                )
            };
            if status >= 0 {
                let chars = (buf[0] & 0xffff) as usize / 2;
                let text = buf[1] as *const u16;
                let inside = text as usize >= buf.as_ptr() as usize
                    && text as usize + chars * 2 <= buf.as_ptr() as usize + size_of_val(&buf);
                if !text.is_null() && inside {
                    for (i, c) in name.iter_mut().enumerate().take(chars.min(NAME)) {
                        // SAFETY: inside `buf`, checked above.
                        *c = unsafe { *text.add(i) };
                    }
                }
            }
        }
        // The slot: one with this address already (made again after being let go), an empty one, or the oldest.
        let slot = TABLE
            .iter()
            .find(|s| s.base.load(Relaxed) == base)
            .or_else(|| {
                TABLE
                    .iter()
                    .find(|s| s.base.compare_exchange(0, base, Relaxed, Relaxed).is_ok())
            })
            .unwrap_or_else(|| {
                let s = &TABLE[NEXT.fetch_add(1, Relaxed) % SLOTS];
                s.base.store(base, Relaxed);
                s
            });
        slot.ready.store(0, Relaxed);
        slot.size.store(size, Relaxed);
        // SAFETY: plain thread id query.
        slot.tid.store(unsafe { GetCurrentThreadId() }, Relaxed);
        for (i, f) in slot.frames.iter().enumerate() {
            f.store(
                if i < n as usize {
                    frames[i] as usize
                } else {
                    0
                },
                Relaxed,
            );
        }
        for (c, &v) in slot.name.iter().zip(&name) {
            c.store(v, Relaxed);
        }
        slot.ready.store(1, Release);
    }

    /// Whether `process` is this process (the pseudo handle, or a real handle to it).
    fn this_process(process: isize) -> bool {
        // SAFETY: plain queries; a handle that is not a process's gives 0.
        process == -1 || unsafe { GetProcessId(process as _) == GetCurrentProcessId() }
    }

    #[inline(never)]
    fn after(status: i32, process: isize, base: *mut *mut c_void, size: *mut usize, fresh: bool) {
        let min = MIN.load(Relaxed);
        if status < 0 || base.is_null() || size.is_null() || min == 0 {
            return;
        }
        // SAFETY: the system call filled both in and returned success; the caller's pointers.
        let (at, bytes) = unsafe { (*base as usize, *size) };
        if bytes >= min && this_process(process) {
            record(at, bytes, fresh);
            // After `record`, so that its call is not a tail call (its frames count on it).
            TRACED.fetch_add(1, Relaxed);
        }
    }

    /// Whether a call makes a new allocation: it reserves, or it commits with no address given (which reserves
    /// too).
    fn fresh(base: *mut *mut c_void, kind: u32) -> bool {
        // SAFETY: the caller's in-out pointer, read before the call as the system call reads it.
        kind & MEM_RESERVE != 0 || base.is_null() || unsafe { (*base).is_null() }
    }

    unsafe extern "system" fn hooked(
        process: isize,
        base: *mut *mut c_void,
        zero_bits: usize,
        size: *mut usize,
        kind: u32,
        protect: u32,
    ) -> i32 {
        // SAFETY: the trampoline of the original, installed before this could be reached.
        let original = unsafe { std::mem::transmute::<usize, Nt>(ORIGINAL.load(Relaxed)) };
        let fresh = fresh(base, kind);
        // SAFETY: the caller's arguments, passed on unchanged.
        let status = unsafe { original(process, base, zero_bits, size, kind, protect) };
        after(status, process, base, size, fresh);
        status
    }

    unsafe extern "system" fn hooked_ex(
        process: isize,
        base: *mut *mut c_void,
        size: *mut usize,
        kind: u32,
        protect: u32,
        parameters: *mut c_void,
        count: u32,
    ) -> i32 {
        // SAFETY: as in `hooked`.
        let original = unsafe { std::mem::transmute::<usize, NtEx>(ORIGINAL_EX.load(Relaxed)) };
        let fresh = fresh(base, kind);
        // SAFETY: the caller's arguments, passed on unchanged.
        let status = unsafe { original(process, base, size, kind, protect, parameters, count) };
        after(status, process, base, size, fresh);
        status
    }

    /// The bytes of an x64 system-call stub after `mov r10, rcx; mov eax, <number>`.
    const STUB_TAIL: [u8; 16] = [
        0xF6, 0x04, 0x25, 0x08, 0x03, 0xFE, 0x7F, 0x01, // test byte ptr [7FFE0308h], 1
        0x75, 0x03, // jne +3
        0x0F, 0x05, // syscall
        0xC3, // ret
        0xCD, 0x2E, // int 2Eh
        0xC3, // ret
    ];

    /// The system-call number of the stub at `stub` if its bytes are the expected ones.
    ///
    /// # Safety
    /// `stub` is the address of an export of the loaded `ntdll.dll`.
    unsafe fn stub_number(stub: usize) -> Option<u32> {
        // SAFETY: an export of ntdll's code, readable for at least 24 bytes (each stub is 32).
        let bytes = unsafe { std::slice::from_raw_parts(stub as *const u8, 24) };
        (stub.is_multiple_of(8) && bytes[..4] == [0x4C, 0x8B, 0xD1, 0xB8] && bytes[8..] == STUB_TAIL)
            .then(|| u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]))
    }

    /// A page for the relays within 2 GB below or above `near`, readable and writable for now.
    fn page_near(near: usize) -> Option<usize> {
        const GRAIN: usize = 64 << 10;
        const REACH: usize = 0x7000_0000;
        let mut at = (near.saturating_sub(REACH) + GRAIN - 1) & !(GRAIN - 1);
        let end = near + REACH;
        while at < end {
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
                break;
            }
            let region = m.BaseAddress as usize;
            if m.State == MEM_FREE && m.RegionSize >= GRAIN {
                let start = (region + GRAIN - 1) & !(GRAIN - 1);
                if start + GRAIN <= region + m.RegionSize && start + GRAIN <= end {
                    // SAFETY: asks for a free place; the system says no if it was taken meanwhile.
                    let got = unsafe {
                        VirtualAlloc(
                            start as *const _,
                            0x1000,
                            MEM_RESERVE | MEM_COMMIT,
                            PAGE_READWRITE,
                        )
                    };
                    if !got.is_null() {
                        return Some(got as usize);
                    }
                }
            }
            at = region + m.RegionSize.max(GRAIN);
        }
        None
    }

    fn rel32(from_end: usize, to: usize) -> Option<[u8; 4]> {
        let d = to as i64 - from_end as i64;
        i32::try_from(d).ok().map(i32::to_le_bytes)
    }

    /// Writes at `relay` (64 bytes) the relay to `to` (+0) and the trampoline back into the stub at `stub`
    /// (+32). `false` when a jump would not reach.
    ///
    /// # Safety
    /// `relay` is 64 writable bytes of a page of ours.
    unsafe fn write_relay(stub: usize, number: u32, relay: usize, to: usize) -> bool {
        // Relay at +0: jmp [rip+0]; dq to.
        let mut code = vec![0xFF, 0x25, 0, 0, 0, 0];
        code.extend_from_slice(&(to as u64).to_le_bytes());
        code.resize(32, 0xCC);
        // Trampoline at +32: mov r10, rcx; mov eax, number; jmp stub+8 (the stub's test and syscall).
        code.extend_from_slice(&[0x4C, 0x8B, 0xD1, 0xB8]);
        code.extend_from_slice(&number.to_le_bytes());
        code.push(0xE9);
        let Some(back) = rel32(relay + 32 + 13, stub + 8) else {
            return false;
        };
        code.extend_from_slice(&back);
        code.resize(64, 0xCC);
        // SAFETY: the relay's 64 bytes are ours (the caller's contract).
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), relay as *mut u8, code.len()) };
        true
    }

    /// Points the stub at `stub` at its relay: its first 8 bytes become `mov r10, rcx; jmp relay`.
    ///
    /// # Safety
    /// `stub` passed [`stub_number`]; the relay at `relay` is written and executable.
    unsafe fn patch_stub(stub: usize, relay: usize) -> bool {
        let mut new = [0x4C, 0x8B, 0xD1, 0xE9, 0, 0, 0, 0];
        let Some(jump) = rel32(stub + 8, relay) else {
            return false;
        };
        new[4..].copy_from_slice(&jump);
        let mut old = 0;
        // SAFETY: the stub's 8 bytes, made writable for one aligned store and given back their protection.
        unsafe {
            if VirtualProtect(stub as _, 8, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return false;
            }
            // One aligned 8-byte store: a thread in the stub sees all old or all new bytes.
            AtomicU64::from_ptr(stub as *mut u64).store(u64::from_le_bytes(new), Release);
            VirtualProtect(stub as _, 8, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), stub as _, 8);
        }
        true
    }

    /// Installs the trace of allocations of `min` bytes and more (once; later calls do nothing). Returns
    /// whether it is on.
    pub(crate) fn install(min: usize) -> bool {
        static DONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *DONE.get_or_init(|| {
            // SAFETY: plain module and export lookups of the loaded ntdll.
            let (ntdll, nt, nt_ex, query) = unsafe {
                let ntdll = GetModuleHandleW(windows_sys::core::w!("ntdll.dll"));
                if ntdll.is_null() {
                    return false;
                }
                (
                    ntdll,
                    GetProcAddress(ntdll, c"NtAllocateVirtualMemory".as_ptr().cast()).map_or(0, |f| f as usize),
                    GetProcAddress(ntdll, c"NtAllocateVirtualMemoryEx".as_ptr().cast()).map_or(0, |f| f as usize),
                    GetProcAddress(ntdll, c"NtQueryInformationThread".as_ptr().cast()).map_or(0, |f| f as usize),
                )
            };
            // SAFETY: exports of the loaded ntdll (or 0, not read).
            let numbers = [nt, nt_ex].map(|f| if f == 0 { None } else { unsafe { stub_number(f) } });
            let (Some(number), Some(number_ex)) = (numbers[0], numbers[1]) else {
                tracing::warn!(
                    "big allocation trace: not installed, ntdll's allocation stubs are not the expected bytes \
                     (another tool may have hooked them)"
                );
                return false;
            };
            let Some(relay) = page_near(ntdll as usize) else {
                tracing::warn!("big allocation trace: not installed, no free page within 2 GB of ntdll");
                return false;
            };
            QUERY_THREAD.store(query, Relaxed);
            MIN.store(min, Relaxed);
            // The trampolines are known before the stubs point at the hooks (`hook_stub` writes the relay first).
            ORIGINAL.store(relay + 32, Relaxed);
            ORIGINAL_EX.store(relay + 64 + 32, Relaxed);
            // SAFETY: both stubs checked above; the relay page is ours, 4 KiB, within 2 GB of ntdll; the
            // trampolines' addresses are stored before the jumps to the hooks are written.
            let ok = unsafe {
                // Both relays while the page is writable, then the page executable, then the stubs.
                let written = write_relay(nt, number, relay, hooked as *const () as usize)
                    && write_relay(nt_ex, number_ex, relay + 64, hooked_ex as *const () as usize);
                let mut old = 0;
                written
                    && VirtualProtect(relay as _, 0x1000, PAGE_EXECUTE_READ, &mut old) != 0
                    && patch_stub(nt, relay)
                    && patch_stub(nt_ex, relay + 64)
            };
            if ok {
                tracing::info!(
                    "big allocation trace: on for private allocations of {} MB and more (VEXPORT_BIG_ALLOC_TRACE)",
                    min >> 20
                );
            } else {
                MIN.store(0, Relaxed);
                tracing::warn!("big allocation trace: not installed, the stubs could not be patched");
            }
            ok
        })
    }

    /// One traced allocation: its address, size, frames, thread id and name.
    struct Traced {
        base: usize,
        size: usize,
        frames: Vec<usize>,
        tid: u32,
        name: String,
    }

    fn snapshot() -> Vec<Traced> {
        TABLE
            .iter()
            .filter(|s| s.base.load(Relaxed) != 0 && s.ready.load(Acquire) == 1)
            .map(|s| {
                let name: Vec<u16> = s
                    .name
                    .iter()
                    .map(|c| c.load(Relaxed))
                    .take_while(|&c| c != 0)
                    .collect();
                Traced {
                    base: s.base.load(Relaxed),
                    size: s.size.load(Relaxed),
                    frames: s
                        .frames
                        .iter()
                        .map(|f| f.load(Relaxed))
                        .take_while(|&f| f != 0)
                        .collect(),
                    tid: s.tid.load(Relaxed),
                    name: String::from_utf16_lossy(&name),
                }
            })
            .collect()
    }

    /// The module holding `at` (lower-case file name) and the offset in it, or `?` and the address.
    fn module_of(at: usize, names: &mut HashMap<usize, String>) -> (String, usize) {
        let mut module = std::ptr::null_mut();
        // SAFETY: looks the address up without taking a reference on the module.
        let found = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                at as *const u16,
                &mut module,
            )
        } != 0;
        if !found || module.is_null() {
            return ("?".into(), at);
        }
        let base = module as usize;
        let name = names.entry(base).or_insert_with(|| {
            let mut buf = [0u16; 520];
            // SAFETY: a buffer of that many characters.
            let n =
                unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
            let path = String::from_utf16_lossy(&buf[..n.min(buf.len())]);
            path.rsplit(['\\', '/'])
                .next()
                .unwrap_or("?")
                .to_ascii_lowercase()
        });
        (name.clone(), at - base)
    }

    /// The owners of the traced allocations alive at the allocations asked for (base, whole size), by base.
    /// Those not traced are left out, and so is a record of an allocation let go since whose place another,
    /// smaller one took (a record larger than the allocation now there; the trace does not see releases).
    pub(crate) fn owners(allocations: &[(usize, usize)]) -> HashMap<usize, Owner> {
        let mut names = HashMap::new();
        let wanted: HashMap<usize, usize> = allocations.iter().copied().collect();
        snapshot()
            .into_iter()
            .filter(|t| wanted.get(&t.base).is_some_and(|&whole| t.size <= whole))
            .map(|t| {
                // A return address points after its call: one byte back is inside the calling instruction.
                let frames: Vec<(String, usize)> = t
                    .frames
                    .iter()
                    .map(|&f| module_of(f.saturating_sub(1), &mut names))
                    .collect();
                let (site, from) =
                    super::pick_owner(&frames).unwrap_or_else(|| ("system".into(), None));
                let thread = if t.name.is_empty() {
                    format!("{} (unnamed)", t.tid)
                } else {
                    t.name
                };
                (t.base, Owner { site, from, thread })
            })
            .collect()
    }

    #[cfg(test)]
    mod tests {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};

        /// A 96 MB `VirtualAlloc` made after the trace is installed is traced with its thread's name and an
        /// owner in this test's own executable.
        #[test]
        fn a_big_allocation_is_traced_with_its_owner() {
            if !super::install(64 << 20) {
                eprintln!("SKIP: the trace could not be installed on this Windows");
                return;
            }
            let worker = std::thread::Builder::new()
                .name("big-alloc-test".into())
                .spawn(|| {
                    // SAFETY: a fresh reservation, let go below.
                    let at = unsafe {
                        super::VirtualAlloc(
                            std::ptr::null(),
                            96 << 20,
                            super::MEM_RESERVE,
                            super::PAGE_READWRITE,
                        )
                    };
                    assert!(!at.is_null());
                    at as usize
                });
            let at = worker.unwrap().join().unwrap();
            let owners = super::owners(&[(at, 96 << 20)]);
            // SAFETY: the reservation made above.
            unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
            let owner = owners.get(&at).expect("traced");
            // The frames kept start at the caller of the system call (kernelbase's VirtualAlloc), not in the hook.
            let first = super::snapshot()
                .into_iter()
                .find(|t| t.base == at)
                .expect("traced")
                .frames[0];
            let (module, _) = super::module_of(first - 1, &mut Default::default());
            assert!(
                module == "kernelbase.dll" || module == "ntdll.dll",
                "first frame in {module}"
            );
            assert_eq!(owner.thread, "big-alloc-test");
            assert!(owner.site.contains(".exe+0x"), "{owner:?}");
            assert!(super::traced().0 >= 1);
            // A small one is not traced.
            // SAFETY: as above.
            let small = unsafe {
                super::VirtualAlloc(
                    std::ptr::null(),
                    1 << 20,
                    super::MEM_RESERVE,
                    super::PAGE_READWRITE,
                )
            } as usize;
            assert!(super::owners(&[(small, 1 << 20)]).is_empty());
            // SAFETY: the reservation made just above.
            unsafe { VirtualFree(small as _, 0, MEM_RELEASE) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frames(list: &[(&str, usize)]) -> Vec<(String, usize)> {
        list.iter().map(|&(m, o)| (m.to_string(), o)).collect()
    }

    #[test]
    fn the_switch_gives_the_threshold() {
        assert_eq!(threshold_from(None), Some(64 << 20));
        assert_eq!(threshold_from(Some("0")), None);
        assert_eq!(threshold_from(Some("8")), Some(8 << 20));
        assert_eq!(threshold_from(Some(" 256 ")), Some(256 << 20));
        assert_eq!(threshold_from(Some("on")), Some(64 << 20));
    }

    #[test]
    fn the_owner_is_the_first_frame_outside_the_system() {
        let f = frames(&[
            ("ntdll.dll", 0x9d4c4),
            ("KERNELBASE.dll", 0x2a1b0),
            ("nvwgf2umx.dll", 0x5a1c20),
            ("nvwgf2umx.dll", 0x12340),
            ("d3d12core.dll", 0x4400),
            ("vexport.exe", 0x100),
        ]);
        assert_eq!(
            pick_owner(&f),
            Some((
                "nvwgf2umx.dll+0x5a1c20".into(),
                Some("d3d12core.dll".into())
            ))
        );
        assert_eq!(
            pick_owner(&frames(&[("ntdll.dll", 1), ("ucrtbase.dll", 2)])),
            None
        );
        assert_eq!(
            pick_owner(&frames(&[("vexport.exe", 0x10)])),
            Some(("vexport.exe+0x10".into(), None))
        );
        assert_eq!(pick_owner(&[]), None);
    }

    #[test]
    fn allocations_are_grouped_by_size_and_owner() {
        let gb = 1usize << 30;
        let nv = |t: &str| {
            Some(Owner {
                site: "nvwgf2umx.dll+0x5a1c20".into(),
                from: Some("d3d12core.dll".into()),
                thread: t.into(),
            })
        };
        let mut list = Vec::new();
        for i in 0..9 {
            list.push((
                gb,
                768u64 << 20,
                nv(if i < 7 {
                    "vexport-pipeline-3"
                } else {
                    "vexport-pipeline-1"
                }),
            ));
        }
        list.push((64 << 20, 64 << 20, None));
        list.push((64 << 20, 32 << 20, None));
        list.push((
            128 << 20,
            128 << 20,
            Some(Owner {
                site: "vexport.exe+0x1000".into(),
                from: None,
                thread: "main".into(),
            }),
        ));
        let lines = group_owners(&list);
        assert_eq!(
            lines,
            vec![
                "9 of 1024.00 MB, 6912 MB committed: nvwgf2umx.dll+0x5a1c20 from d3d12core.dll on threads \
                 vexport-pipeline-1, vexport-pipeline-3"
                    .to_string(),
                "1 of 128.00 MB, 128 MB committed: vexport.exe+0x1000 on thread main".to_string(),
                "2 of 64.00 MB, 96 MB committed: owner not traced".to_string(),
            ]
        );
    }

    #[test]
    fn many_threads_are_counted_after_three() {
        let list: Vec<_> = (0..5)
            .map(|i| {
                (
                    8usize << 20,
                    8u64 << 20,
                    Some(Owner {
                        site: "a.dll+0x1".into(),
                        from: None,
                        thread: format!("t{i}"),
                    }),
                )
            })
            .collect();
        assert_eq!(
            group_owners(&list),
            vec!["5 of 8.00 MB, 40 MB committed: a.dll+0x1 on threads t0, t1, t2 and 2 more"]
        );
    }
}
