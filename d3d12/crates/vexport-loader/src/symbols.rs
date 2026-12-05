//! Names for code addresses: a function's start from its unwind data, and
//! the name of one of vexport.exe's functions from its PDB (read through
//! `dbghelp`, loaded when first asked). The title's and the system's functions
//! are named `module+rva` of their start, as [`crate::crash::locate`] does.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleHandleExW,
    GetModuleHandleW, GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA,
};

use crate::crash::locate;

/// The start of the function that holds `addr` by its unwind data, or `addr`
/// itself where there is none (a thunk, generated code). `return_address`: the
/// address is a frame's return address, which can be one past the function's
/// last byte after a call that never returns, so the byte before is looked up.
/// Takes no lock of ours.
pub fn function_start(addr: u64, return_address: bool) -> u64 {
    let at = addr.wrapping_sub(u64::from(return_address));
    let mut image = 0;
    // SAFETY: looks up the function table entry covering `at`; the entry is
    // read at once, before anything can unload the image.
    let entry = unsafe { RtlLookupFunctionEntry(at, &mut image, null_mut()) };
    if entry.is_null() || image == 0 {
        return addr;
    }
    // SAFETY: a non-null entry belongs to `image`, and `BeginAddress` is an
    // offset into it.
    image + u64::from(unsafe { (*entry).BeginAddress })
}

/// Names of function starts. The PDB is read on the first name asked for.
pub struct Symbols {
    inner: Mutex<Inner>,
}

struct Inner {
    /// `None` until tried; `Some(None)` once it failed.
    dbghelp: Option<Option<Dbghelp>>,
    names: HashMap<u64, String>,
}

/// A process handle value that is not one: dbghelp keys its state by it, and
/// the timeline's report keeps the real process's.
const PROCESS: *mut c_void = 0x5658_5359 as *mut c_void;

type FromAddress = unsafe extern "system" fn(*mut c_void, u64, *mut u64, *mut u8) -> i32;

struct Dbghelp {
    from_address: FromAddress,
}

// SAFETY: a function pointer into the system's library, called under the lock.
unsafe impl Send for Dbghelp {}

impl Dbghelp {
    fn load() -> Option<Dbghelp> {
        type Options = unsafe extern "system" fn(u32) -> u32;
        type Initialize = unsafe extern "system" fn(*mut c_void, *const u16, i32) -> i32;
        type LoadModule =
            unsafe extern "system" fn(*mut c_void, *mut c_void, *const u16, *const u16, u64, u32, *mut c_void, u32) -> u64;
        // SAFETY: the system's own library and functions, by their names and
        // signatures.
        unsafe {
            let module = LoadLibraryExA(c"dbghelp.dll".as_ptr().cast(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if module.is_null() {
                return None;
            }
            let options: Options = std::mem::transmute(GetProcAddress(module, c"SymSetOptions".as_ptr().cast())?);
            let initialize: Initialize = std::mem::transmute(GetProcAddress(module, c"SymInitializeW".as_ptr().cast())?);
            let load_module: LoadModule = std::mem::transmute(GetProcAddress(module, c"SymLoadModuleExW".as_ptr().cast())?);
            let from_address: FromAddress = std::mem::transmute(GetProcAddress(module, c"SymFromAddr".as_ptr().cast())?);
            // Undecorated names and no dialogs. Not deferred: a deferred load
            // failed with error 126 here.
            options(0x2 | 0x200);
            let exe = std::env::current_exe().ok()?;
            let beside: Vec<u16> = wide(exe.parent()?.as_os_str());
            if initialize(PROCESS, beside.as_ptr(), 0) == 0 {
                return None;
            }
            let path = wide(exe.as_os_str());
            let base = GetModuleHandleW(std::ptr::null()) as u64;
            if load_module(PROCESS, null_mut(), path.as_ptr(), std::ptr::null(), base, 0, null_mut(), 0) == 0 {
                return None;
            }
            Some(Dbghelp { from_address })
        }
    }

    fn name(&self, address: u64) -> Option<String> {
        // `SYMBOL_INFO`: 88 bytes with the name's first character at 84.
        const NAME: usize = 84;
        const ROOM: usize = 1024;
        let mut info = [0u64; (NAME + ROOM) / 8 + 1];
        let at = info.as_mut_ptr().cast::<u8>();
        let mut off = 0u64;
        // SAFETY: a buffer of the structure's size and the name's, its size
        // fields set as asked.
        unsafe {
            at.cast::<u32>().write(88);
            at.add(80).cast::<u32>().write(ROOM as u32);
            if (self.from_address)(PROCESS, address, &mut off, at) == 0 || off != 0 {
                return None;
            }
            let name = std::ffi::CStr::from_ptr(at.add(NAME).cast());
            Some(strip_hash(&name.to_string_lossy()).to_string())
        }
    }
}

fn wide(text: &std::ffi::OsStr) -> Vec<u16> {
    std::os::windows::ffi::OsStrExt::encode_wide(text).chain([0]).collect()
}

/// `name` without the `::h<16 hex digits>` hash Rust ends its symbols with.
fn strip_hash(name: &str) -> &str {
    match name.rfind("::h") {
        Some(at) if name.len() - at == 19 && name[at + 3..].bytes().all(|b| b.is_ascii_hexdigit()) => &name[..at],
        _ => name,
    }
}

/// Whether `address` lies in the program's own image.
fn in_program(address: u64) -> bool {
    let mut module = null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    // SAFETY: a plain query.
    found != 0 && module == unsafe { GetModuleHandleW(std::ptr::null()) }
}

impl Symbols {
    pub fn new() -> Symbols {
        Symbols {
            inner: Mutex::new(Inner {
                dbghelp: None,
                names: HashMap::new(),
            }),
        }
    }

    /// The process's one.
    pub fn global() -> &'static Symbols {
        static GLOBAL: OnceLock<Symbols> = OnceLock::new();
        GLOBAL.get_or_init(Symbols::new)
    }

    /// The name of the function starting at `start`: from the PDB for the
    /// program's own, else `module+rva`.
    pub fn name(&self, start: u64) -> String {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(name) = inner.names.get(&start) {
            return name.clone();
        }
        let named = if in_program(start) {
            let dbghelp = inner.dbghelp.get_or_insert_with(Dbghelp::load);
            dbghelp.as_ref().and_then(|d| d.name(start))
        } else {
            None
        };
        let name = named.unwrap_or_else(|| locate(start as usize));
        inner.names.insert(start, name.clone());
        name
    }

    /// A frame as `name+0xoffset`, its function found by its unwind data.
    pub fn describe(&self, pc: u64, return_address: bool) -> String {
        let start = function_start(pc, return_address);
        format!("{}+{:#x}", self.name(start), pc.wrapping_sub(start))
    }
}

impl Default for Symbols {
    fn default() -> Self {
        Symbols::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An address inside this function, which the optimizer keeps apart.
    #[inline(never)]
    fn known_probe_function() -> u64 {
        let at: u64;
        // SAFETY: reads the instruction pointer.
        unsafe { std::arch::asm!("lea {}, [rip]", out(reg) at, options(nomem, nostack)) };
        std::hint::black_box(at)
    }

    #[test]
    fn a_function_of_the_program_is_named_from_its_pdb() {
        let inside = known_probe_function();
        let start = function_start(inside, false);
        assert!(start <= inside && inside - start < 4096);
        let name = Symbols::new().name(start);
        if name.contains(".exe+0x") {
            eprintln!("no PDB beside the test binary; skipped");
            return;
        }
        assert!(name.contains("known_probe_function"), "{name}");
        assert!(!name.contains("::h"), "{name}");
    }

    #[test]
    fn the_hash_is_cut_off() {
        assert_eq!(strip_hash("a::b::h0123456789abcdef"), "a::b");
        assert_eq!(strip_hash("a::hello"), "a::hello");
    }
}
