//! Command allocators shared by host lists (`VEXPORT_SHARED_ALLOCATORS`, `crate::policy::Strategy::SharedAllocators`;
//! off by default).
//!
//! Without it every host list has a command allocator of its own for as long as it lives, and an allocator never
//! gives back the most its list ever recorded (Microsoft: `ID3D12CommandAllocator::Reset` reuses the memory, it does
//! not shrink it). Measured, session play-1202-175944 (RTX 5070 Ti 16 GB, 32 GB RAM): a walk of the address space
//! found 803 write-combined private allocations of 32 MB (8.4 GB) and 47 of 64 MB (3 GB) nothing the runtime counts
//! explains, and they went with the host lists alive: ~1,750 normally; with `VEXPORT_HOST_LIST_CAP` making and
//! letting go some 230 lists a frame, 5,000-6,600 alive and private memory 9 GB higher. On the console the title made
//! ~632 lists.
//!
//! With it the allocator is the recording's, not the list's, as D3D12 titles on the PC do it (Microsoft, "Recording
//! command lists": lists can be reset at once and pooled, an allocator only once the GPU is done with it; AMD and
//! NVIDIA, "Practical DX12": hundreds of allocators is wrong, reuse them, about one per recording thread and frame in
//! flight):
//!
//! - a host list takes an allocator from [`POOL`] (or a new one) when it is opened for recording (its reset, or its
//!   making), and holds it while it records, is closed and is in flight: what it recorded lives in it;
//! - once its submission has run (`crate::list::recycle`, which is called only for submissions waited for: the
//!   fence passed) or if it was never submitted, the allocator is reset and goes back to the pool, and the list waits
//!   idle without one; a closed list may be reset later with any allocator;
//! - the pool keeps at most `VEXPORT_SHARED_ALLOCATORS_KEEP` (256) allocators and `VEXPORT_SHARED_ALLOCATORS_CALLS`
//!   (2,000,000) title calls' worth of them (the most calls one recording put into each: what the driver holds per
//!   call is not measured yet, so calls stand for bytes); past either the largest go first, and those not taken for
//!   30 s go (the surplus of a spike). A quarter of both while the PC is short of memory.
//!
//! An allocator goes into the pool only from where the path without the switch resets it already
//! (`HostList::reset`, `HostList::reset_idle`, a list just made and closed empty): nothing that runs is ever in one
//! taken from the pool. A list holding none keeps what it recorded before its allocator went back, which the driver
//! refuses to run ("the command allocator was reset after the command list was recorded", a device removed for an
//! invalid call: session play-1202-213706); one sent so (the title submits a list again without a reset) is closed
//! empty on an allocator first (`HostList::runnable`, at every submission). Decided once at the start (the idle lists are kept open or closed by it), so `VEXPORT_AB`
//! does not switch it.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether host lists share command allocators: the policy row, read once for the run.
pub(crate) fn shared() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::policy::on(crate::policy::Strategy::SharedAllocators))
}

/// A shared allocator: the most title calls one recording put into it ([`super::HostList::count_call`]), when it
/// was last put in the pool ([`super::now_ms`]), and its place in [`ALIVE`].
pub(crate) struct Pooled {
    pub(super) allocator: ID3D12CommandAllocator,
    most: u64,
    put_by: u64,
    _alive: Alive,
}

impl Pooled {
    /// A recording of `calls` title calls was in it.
    pub(super) fn note(&mut self, calls: u64) {
        self.most = self.most.max(calls);
    }
}

/// One in [`ALIVE`] while a shared allocator lives.
struct Alive;

impl Alive {
    fn new() -> Alive {
        ALIVE.fetch_add(1, Relaxed);
        Alive
    }
}

impl Drop for Alive {
    fn drop(&mut self) {
        ALIVE.fetch_sub(1, Relaxed);
    }
}

/// Shared allocators alive now (pooled, or held by a list recording, closed or in flight).
static ALIVE: AtomicU64 = AtomicU64::new(0);

/// Since the start: allocators made, taken from the pool, given back to it, and let go by it.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Since the start: lists sent while holding no allocator, closed empty on one first (`HostList::runnable`): a
/// title's list submitted again without a reset.
pub(crate) static EMPTY_RUNS: AtomicU64 = AtomicU64::new(0);

/// Allocators no list holds, reset, the last given back on top.
static POOL: Mutex<Vec<Pooled>> = Mutex::new(Vec::new());

/// An allocator not taken for this long goes.
const STALE_MS: u64 = 30_000;
/// [`STALE_MS`] while the PC is short of memory. The pool's caps stay as they are then: a quarter of them (as it was)
/// had the pool let go of ~1,050 allocators a second and make ~1,025 anew in session play-1204-111751 (3,700 given
/// back a second, 64 kept), each new one memory of the driver's again (the device's share of the PC's memory 2,254 ->
/// 2,986 MB against the run before without the switch). What is not taken again goes by age instead, and that is the
/// surplus.
const STALE_PRESSED_MS: u64 = 3_000;

/// `VEXPORT_SHARED_ALLOCATORS_KEEP`: the most allocators the pool keeps (1024; 8 to 4096). It was 256, and a quarter
/// of that while the PC was short of memory, under the ~700 lists recording or in flight at once in the world.
fn keep_most() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| keep_of(std::env::var("VEXPORT_SHARED_ALLOCATORS_KEEP").ok().as_deref()))
}

fn keep_of(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(1024usize).clamp(8, 4096)
}

/// `VEXPORT_SHARED_ALLOCATORS_CALLS`: the most title calls' worth the pool keeps, summed over its allocators
/// (20,000,000; 10,000 to 100,000,000; it was 2,000,000).
fn calls_most() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| calls_of(std::env::var("VEXPORT_SHARED_ALLOCATORS_CALLS").ok().as_deref()))
}

fn calls_of(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(20_000_000u64).clamp(10_000, 100_000_000)
}

/// An allocator for a list opening for recording: the last one given back, or a new one. Reset already.
pub(super) fn take(device: &ID3D12Device) -> windows::core::Result<Pooled> {
    if let Some(pooled) = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        COUNTS[1].fetch_add(1, Relaxed);
        return Ok(pooled);
    }
    // SAFETY: plain object creation.
    let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)? };
    COUNTS[0].fetch_add(1, Relaxed);
    Ok(Pooled { allocator, most: 0, put_by: 0, _alive: Alive::new() })
}

/// A list is done with `pooled`, into which it recorded `calls` title calls: reset and kept, or let go.
///
/// # Safety
///
/// Every submission of the list that recorded into it has run (its fence passed), or it was never submitted, and
/// the list is closed: no list records into it.
pub(super) unsafe fn give(mut pooled: Pooled, calls: u64) {
    pooled.note(calls);
    // SAFETY: as the caller says.
    if unsafe { pooled.allocator.Reset() }.is_err() {
        COUNTS[3].fetch_add(1, Relaxed);
        return;
    }
    COUNTS[2].fetch_add(1, Relaxed);
    pooled.put_by = super::now_ms();
    let pressed = crate::residency::limited_host_ram();
    let stale = if pressed { STALE_PRESSED_MS } else { STALE_MS };
    let gone = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.push(pooled);
        over(&mut pool, keep_most(), calls_most(), stale, super::now_ms())
    };
    COUNTS[3].fetch_add(gone.len() as u64, Relaxed);
    // Let go outside the lock.
    drop(gone);
}

/// Takes out of `pool` (the last given back on top) those put by more than `stale` ms before `now`, then the
/// largest while it holds more than `keep` or more than `calls` calls' worth.
fn over<T: Sizes>(pool: &mut Vec<T>, keep: usize, calls: u64, stale: u64, now: u64) -> Vec<T> {
    let stale = pool.iter().take_while(|p| now.saturating_sub(p.put_by()) > stale).count();
    let mut gone: Vec<T> = pool.drain(..stale).collect();
    let mut sum: u64 = pool.iter().map(Sizes::most).sum();
    while pool.len() > keep || (sum > calls && !pool.is_empty()) {
        let Some(largest) = (0..pool.len()).max_by_key(|&i| pool[i].most()) else { break };
        let p = pool.remove(largest);
        sum -= p.most();
        gone.push(p);
    }
    gone
}

/// What [`over`] reads of a pooled allocator.
trait Sizes {
    fn most(&self) -> u64;
    fn put_by(&self) -> u64;
}

impl Sizes for Pooled {
    fn most(&self) -> u64 {
        self.most
    }
    fn put_by(&self) -> u64 {
        self.put_by
    }
}

/// For the memory line: shared allocators alive, pooled, held by lists (recording, closed or in flight), and since
/// the start made, taken from the pool, given back and let go.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn counts() -> [u64; 8] {
    let alive = ALIVE.load(Relaxed);
    let pooled = POOL.lock().unwrap_or_else(|e| e.into_inner()).len() as u64;
    [
        alive,
        pooled,
        alive.saturating_sub(pooled),
        COUNTS[0].load(Relaxed),
        COUNTS[1].load(Relaxed),
        COUNTS[2].load(Relaxed),
        COUNTS[3].load(Relaxed),
        EMPTY_RUNS.load(Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::{Sizes, calls_of, keep_of, over};

    struct P(u64, u64);
    impl Sizes for P {
        fn most(&self) -> u64 {
            self.0
        }
        fn put_by(&self) -> u64 {
            self.1
        }
    }

    #[test]
    fn the_pools_bounds_are_read_within_their_limits() {
        assert_eq!(keep_of(None), 1024);
        assert_eq!(keep_of(Some(" 64 ")), 64);
        assert_eq!(keep_of(Some("1")), 8);
        assert_eq!(keep_of(Some("99999")), 4096);
        assert_eq!(calls_of(None), 20_000_000);
        assert_eq!(calls_of(Some("5")), 10_000);
    }

    /// A closed list gives its allocator back and is reset later on another; the one given back is taken again,
    /// reset, by the next list.
    #[test]
    fn a_closed_list_is_reset_on_any_allocator() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device; shared allocators not tested");
            return;
        };
        let device = &host.device;
        let first = super::take(device).unwrap();
        // SAFETY: plain object creation and recording on objects of ours; nothing is submitted.
        unsafe {
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &first.allocator, None).unwrap();
            list.ClearState(None);
            list.Close().unwrap();
            super::give(first, 1);
            // (The one just given back, or another test's: the pool is the process's.)
            let other = super::take(device).unwrap();
            list.Reset(&other.allocator, None).unwrap();
            list.ClearState(None);
            list.Close().unwrap();
            super::give(other, 1);
        }
    }

    /// The stale go first, then the largest while the pool holds too many or too much.
    #[test]
    fn the_largest_go_first_and_the_stale_with_them() {
        let now = 100_000;
        let mut pool = vec![P(5, 1_000), P(10, now), P(900, now), P(20, now), P(30, now)];
        let gone = over(&mut pool, 3, 1_000, super::STALE_MS, now);
        assert_eq!(gone.iter().map(|p| p.0).collect::<Vec<_>>(), vec![5, 900]);
        assert_eq!(pool.iter().map(|p| p.0).collect::<Vec<_>>(), vec![10, 20, 30]);
        // Too much: the largest goes though the count is under.
        let gone = over(&mut pool, 3, 35, super::STALE_MS, now);
        assert_eq!(gone.iter().map(|p| p.0).collect::<Vec<_>>(), vec![30]);
        assert_eq!(pool.len(), 2);
        // Short of memory: what was not taken for 3 s goes, whatever the caps.
        let mut pool = vec![P(1, now - 5_000), P(2, now - 100)];
        let gone = over(&mut pool, 1024, 1_000_000, super::STALE_PRESSED_MS, now);
        assert_eq!(gone.iter().map(|p| p.0).collect::<Vec<_>>(), vec![1]);
    }
}
