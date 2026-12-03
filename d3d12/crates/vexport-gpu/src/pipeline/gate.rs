//! A gate on the pipeline workers by the PC's free memory (`VEXPORT_PIPELINE_MEMORY_GATE=<GB>`, off by default;
//! `crate::policy::Strategy::PipelineMemoryGate`). A worker about to make a host pipeline waits until the PC has
//! `<GB>` of physical memory free, plus 1 GB for each pipeline being made already. It is let through anyway when no
//! other is being made, when a draw or a pass over the screen waits for the pipeline and fewer than
//! [`WANTED_AT_ONCE`] are being made, or after [`TIMEOUT`].
//!
//! Why: each pipeline made holds the driver's compiler memory while it is made, and the workers make many at once
//! (8 to 16, plus the slow-pipeline workers). Free memory fell from 15.7 to 2.4 GB in the first minute of a run while
//! ~5,000 pipelines were made ahead (session play-1202-040835), and every crash seen so far came with under 1 GB
//! free. The same idea, gated on free commit, took another port of the title (xcl, `gpu/recomp/dxc.rs`
//! `wait_for_memory`: 6 GB of commit kept free, 1 GB more a compile) from dying in the driver's pipeline compiler at
//! 28.7 GB of commit to 16-17 GB with its other change. Here physical memory is the gate: on this PC commit stayed
//! 10-20 GB free while physical memory ran out. Not measured yet: the gate may leave pipelines unmade for longer
//! (draws dropped, "SHADERS COMPILING") while memory is short.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Pipelines a draw waits for, let through below the free-memory line while fewer than this are being made.
const WANTED_AT_ONCE: usize = 4;
/// The longest a worker waits.
const TIMEOUT: Duration = Duration::from_secs(60);
/// What each pipeline being made adds to the line.
const PER_PIPELINE: u64 = 1 << 30;

/// The line in bytes (`VEXPORT_PIPELINE_MEMORY_GATE=<GB>`), or `None`: off.
fn line() -> Option<u64> {
    static LINE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LINE.get_or_init(|| {
        let gb: f64 = std::env::var("VEXPORT_PIPELINE_MEMORY_GATE").ok()?.trim().parse().ok()?;
        (crate::policy::on(crate::policy::Strategy::PipelineMemoryGate) && gb > 0.0).then_some((gb * (1u64 << 30) as f64) as u64)
    })
}

/// Pipelines being made through the gate.
static WORKING: AtomicUsize = AtomicUsize::new(0);
/// Admissions are decided one at a time, so that workers woken together cannot all pass one look at the memory.
static DECIDING: Mutex<()> = Mutex::new(());
/// Since the start: workers that waited, milliseconds they waited in all, and waits that ran out.
static WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The PC's free physical memory in bytes, if Windows answers.
fn free_physical() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data, its size set, filled in by the call.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: as above.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullAvailPhys)
}

/// Whether a pipeline may be made now: `free` bytes free, `working` being made, `wanted` by a draw.
fn admits(line: u64, free: Option<u64>, working: usize, wanted: bool, timed_out: bool) -> bool {
    let need = line.saturating_add(working as u64 * PER_PIPELINE);
    working == 0 || timed_out || free.is_none_or(|f| f >= need) || (wanted && working < WANTED_AT_ONCE)
}

/// A pipeline let through the gate, until it is dropped.
pub(super) struct Admitted(bool);

impl Drop for Admitted {
    fn drop(&mut self) {
        if self.0 {
            WORKING.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Waits until a pipeline may be made (at once with the gate off).
pub(super) fn admit(wanted: bool) -> Admitted {
    let Some(line) = line() else {
        return Admitted(false);
    };
    let started = Instant::now();
    let mut waited = false;
    loop {
        {
            let _deciding = DECIDING.lock().unwrap_or_else(|e| e.into_inner());
            let timed_out = started.elapsed() >= TIMEOUT;
            if admits(line, free_physical(), WORKING.load(Ordering::Acquire), wanted, timed_out) {
                WORKING.fetch_add(1, Ordering::AcqRel);
                if waited {
                    let ms = started.elapsed().as_millis() as u64;
                    WAITS[0].fetch_add(1, Ordering::Relaxed);
                    WAITS[1].fetch_add(ms, Ordering::Relaxed);
                    if timed_out {
                        WAITS[2].fetch_add(1, Ordering::Relaxed);
                    }
                    if ms >= 1000 {
                        tracing::info!(
                            ms,
                            wanted,
                            waits = WAITS[0].load(Ordering::Relaxed),
                            waited_ms = WAITS[1].load(Ordering::Relaxed),
                            ran_out = WAITS[2].load(Ordering::Relaxed),
                            "a pipeline waited for the PC's free memory (VEXPORT_PIPELINE_MEMORY_GATE)"
                        );
                    }
                }
                return Admitted(true);
            }
        }
        waited = true;
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Since the start: pipelines that waited at the gate, milliseconds waited in all, waits that ran out.
pub(crate) fn waits() -> [u64; 3] {
    WAITS.each_ref().map(|w| w.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::{PER_PIPELINE, admits};

    const GB: u64 = 1 << 30;

    #[test]
    fn the_gate_lets_one_through_and_waits_below_the_line() {
        let line = 6 * GB;
        // Nothing being made: through, whatever the memory.
        assert!(admits(line, Some(0), 0, false, false));
        // Enough free for the line and the ones being made.
        assert!(admits(line, Some(line + 2 * PER_PIPELINE), 2, false, false));
        // Below it: an early one waits.
        assert!(!admits(line, Some(line + PER_PIPELINE), 2, false, false));
        // A draw's goes, up to the few at once.
        assert!(admits(line, Some(GB), 3, true, false));
        assert!(!admits(line, Some(GB), 4, true, false));
        // A wait that ran out goes.
        assert!(admits(line, Some(0), 9, false, true));
        // Windows did not answer: through.
        assert!(admits(line, None, 9, false, false));
    }
}
