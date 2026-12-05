//! One tracing setup for every binary.
//!
//! Filter with `VEXPORT_LOG` (falls back to `RUST_LOG`), e.g.
//! `VEXPORT_LOG=vexport_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for.

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

pub fn init(default_level: &str) {
    let filter = std::env::var("VEXPORT_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(default_level));
    let layer = tracing_subscriber::fmt::layer().with_target(true);
    if queued() {
        let _ = tracing_subscriber::registry().with(CAP).with(filter).with(layer.with_writer(Queue)).try_init();
    } else {
        let _ = tracing_subscriber::registry().with(CAP).with(filter).with(layer.with_writer(std::io::stderr)).try_init();
    }
}

/// `VEXPORT_LOG_QUEUED=1` (off by default): log lines are handed to a thread of their own that writes them to
/// stderr, instead of each thread that logs writing its line there itself. The launcher sends stderr to a file, and
/// a write to it that stalls (the disk, a scanner reading the growing file) stalled the thread that logged: in
/// play-1204-001031 the submitting thread stood in such a write for 4 s, and no frame began (frame 8627). Lines keep
/// their order; one that finds 64 Ki lines waiting is dropped and counted, and the count is written with the next
/// line that goes. Lines written with `eprintln!` (crash and hang reports) are not queued.
fn queued() -> bool {
    std::env::var_os("VEXPORT_LOG_QUEUED").is_some_and(|v| v == "1")
}

/// The lines waiting for the writing thread.
static LINES: std::sync::OnceLock<std::sync::mpsc::SyncSender<Vec<u8>>> = std::sync::OnceLock::new();

/// Lines dropped because 64 Ki were waiting, since the last that went.
static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn lines() -> &'static std::sync::mpsc::SyncSender<Vec<u8>> {
    LINES.get_or_init(|| {
        let (send, take) = std::sync::mpsc::sync_channel::<Vec<u8>>(64 << 10);
        let _ = std::thread::Builder::new().name("vexport-log".into()).spawn(move || {
            use std::io::Write;
            for line in take {
                // Stderr's lock is taken for each line alone: held for good, every `eprintln!` of another thread
                // waited for it for good (the reading of the player's context stopped at its first line, and the
                // keyboard stayed on the on-foot keys in a car: play-1204-002226).
                let mut err = std::io::stderr().lock();
                let dropped = DROPPED.swap(0, std::sync::atomic::Ordering::Relaxed);
                if dropped > 0 {
                    let _ = writeln!(err, "Vexport: {dropped} log lines dropped while the log could not be written fast enough");
                }
                let _ = err.write_all(&line);
            }
        });
        send
    })
}

/// [`queued`]'s writer: one per line.
struct Queue;

/// A line being formatted; it goes to the writing thread as it is dropped.
struct Line(Vec<u8>);

impl std::io::Write for Line {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for Line {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        if lines().try_send(std::mem::take(&mut self.0)).is_err() {
            DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Queue {
    type Writer = Line;

    fn make_writer(&'a self) -> Line {
        Line(Vec::with_capacity(256))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Lines go through the writing thread while other threads write to stderr themselves: neither waits for good.
    #[test]
    fn queued_lines_leave_stderr_free_for_other_writers() {
        use std::io::Write;
        drop(Line(b"a queued line
".to_vec()));
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = done.clone();
        std::thread::spawn(move || {
            eprintln!("a line of another thread");
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        let began = std::time::Instant::now();
        while !done.load(std::sync::atomic::Ordering::Relaxed) {
            assert!(began.elapsed() < std::time::Duration::from_secs(5), "eprintln waited for the writing thread");
            std::thread::yield_now();
        }
        let _ = std::io::stderr().flush();
    }

    #[test]
    fn a_line_is_kept_whole_until_it_goes() {
        let mut line = Line(Vec::new());
        line.write_all(b"one ").unwrap();
        line.write_all(b"two
").unwrap();
        assert_eq!(line.0, b"one two
");
        // (Dropped empty: nothing is sent.)
        line.0.clear();
    }
}
