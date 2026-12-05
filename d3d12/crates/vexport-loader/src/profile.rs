//! Where the process's time goes: `VEXPORT_PROFILE=<from>,<to>,<ms>,<file>`
//! samples the stacks of the busiest threads every `<ms>` milliseconds
//! between two times (seconds, as `VEXPORT_STACKS`; `<to>` may be `end`, until
//! the process ends) and writes them counted to `<file>` (several of them, one
//! after another, with `;` between). A thread that waits is sampled like one
//! that runs: its top frame says which (`ntdll`'s system calls).
//!
//! `<file>` is the report by function: for each group of threads (the thread's
//! name without its trailing number) the functions by self and inclusive time,
//! with the callers of the busiest. `<file>.stacks.txt` is the raw stacks:
//! `thread <id> <start> <cpu ms> <samples> <name>`, then
//! `stack <thread> <phase> <count> <frame>;<frame>;...` (innermost first, as
//! `module+rva`), where the phase is what the caller's function says of the
//! frame at that moment. Both are written again every
//! `VEXPORT_PROFILE_FLUSH_S` seconds (default 30), each by a temporary file
//! renamed over the old one, so a game that is killed leaves the last of them.
//!
//! `VEXPORT_PROFILE_ONLY=<name>[,<name>..]` samples only the threads whose
//! name or start (`module+rva`) holds one of them, which makes the rounds
//! short. `VEXPORT_PROFILE_BUSIEST=<n>` (default 16) is how many of the
//! busiest threads are sampled.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, WAIT_OBJECT_0};
use windows_sys::Win32::System::Threading::{
    GetThreadTimes, OpenThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
    WaitForSingleObject,
};

use crate::crash::locate;
use crate::stacks::{frames_of_strict, name_of, other_threads, start_of};
use crate::symbols::{Symbols, function_start};

/// How often the threads to sample are chosen anew.
const CHOOSE: Duration = Duration::from_secs(1);
/// The raw stacks kept; samples of others are counted as dropped.
const RAW_STACKS: usize = 20_000;
/// Threads that have exited, kept for the raw stacks' file.
const RETIRED: usize = 5_000;

/// What `VEXPORT_PROFILE` says: from, to (`None`: the process's end), every,
/// the file.
type Asked = (Duration, Option<Duration>, Duration, String);

fn asked(list: &str) -> Option<Asked> {
    let mut parts = list.splitn(4, ',');
    let from = parts.next()?.trim().parse::<f64>().ok()?;
    let to = parts.next()?.trim();
    let ms = parts.next()?.trim().parse::<f64>().ok()?;
    let of = |s: f64| Duration::try_from_secs_f64(s).ok();
    let to = if to.eq_ignore_ascii_case("end") { None } else { Some(of(to.parse::<f64>().ok()?)?) };
    let file = parts.next()?.trim().to_string();
    Some((of(from)?, to, of(ms / 1000.0)?, file))
        .filter(|(a, b, ms, f)| b.is_none_or(|b| *a < b) && !ms.is_zero() && !f.is_empty())
}

struct Thread {
    id: u32,
    handle: HANDLE,
    start: String,
    name: String,
    /// The name without its trailing number: the threads of a pool are one group.
    group: String,
    /// Its processor time, 100 ns: at first, when last chosen, now.
    first: u64,
    last: u64,
    now: u64,
    samples: u64,
}

fn cpu(thread: HANDLE) -> u64 {
    // SAFETY: zeroed is a valid FILETIME, and the calls write them.
    let mut t: [FILETIME; 4] = unsafe { std::mem::zeroed() };
    let [a, b, c, d] = &mut t;
    // SAFETY: an open thread; the pointers are to the structures above.
    unsafe { GetThreadTimes(thread, a, b, c, d) };
    let of = |f: &FILETIME| u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime);
    of(&t[2]) + of(&t[3])
}

/// The group of a thread: its name without a trailing `-<digits>`, ` <digits>`
/// or `<digits>`; a thread with no name is told by where it started.
fn group_of(name: &str, start: &str) -> String {
    if name.is_empty() {
        return format!("unnamed ({start})");
    }
    let bare = name.trim_end_matches(|c: char| c.is_ascii_digit());
    if bare.len() == name.len() || bare.is_empty() {
        return name.to_string();
    }
    bare.strip_suffix(['-', ' ']).unwrap_or(bare).to_string()
}

/// The numbers kept between rounds, bounded by the program's functions and
/// the groups, not by the time.
#[derive(Default)]
struct Totals {
    rounds: u64,
    round_us: u64,
    walks: u64,
    suspended_us: u64,
    suspended_max: u64,
    phases: HashMap<u32, u64>,
    group_ids: HashMap<String, u32>,
    groups: Vec<String>,
    group_samples: Vec<u64>,
    /// (group, function start): self and inclusive samples.
    functions: HashMap<(u32, u64), (u64, u64)>,
    /// (group, function start, its caller's start): samples with it innermost.
    callers: HashMap<(u32, u64, u64), u64>,
    raw: HashMap<(u32, u32, Vec<u64>), u64>,
    dropped: u64,
    seen: u64,
}

impl Totals {
    fn group(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.group_ids.get(name) {
            return id;
        }
        let id = self.groups.len() as u32;
        self.group_ids.insert(name.to_string(), id);
        self.groups.push(name.to_string());
        self.group_samples.push(0);
        id
    }

    /// Counts one walk of a thread of `group`: the frames, the function each
    /// is in (the innermost exactly, the others as return addresses).
    fn add(&mut self, id: u32, group: u32, phase: u32, frames: Vec<u64>) {
        let starts: Vec<u64> = frames.iter().enumerate().map(|(i, &pc)| function_start(pc, i > 0)).collect();
        self.group_samples[group as usize] += 1;
        self.functions.entry((group, starts[0])).or_default().0 += 1;
        let mut distinct = starts.clone();
        distinct.sort_unstable();
        distinct.dedup();
        for f in distinct {
            self.functions.entry((group, f)).or_default().1 += 1;
        }
        if let Some(&caller) = starts.get(1) {
            *self.callers.entry((group, starts[0], caller)).or_default() += 1;
        }
        let key = (id, phase, frames);
        if self.raw.len() < RAW_STACKS || self.raw.contains_key(&key) {
            *self.raw.entry(key).or_default() += 1;
        } else {
            self.dropped += 1;
        }
    }
}

/// Reads `VEXPORT_PROFILE` and, if set, starts the thread that samples.
/// `phase` is asked at each round.
pub fn profile_on_schedule(phase: fn() -> u32) {
    let Ok(list) = std::env::var("VEXPORT_PROFILE") else {
        return;
    };
    let start = Instant::now();
    let all: Vec<_> = list.split(';').filter_map(asked).collect();
    std::thread::spawn(move || {
        for one in all {
            profile(one, start, phase);
        }
    });
}

fn env_number(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn profile((from, to, every, file): Asked, start: Instant, phase: fn() -> u32) {
    std::thread::sleep(from.saturating_sub(start.elapsed()));
    eprintln!("Vexport: the profile begins");
    let begun = Instant::now();
    let flush = Duration::try_from_secs_f64(env_number("VEXPORT_PROFILE_FLUSH_S", 30.0).max(1.0)).unwrap_or(Duration::from_secs(30));
    let mut threads: HashMap<u32, Thread> = HashMap::new();
    let mut retired: Vec<Thread> = Vec::new();
    let mut chosen: Vec<u32> = Vec::new();
    let mut totals = Totals::default();
    let mut choose_at = Instant::now();
    let mut flush_at = Instant::now() + flush;
    while to.is_none_or(|to| start.elapsed() < to) {
        let round = Instant::now();
        if round >= choose_at {
            choose_at = round + CHOOSE;
            choose(&mut threads, &mut retired, &mut chosen);
        }
        let phase = phase();
        *totals.phases.entry(phase).or_default() += 1;
        for id in &chosen {
            if let Some(t) = threads.get_mut(id) {
                let (frames, _, suspended) = frames_of_strict(t.handle);
                t.samples += 1;
                totals.walks += 1;
                totals.suspended_us += suspended;
                totals.suspended_max = totals.suspended_max.max(suspended);
                if !frames.is_empty() {
                    let group = totals.group(&t.group);
                    totals.add(*id, group, phase, frames);
                }
            }
        }
        totals.rounds += 1;
        totals.round_us += round.elapsed().as_micros() as u64;
        if Instant::now() >= flush_at {
            flush_at = Instant::now() + flush;
            choose(&mut threads, &mut retired, &mut chosen);
            flush_files(&file, begun, &mut threads, &retired, &mut totals);
        }
        std::thread::sleep(every.saturating_sub(round.elapsed()));
    }
    choose(&mut threads, &mut retired, &mut chosen);
    flush_files(&file, begun, &mut threads, &retired, &mut totals);
    for t in threads.values().filter(|t| !t.handle.is_null()) {
        // SAFETY: opened by `choose`.
        unsafe { CloseHandle(t.handle) };
    }
}

fn flush_files(file: &str, begun: Instant, threads: &mut HashMap<u32, Thread>, retired: &[Thread], totals: &mut Totals) {
    let seconds = begun.elapsed().as_secs_f64();
    totals.seen = (threads.len() + retired.len()) as u64;
    let stacks = format!("{file}.stacks.txt");
    let report = replace_with(file, |out| write_report(out, seconds, totals));
    let raw = replace_with(&stacks, |out| write_stacks(out, threads, retired, totals));
    match report.and(raw) {
        Ok(()) => eprintln!("Vexport: the profile is in {file} ({seconds:.0} s so far)"),
        Err(e) => eprintln!("Vexport: the profile was not written: {e}"),
    }
}

/// Writes `file` whole through `<file>.tmp` and a rename over it.
fn replace_with(file: &str, write: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> std::io::Result<()>) -> std::io::Result<()> {
    let tmp = format!("{file}.tmp");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    write(&mut out)?;
    out.flush()?;
    drop(out);
    std::fs::rename(&tmp, file)
}

/// Opens the threads that are new, drops those that have exited, and chooses
/// the ones to sample.
fn choose(threads: &mut HashMap<u32, Thread>, retired: &mut Vec<Thread>, chosen: &mut Vec<u32>) {
    let exited: Vec<u32> = threads
        .iter()
        // SAFETY: an open thread handle of ours.
        .filter(|(_, t)| !t.handle.is_null() && unsafe { WaitForSingleObject(t.handle, 0) } == WAIT_OBJECT_0)
        .map(|(&id, _)| id)
        .collect();
    for id in exited {
        if let Some(mut t) = threads.remove(&id) {
            t.now = cpu(t.handle);
            // SAFETY: opened below, closed once.
            unsafe { CloseHandle(t.handle) };
            t.handle = std::ptr::null_mut();
            if retired.len() < RETIRED {
                retired.push(t);
            }
        }
    }
    for id in other_threads() {
        threads.entry(id).or_insert_with(|| {
            // SAFETY: opens a thread of our own process; kept open until it
            // exits, so the id stays its own.
            let handle =
                unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id) };
            let first = if handle.is_null() { 0 } else { cpu(handle) };
            let start = if handle.is_null() { String::new() } else { locate(start_of(handle)) };
            let name = if handle.is_null() { String::new() } else { name_of(handle) };
            Thread {
                id,
                handle,
                group: group_of(&name, &start),
                start,
                name,
                first,
                last: first,
                now: first,
                samples: 0,
            }
        });
    }
    let mut ran: Vec<(u64, u32)> = Vec::new();
    for (&id, t) in threads.iter_mut().filter(|(_, t)| !t.handle.is_null()) {
        if t.name.is_empty() {
            // A thread names itself after it starts.
            t.name = name_of(t.handle);
            t.group = group_of(&t.name, &t.start);
        }
        t.now = cpu(t.handle);
        ran.push((t.now - t.last, id));
        t.last = t.now;
    }
    ran.sort_unstable_by(|a, b| b.cmp(a));
    // `VEXPORT_PROFILE_ONLY=<name>[,<name>..]`: only the threads whose name holds one of these are sampled.
    // A round over the 28 busiest took some 160 ms of stack walks (a 20 s profile at "4 ms" came to 125
    // rounds, 2026-11-27); one or two threads are walked a few hundred times a second.
    static ONLY: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let only = ONLY.get_or_init(|| {
        std::env::var("VEXPORT_PROFILE_ONLY")
            .map(|v| v.split(',').map(|n| n.trim().to_owned()).filter(|n| !n.is_empty()).collect())
            .unwrap_or_default()
    });
    static BUSIEST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let busiest = *BUSIEST.get_or_init(|| env_number("VEXPORT_PROFILE_BUSIEST", 16.0).max(1.0) as usize);
    *chosen = ran
        .into_iter()
        .map(|(_, id)| id)
        .filter(|id| only.is_empty() || threads.get(id).is_some_and(|t| only.iter().any(|n| t.name.contains(n.as_str()) || t.start.contains(n.as_str()))))
        .take(busiest)
        .collect();
}

/// The raw stacks, in the file's old form.
fn write_stacks(
    out: &mut impl std::io::Write,
    threads: &HashMap<u32, Thread>,
    retired: &[Thread],
    totals: &Totals,
) -> std::io::Result<()> {
    writeln!(out, "rounds {}", totals.rounds)?;
    for (phase, n) in &totals.phases {
        writeln!(out, "phase {phase} {n}")?;
    }
    for t in threads.values().chain(retired) {
        writeln!(out, "thread {} {} {} {} {}", t.id, t.start, (t.now - t.first) / 10_000, t.samples, t.name)?;
    }
    let mut names: HashMap<u64, String> = HashMap::new();
    for ((id, phase, frames), n) in &totals.raw {
        write!(out, "stack {id} {phase} {n} ")?;
        for f in frames {
            let name = names.entry(*f).or_insert_with(|| locate(*f as usize));
            write!(out, "{name};")?;
        }
        writeln!(out)?;
    }
    Ok(())
}

/// One function's line.
struct Line {
    start: u64,
    own: u64,
    inclusive: u64,
}

fn write_report(out: &mut impl std::io::Write, seconds: f64, totals: &Totals) -> std::io::Result<()> {
    let symbols = Symbols::global();
    let rounds = totals.rounds.max(1) as f64;
    let walks = totals.walks.max(1);
    let mut text = String::new();
    let _ = writeln!(text, "seconds profiled {seconds:.1}");
    let _ = writeln!(text, "rounds {}", totals.rounds);
    let _ = writeln!(text, "average round {:.1} ms", totals.round_us as f64 / rounds / 1000.0);
    let _ = writeln!(
        text,
        "thread walks {}, suspended on average {} us, at most {} us",
        totals.walks,
        totals.suspended_us / walks,
        totals.suspended_max
    );
    let _ = writeln!(text, "threads seen {}", totals.seen);
    let _ = writeln!(text, "raw stacks dropped {}", totals.dropped);
    let mut phases: Vec<_> = totals.phases.iter().collect();
    phases.sort();
    for (phase, n) in phases {
        let _ = writeln!(text, "phase {phase}: {n} rounds");
    }

    // The functions by group, and for the program's own threads together.
    let mut by_group: Vec<Vec<Line>> = totals.groups.iter().map(|_| Vec::new()).collect();
    let mut ours: HashMap<u64, (u64, u64)> = HashMap::new();
    let mut ours_samples = 0;
    for (g, name) in totals.groups.iter().enumerate() {
        if name.to_ascii_lowercase().starts_with("vexport") {
            ours_samples += totals.group_samples[g];
        }
    }
    for (&(g, start), &(own, inclusive)) in &totals.functions {
        by_group[g as usize].push(Line { start, own, inclusive });
        if totals.groups[g as usize].to_ascii_lowercase().starts_with("vexport") {
            let e = ours.entry(start).or_default();
            e.0 += own;
            e.1 += inclusive;
        }
    }
    let mut callers: HashMap<(u32, u64), Vec<(u64, u64)>> = HashMap::new();
    for (&(g, callee, caller), &n) in &totals.callers {
        callers.entry((g, callee)).or_default().push((caller, n));
    }

    let percent = |n: u64, of: u64| n as f64 * 100.0 / of.max(1) as f64;
    let _ = writeln!(text, "\n== ALL THREADS OF OURS (vexport*): {ours_samples} samples");
    let mut all: Vec<Line> = ours.into_iter().map(|(start, (own, inclusive))| Line { start, own, inclusive }).collect();
    all.sort_by(|a, b| b.own.cmp(&a.own).then(b.inclusive.cmp(&a.inclusive)));
    for l in all.iter().take(40) {
        let _ = writeln!(
            text,
            "  self {:5.1}%  incl {:5.1}%  {:>7} samples  {}",
            percent(l.own, ours_samples),
            percent(l.inclusive, ours_samples),
            l.own,
            symbols.name(l.start)
        );
    }

    let mut order: Vec<usize> = (0..totals.groups.len()).collect();
    order.sort_by_key(|&g| std::cmp::Reverse(totals.group_samples[g]));
    for g in order.into_iter().take(20) {
        let samples = totals.group_samples[g];
        let _ = writeln!(
            text,
            "\n== {}: {samples} samples ({:.0}% of rounds)",
            totals.groups[g],
            samples as f64 * 100.0 / rounds
        );
        let lines = &mut by_group[g];
        lines.sort_by(|a, b| b.own.cmp(&a.own).then(b.inclusive.cmp(&a.inclusive)));
        for l in lines.iter().take(30) {
            let mut line = format!(
                "  self {:5.1}%  incl {:5.1}%  {}",
                percent(l.own, samples),
                percent(l.inclusive, samples),
                symbols.name(l.start)
            );
            if let Some(who) = callers.get_mut(&(g as u32, l.start)) {
                who.sort_by_key(|&(c, n)| (std::cmp::Reverse(n), c));
                let top: Vec<String> =
                    who.iter().take(3).map(|&(c, n)| format!("{} {:.0}%", symbols.name(c), percent(n, l.own))).collect();
                let _ = write!(line, "  <- callers: {}", top.join(", "));
            }
            let _ = writeln!(text, "{line}");
        }
        let _ = writeln!(text, "  by inclusive:");
        lines.sort_by(|a, b| b.inclusive.cmp(&a.inclusive).then(b.own.cmp(&a.own)));
        for l in lines.iter().take(20) {
            let _ = writeln!(
                text,
                "  incl {:5.1}%  self {:5.1}%  {}",
                percent(l.inclusive, samples),
                percent(l.own, samples),
                symbols.name(l.start)
            );
        }
    }
    out.write_all(text.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_asked_is_read_whole_or_not_at_all() {
        assert_eq!(
            asked("150, 160.5,5,D:\\a b,c.txt"),
            Some((
                Duration::from_secs(150),
                Some(Duration::from_millis(160_500)),
                Duration::from_millis(5),
                "D:\\a b,c.txt".to_string()
            ))
        );
        assert_eq!(
            asked("10,end,5,x"),
            Some((Duration::from_secs(10), None, Duration::from_millis(5), "x".to_string()))
        );
        assert_eq!(asked("150,160,5"), None);
        assert_eq!(asked("160,150,5,x"), None);
        assert_eq!(asked("a,160,5,x"), None);
        assert_eq!(asked("-1,160,5,x"), None);
        assert_eq!(asked("1,160,0,x"), None);
    }

    #[test]
    fn a_pool_of_threads_is_one_group() {
        assert_eq!(group_of("vexport-worker-12", "x+0x1"), "vexport-worker");
        assert_eq!(group_of("Worker 3", "x+0x1"), "Worker");
        assert_eq!(group_of("pool7", "x+0x1"), "pool");
        assert_eq!(group_of("render", "x+0x1"), "render");
        assert_eq!(group_of("", "gta.exe+0x10"), "unnamed (gta.exe+0x10)");
    }
}
