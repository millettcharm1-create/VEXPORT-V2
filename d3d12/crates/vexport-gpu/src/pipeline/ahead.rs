//! Host pipelines made from the pipeline book as the title starts, before it
//! creates them (`VEXPORT_PIPELINES_AHEAD=1`; off by default, the launcher's).
//!
//! A host pipeline is made when the title creates its pipeline and an
//! earlier run drew with it (`library`'s early list), during loading; others
//! when a draw first asks. So nothing is made before the title gets to
//! creating that pipeline, at whatever pace its loading has, and what loading
//! has not reached when the world comes up is made with the world waiting:
//! "SHADERS COMPILING: 466 LEFT" and the window not responding for seconds
//! (session play-1129-235439 here: 2,474 pipelines listed early, 1,742 of
//! them created by the title in its first 20 s and the rest only a minute
//! later, at the world's door; play-1129-235851 the same with 1,749).
//!
//! The book (`known`) holds every pipeline the title ever created, its shader
//! containers and graphics state, by the key the title's creation computes.
//! With the switch, at the title's first pipeline creation a thread of ours
//! rebuilds from the book every pipeline of the early list and hands it to
//! the workers at once; when the title creates one of them, it is given that
//! one ([`take`]): made, or in the making since the title's first second. A
//! rebuilt pipeline whose key differs from the book's (a graphics state the
//! book does not hold whole) is left alone, counted, and made at creation as
//! before. The `vexport warm` step makes the same pipelines in processes of
//! its own before the start, for the driver's cache on disk; this makes the
//! ones the game itself holds.
//!
//! What it costs: the book read once (its pipelines' file whole, the shader
//! containers of the early ones), and the workers busy from the start, beside
//! the title's loading, as they would be a little later anyway. Not run in
//! the title yet.
//!
//! Two bounds, both off by default (`crate::policy`): `VEXPORT_PIPELINES_AHEAD_CAP` makes at most
//! `VEXPORT_PIPELINES_AHEAD_MOST` of the list ahead, in the book's order; `VEXPORT_PIPELINES_AHEAD_LET_GO` lets
//! go, after `VEXPORT_PIPELINES_AHEAD_LET_GO_S`, those the title has not created by then ([`let_go`]). The book does
//! not say which area of the world a pipeline is drawn in, so "only the current area's" cannot be chosen from it
//! yet. The title's own host pipelines are not let go: a list may have one bound, D3D12 does not hold a reference
//! for the list, and `make::Pending` keeps its host pipeline in a cell that is set once.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use super::make::Pending;

/// `VEXPORT_PIPELINES_AHEAD=1`.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VEXPORT_PIPELINES_AHEAD"))
}

/// The pipelines made ahead, by key, until the title creates them.
static READY: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);
/// Keys the title created before the thread got to them: not made twice.
static CREATED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
/// Rebuilt and handed to the workers; given to the title; keys that did not
/// match the book's; left out past the cap (`VEXPORT_PIPELINES_AHEAD_CAP`);
/// let go unclaimed (`VEXPORT_PIPELINES_AHEAD_LET_GO`).
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// For the memory line: [`COUNTS`] (handed out, given to the title, not matching, left out past the cap, let go)
/// and the pipelines made ahead that wait for the title now.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn counts() -> [u64; 6] {
    let waiting = READY.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |r| r.len() as u64);
    let c = COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed));
    [c[0], c[1], c[2], c[3], c[4], waiting]
}

/// `VEXPORT_PIPELINES_AHEAD_MOST` with `VEXPORT_PIPELINES_AHEAD_CAP` on: how many of the early list are made ahead
/// (1500 unless set; 0 is none). The early list is the title pipelines any earlier run drew with: 2,474 to 4,448 in
/// the sessions of 2026-11-29/30, and with them 4,800-5,000 host pipelines alive on the 32 GB test PC; what each
/// holds in the driver is not measured yet. Without the switch: no cap.
fn ahead_most() -> usize {
    if !crate::policy::on(crate::policy::Strategy::PipelinesAheadCap) {
        return usize::MAX;
    }
    ahead_most_of(std::env::var("VEXPORT_PIPELINES_AHEAD_MOST").ok().as_deref())
}

fn ahead_most_of(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(1500)
}

/// `VEXPORT_PIPELINES_AHEAD_LET_GO_S`: seconds after the pipelines were handed out at which those the title has not
/// created go (180 unless set; 30 to 3600).
fn let_go_secs(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(180u64).clamp(30, 3600)
}

/// With `VEXPORT_PIPELINES_AHEAD_LET_GO` on, on the ahead thread: waits the let-go time, then lets go every
/// pipeline made ahead that the title has not created and that a worker has finished with, and looks again every
/// 30 s for those still in the making, until none is left to let go. One known to take long
/// (`library::slow`) is kept unless `VEXPORT_PIPELINES_AHEAD_LET_GO_SLOW=1`: on NVIDIA such a pipeline is not in the
/// pipeline library, so making it again is a compile of seconds.
///
/// Safe to drop: a pipeline in [`READY`] has been given to nobody. [`ahead_or`] takes it out of the table under the
/// lock before the title gets it, only the title's pipelines are bound in lists, and a worker making it holds its
/// own reference. A title creation after this finds nothing ready and makes its pipeline as without the switch.
fn let_go() {
    if !crate::policy::on(crate::policy::Strategy::PipelinesAheadLetGo) {
        return;
    }
    let secs = let_go_secs(std::env::var("VEXPORT_PIPELINES_AHEAD_LET_GO_S").ok().as_deref());
    let slow_too = crate::switch::on("VEXPORT_PIPELINES_AHEAD_LET_GO_SLOW");
    std::thread::sleep(std::time::Duration::from_secs(secs));
    loop {
        let (gone, making) = {
            let mut ready = READY.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ready) = ready.as_mut() else { return };
            let mut gone = Vec::new();
            let mut making = 0usize;
            ready.retain(|key, p| {
                if !slow_too && super::library::slow(key) {
                    return true;
                }
                if !p.made_yet() {
                    making += 1;
                    return true;
                }
                gone.push(p.clone());
                false
            });
            (gone, making)
        };
        let n = gone.len() as u64;
        // The host pipelines are released here, outside the lock.
        drop(gone);
        if n > 0 {
            let all = COUNTS[4].fetch_add(n, Ordering::Relaxed) + n;
            tracing::info!(
                let_go = n,
                so_far = all,
                still_in_the_making = making,
                "pipelines made ahead that the title has not created let go (VEXPORT_PIPELINES_AHEAD_LET_GO)"
            );
        }
        if making == 0 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_secs(30));
    }
}

/// Every host pipeline the title holds, by key: a title pipeline created again
/// with the same key (shaders and graphics state) is given the one there is,
/// made or in the making, instead of a new one made again. Session
/// play-1130-121320: all 4,448 early pipelines made 3 s after the start, then
/// at the world's door 3,814 more creations went to the workers
/// (started_early 4,448 to 8,262) with only 2,048 to 4,095 of them given a
/// pipeline made ahead (`READY` hands each one out once), "SHADERS COMPILING:
/// 466 LEFT" on the screen and the window not responding. A key names the
/// shaders and the whole graphics state, as for the pipelines made ahead.
/// `VEXPORT_PIPELINE_SHARE=0` makes one for each creation, as before.
static BY_KEY: Mutex<Option<HashMap<String, Weak<Pending>>>> = Mutex::new(None);
/// Creations given a pipeline the title already had by its key.
static SHARED: AtomicU64 = AtomicU64::new(0);

fn share() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_PIPELINE_SHARE").is_none_or(|v| v != "0"))
}

/// The pipeline with the key `key` the title holds already, else `made()`
/// noted as the one with that key.
fn shared(key: &str, made: impl FnOnce() -> Arc<Pending>) -> Arc<Pending> {
    if !share() {
        return made();
    }
    let mut map = BY_KEY.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(there) = map.get(key).and_then(Weak::upgrade) {
        let n = SHARED.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            tracing::info!(so_far = n, "a pipeline created again with the same key: given the one made (VEXPORT_PIPELINE_SHARE)");
        }
        return there;
    }
    let made = made();
    // Keys of pipelines the title let go: dropped now and then.
    if map.len() >= 4096 && map.len().is_power_of_two() {
        map.retain(|_, w| w.strong_count() > 0);
    }
    map.insert(made.key().to_owned(), Arc::downgrade(&made));
    made
}

/// Begins, once: at the title's first pipeline creation.
pub(super) fn begin() {
    static BEGUN: OnceLock<()> = OnceLock::new();
    if !on() {
        return;
    }
    BEGUN.get_or_init(|| {
        let Some(dir) = super::library::folder() else { return };
        let keys = super::library::early_keys();
        if keys.is_empty() {
            return;
        }
        let _ = std::thread::Builder::new().name("vexport-pipelines-ahead".into()).spawn(move || {
            let began = std::time::Instant::now();
            let rebuilt = super::known::rebuild(&dir, &keys);
            let read_ms = began.elapsed().as_millis();
            let most = ahead_most();
            for (key, shaders, graphics) in rebuilt {
                // (`VEXPORT_PIPELINES_AHEAD_CAP`) In the book's order: the title's loading's first.
                if COUNTS[0].load(Ordering::Relaxed) as usize >= most {
                    COUNTS[3].fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if shaders.is_empty() {
                    continue;
                }
                let p = Arc::new(Pending::new(shaders, graphics));
                if p.key() != key {
                    COUNTS[2].fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                {
                    let created = CREATED.lock().unwrap_or_else(|e| e.into_inner());
                    if created.as_ref().is_some_and(|c| c.contains(&key)) {
                        continue;
                    }
                    let mut ready = READY.lock().unwrap_or_else(|e| e.into_inner());
                    ready.get_or_insert_with(HashMap::new).insert(key, p.clone());
                }
                super::make::early(&p);
                COUNTS[0].fetch_add(1, Ordering::Relaxed);
            }
            tracing::info!(
                listed = keys.len(),
                handed_to_the_workers = COUNTS[0].load(Ordering::Relaxed),
                not_matching_the_book = COUNTS[2].load(Ordering::Relaxed),
                left_out_past_the_cap = COUNTS[3].load(Ordering::Relaxed),
                read_ms,
                "pipelines made ahead of the title's creating them, from the book (VEXPORT_PIPELINES_AHEAD=1)"
            );
            let_go();
        });
    });
}

/// The title created the pipeline `p`: the one it holds already with its
/// key ([`BY_KEY`]), else the one made ahead with its key, if there is one,
/// else `p` itself.
pub(super) fn take(p: Pending) -> Arc<Pending> {
    let key = p.key().to_owned();
    shared(&key, || ahead_or(p))
}

fn ahead_or(p: Pending) -> Arc<Pending> {
    if !on() {
        return Arc::new(p);
    }
    let key = p.key().to_owned();
    let found = {
        let mut created = CREATED.lock().unwrap_or_else(|e| e.into_inner());
        created.get_or_insert_with(HashSet::new).insert(key.clone());
        READY.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|r| r.remove(&key))
    };
    match found {
        Some(ahead) => {
            let n = COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() {
                tracing::info!(
                    so_far = n,
                    "the title created a pipeline made ahead of it: given that one (VEXPORT_PIPELINES_AHEAD=1)"
                );
            }
            ahead
        }
        None => Arc::new(p),
    }
}

#[cfg(test)]
mod tests {
    use super::Pending;
    use std::sync::Arc;

    /// A pipeline created twice with the same shaders is one host pipeline;
    /// once the title let go of it, a new creation makes a new one.
    #[test]
    fn the_same_pipeline_created_again_is_the_one_made() {
        let bytes: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        let make = || Pending::new(vec![super::super::shader("compute", &bytes)], None);
        let first = super::take(make());
        let again = super::take(make());
        assert!(Arc::ptr_eq(&first, &again));
        let other: Vec<u8> = (0..300u32).map(|i| (i * 17 + 1) as u8).collect();
        let third = super::take(Pending::new(vec![super::super::shader("compute", &other)], None));
        assert!(!Arc::ptr_eq(&first, &third));
        drop((first, again));
        let anew = super::take(make());
        assert_eq!(Arc::strong_count(&anew), 1, "a new one: the first was let go");
    }

    /// (`VEXPORT_PIPELINES_AHEAD_CAP`, `VEXPORT_PIPELINES_AHEAD_LET_GO`) Their numbers, unset and set.
    #[test]
    fn the_ahead_bounds_are_read_within_their_limits() {
        assert_eq!(super::ahead_most_of(None), 1500);
        assert_eq!(super::ahead_most_of(Some(" 800 ")), 800);
        assert_eq!(super::ahead_most_of(Some("0")), 0);
        assert_eq!(super::let_go_secs(None), 180);
        assert_eq!(super::let_go_secs(Some("5")), 30);
        assert_eq!(super::let_go_secs(Some("100000")), 3600);
    }

    /// A compute pipeline written down as the book writes it is rebuilt with
    /// the key the title's creation of it has; one not asked for is not.
    #[test]
    fn a_pipeline_in_the_book_comes_back_with_its_key() {
        let dir = std::env::temp_dir().join(format!("vexport-ahead-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bytes: Vec<u8> = (0..300u32).map(|i| (i * 7) as u8).collect();
        let shader = super::super::shader("compute", &bytes);
        let key = Pending::new(vec![shader], None).key().to_owned();
        let hash = *blake3::hash(&bytes).as_bytes();
        // The shaders' file: stage, hash, length, container.
        let mut shaders = vec![5u8];
        shaders.extend(hash);
        shaders.extend((bytes.len() as u32).to_le_bytes());
        shaders.extend(&bytes);
        std::fs::write(dir.join("known-shaders.bin"), shaders).unwrap();
        // The pipelines' file: length, then key, count, stage and hash, no graphics state.
        let id: Vec<u8> = (0..16).map(|i| u8::from_str_radix(&key[2 * i..2 * i + 2], 16).unwrap()).collect();
        let mut entry = id;
        entry.extend([1u8, 5]);
        entry.extend(hash);
        entry.push(0);
        let mut pipelines = (entry.len() as u32).to_le_bytes().to_vec();
        pipelines.extend(entry);
        std::fs::write(dir.join("known-pipelines.bin"), pipelines).unwrap();

        let rebuilt = super::super::known::rebuild(&dir, &[key.clone()].into_iter().collect());
        assert_eq!(rebuilt.len(), 1);
        let (written, shaders, graphics) = rebuilt.into_iter().next().unwrap();
        assert_eq!(written, key);
        assert_eq!(Pending::new(shaders, graphics).key(), key, "the title's key for it");
        assert!(super::super::known::rebuild(&dir, &["0".repeat(32)].into_iter().collect()).is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }
}
