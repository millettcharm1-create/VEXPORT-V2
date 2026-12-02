//! What `crate::residency::drop` (`VEXPORT_DROP_REBUILDABLE`) asks of the staging buffers of textures: which could
//! go now, and letting chosen ones go. A staging buffer is a cache only: the texture on the card stays, and the next
//! list that samples it makes a staging buffer anew from title memory, detiles and uploads once more (as after the
//! usual sweep, [`super::let_go_idle`], whose rules these are but for the idle time). Kept apart from `texture.rs`
//! (a child module sees its private parts), so that file changes by a line or two only.

use super::{Arc, LET_GO, STAGING, note_leaving};

/// The frames a staging buffer must have gone unused, as in [`super::let_go_idle`].
const IDLE_FRAMES: u64 = 4;

/// A staging buffer that could go now: its texture, when a list last recorded a use of it
/// (`crate::host::moment`), and its bytes.
pub(crate) struct Staged {
    pub(crate) texture: usize,
    pub(crate) used: u64,
    pub(crate) bytes: u64,
}

fn idle_enough(s: &Arc<super::Staging>, idle_ms: u64) -> bool {
    // A list that recorded an upload or a check holds it until it is reset: one only the table holds is named by
    // no list, recorded or running.
    Arc::strong_count(s) == 1
        && crate::host::long_ago(s.used.load(std::sync::atomic::Ordering::Relaxed), idle_ms, IDLE_FRAMES)
}

/// The staging buffers that could go now, unused for `idle_ms` and 4 frames.
pub(crate) fn candidates(idle_ms: u64) -> Vec<Staged> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_ref() else { return Vec::new() };
    map.iter()
        .filter(|(_, s)| idle_enough(s, idle_ms))
        .map(|(&texture, s)| Staged { texture, used: s.used.load(std::sync::atomic::Ordering::Relaxed), bytes: s.bytes })
        .collect()
}

/// Lets go of the staging buffers of `textures` that still could go (looked at again under the table's lock).
/// Returns the textures whose staging went, with its bytes.
pub(crate) fn let_go(textures: &[usize], idle_ms: u64) -> Vec<(usize, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_mut() else { return Vec::new() };
    let mut out = Vec::new();
    for &texture in textures {
        if map.get(&texture).is_some_and(|s| idle_enough(s, idle_ms))
            && let Some(s) = map.remove(&texture)
        {
            note_leaving(texture, &s);
            // Counted with those the sweep lets go: the memory line's rates take them from there.
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(s.bytes, Relaxed);
            out.push((texture, s.bytes));
        }
    }
    out
}
