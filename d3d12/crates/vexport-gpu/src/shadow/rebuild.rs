//! What `crate::residency::drop` (`VEXPORT_DROP_REBUILDABLE`) asks of the windows of title memory outside buffers:
//! which could go now and be made again from title memory, letting chosen ones go, and the card sides of windows
//! for their residency priority. Kept apart from `shadow.rs` (a child module sees the table's private parts), so
//! that file changes by a line or two only.
//!
//! A window counts as one that can be made again when the usual sweep ([`super::let_go_idle`]) could let it go
//! but for its idle time: only the table holds it (no list not yet reset, no pass over the heap, no submission
//! comparing it), only it holds its buffer (no descriptor slot views it), and nothing asked for it for the least
//! time given and 4 frames. On top of that sweep's rules: no shader was ever declared to write it (with
//! `VEXPORT_WC_NO_BACK` and the GPU read-only rules what shaders wrote need not be in title memory), none of its
//! ranges waits for a copy-back, and it is a copy at all (not in place over title memory, not placed over a
//! larger window's memory, not a window in card memory the CPU maps: none of those holds the PC's memory).

use super::{Arc, LET_GO, Ordering, Shadow, held_by_table_alone, loose_taking, names_of};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The frames a window must have gone unasked, as in [`super::let_go_idle`].
const IDLE_FRAMES: u64 = 4;

/// A window that could go now: its key in the table, when it was last asked for (`crate::host::moment`), and the
/// bytes it holds.
pub(crate) struct Window {
    pub(crate) key: (u64, u64),
    pub(crate) used: u64,
    pub(crate) bytes: u64,
}

/// Whether `s` holds memory of its own that title memory can fill again (see the module's comment), leaving out
/// the holders and the idle time.
fn copy_of_its_own(s: &Shadow) -> bool {
    s.window && s.place.is_none() && s.alias.is_none() && !s.mapped && !s.ro_bar
}

fn idle_enough(s: &Arc<Shadow>, names: &std::collections::HashMap<usize, usize>, idle_ms: u64) -> bool {
    copy_of_its_own(s)
        && !s.written.load(Ordering::Relaxed)
        && !s.has_pending.load(Ordering::Acquire)
        && held_by_table_alone(s, names)
        && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
        && crate::host::references(&s.buffer) == 1
}

/// The windows that could go now, idle for `idle_ms` and 4 frames; and the bytes of the windows that would be idle
/// enough but that shaders were declared to write, which are kept (for the line).
pub(crate) fn candidates(idle_ms: u64) -> (Vec<Window>, u64) {
    let map = loose_taking();
    let names = names_of(&map.shared);
    let mut out = Vec::new();
    let mut written = 0u64;
    for (key, s) in map.iter() {
        if idle_enough(s, &names, idle_ms) {
            out.push(Window { key: *key, used: s.used.load(Ordering::Relaxed), bytes: s.len });
        } else if copy_of_its_own(s)
            && s.written.load(Ordering::Relaxed)
            && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
        {
            written += s.len;
        }
    }
    (out, written)
}

/// Lets go of the windows of `keys` that still could go (looked at again under the table's lock: one asked for
/// since [`candidates`] stays), as the sweep does: the next read of that memory makes a new copy and fills it from
/// title memory. Returns the (start, bytes) of those that went.
pub(crate) fn let_go(keys: &[(u64, u64)], idle_ms: u64) -> Vec<(u64, u64)> {
    let gone: Vec<Arc<Shadow>> = {
        let mut map = loose_taking();
        let names = names_of(&map.shared);
        let mut gone = Vec::new();
        for key in keys {
            if map.get(key).is_some_and(|s| idle_enough(s, &names, idle_ms))
                && let Some(s) = map.remove(key)
            {
                gone.push(s);
            }
        }
        if !gone.is_empty() && !names.is_empty() {
            let went: std::collections::HashSet<usize> = gone.iter().map(|s| Arc::as_ptr(s) as usize).collect();
            map.shared.retain(|_, s| !went.contains(&(Arc::as_ptr(s) as usize)));
        }
        gone
    };
    let mut out = Vec::with_capacity(gone.len());
    for shadow in gone {
        out.push((shadow.start, shadow.len));
        // Counted with the windows the sweep lets go: the memory line's rates take them from there.
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // After the bury lag, as the sweep's.
        crate::host::retire(shadow);
    }
    out
}

/// The card sides of windows alive (windows with a side in the card's memory, `super::CARDED`): the buffer shaders
/// see, a number no other copy had, when it was last asked for, and its bytes. Title buffers' copies are left out:
/// their `used` is not kept up to date by their asks, so whether they are idle is not known.
pub(crate) fn card_windows() -> Vec<(ID3D12Resource, u64, u64, u64)> {
    let carded = super::CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded
        .values()
        .filter_map(std::sync::Weak::upgrade)
        .filter(|s| s.window && s.card.is_some())
        .map(|s| (s.buffer.clone(), s.id, s.used.load(Ordering::Relaxed), s.len))
        .collect()
}
