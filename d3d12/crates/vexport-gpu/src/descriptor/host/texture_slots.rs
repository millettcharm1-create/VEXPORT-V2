//! The queue of texture slots of a host heap (`impl HostHeap`): which slots
//! of the title's view heap are due for the texture pass and why (written
//! anew, memory mapped, unmapped or written under them, a look again after
//! an upload, waiting for room or for their memory), what a slot was made
//! from, and when a slot begins to show a new texture: at once, or after
//! the submission that uploads it has run (`texture_slot_show_after`, the
//! flips).
//!
//! The pass that works through it is `draw/textures.rs`. Moved out of
//! `descriptor/host.rs` as it was (2026-11-30).

use super::*;

impl HostHeap {
    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        (if max == 0 { Vec::new() } else { textures.due(frame, max) }, textures.census(frame))
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self.textures.lock().unwrap_or_else(|e| e.into_inner()).writes;
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        let cursor = if crate::toggled!("VEXPORT_REMAP_HISTORY") {
            *self.remap_cursor.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            *REMAP_SHARED_CURSOR.lock().unwrap_or_else(|e| e.into_inner())
        };
        let remapped = REMAPPED.lock().unwrap_or_else(|e| e.into_inner()).latest != cursor;
        (writes, remapped || noted(&PAGE_WRITTEN) || noted(&BAKE_PAGE_WRITTEN))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).hold(index, write, due);
    }

    /// Slot `index`, refused a new host texture for lack of room on the card,
    /// shows the neutral grey ([`neutral_for`]: 1x1, no card memory) while it
    /// waits with nothing made, instead of the null view [`HostHeap::mirror`]
    /// left there ("null, waits"), which reads as black for the four seconds
    /// it is held back and for as long after as the card stays full. A slot
    /// that still shows an earlier copy keeps it, and one made from a record
    /// is left as it is. A view that is no 2D texture's stays null.
    ///
    /// `VEXPORT_HELD_GREY=1`; off by default (unset or `0`: null, as before).
    /// From voidopcode/vilocity b81a5dc and 7aceabd (voidopcode, GPL-3.0),
    /// where it is on: black faces and black streaks on the sun's glint at
    /// 1440p with the card full were the reason, and its two runs with the
    /// card held full showed neither the black nor the grey, so its effect
    /// is not measured there either.
    pub(crate) fn texture_slot_grey(&self, index: u32, handle: u64) {
        if !held_grey() || index >= self.count {
            return;
        }
        let Some(view) = crate::descriptor::view(handle) else {
            return;
        };
        let _made = self.made.lock(index);
        if self.made.get(index).unwrap_or(0) != 0 || self.kept_in(index).is_some() {
            return;
        }
        // (As `show_later` puts it there.)
        let kept = neutral_for(&view, self.at(index));
        self.put(index);
        self.clear_twin(index);
        if kept.is_some() {
            static SHOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n == 1 || n.is_multiple_of(500) {
                tracing::info!(so_far = n, slot = index, "a texture held back on a full card shows the neutral grey");
            }
        }
        self.keep(index, kept);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).room(frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// Each view heap has its own cursor into the ranges (fxceless/victory-fork
    /// 42be495); a heap that fell behind the retained ones rescans its slots.
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        self.texture_slots_page_written(frame);
        self.refresh_remapped(&REMAPPED, frame)
    }

    /// [`HostHeap::texture_slots_remapped`] on `history`: what was recorded
    /// after this heap's cursor (after the one all heaps share with
    /// `VEXPORT_REMAP_HISTORY=0`), or every placed slot if that was evicted.
    pub(super) fn refresh_remapped(&self, history: &Mutex<RemapQueue>, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let shared = !crate::toggled!("VEXPORT_REMAP_HISTORY");
        let mut own = self.remap_cursor.lock().unwrap_or_else(|e| e.into_inner());
        let mut common = shared.then(|| REMAP_SHARED_CURSOR.lock().unwrap_or_else(|e| e.into_inner()));
        let cursor: &mut u64 = match common.as_deref_mut() {
            Some(c) => c,
            None => &mut own,
        };
        let (latest, ranges) = {
            let mut remapped = history.lock().unwrap_or_else(|e| e.into_inner());
            if remapped.latest == *cursor {
                return 0;
            }
            (remapped.latest, remapped.snapshot(*cursor))
        };
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            match ranges {
                Some(mut ranges) => {
                    join(&mut ranges);
                    ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
                }
                None => placed.by_slot.keys().copied().collect(),
            }
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        *cursor = latest;
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VEXPORT_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    pub(super) fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let due = crate::watch::page_writes() & 2 != 0;
        let made_due = self.slots_written_under(&ranges, frame, due)[2];
        if !due {
            let mut kept = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            kept.extend(ranges);
            if kept.len() > 256 {
                join(&mut kept);
                const MOST: usize = 1 << 14;
                if kept.len() > MOST {
                    let drop_n = kept.len() - MOST;
                    kept.drain(..drop_n);
                }
            }
        }
        made_due
    }

    /// Wakes uploaded placed-texture slots touched by recent physical-page
    /// writes (DirectStorage completions) immediately (`due = frame`) right
    /// before a one-shot ped/decoration bake draw.
    pub(crate) fn texture_slots_bake_written(&self, frame: u64) -> usize {
        let mut ranges = std::mem::take(&mut *BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        if slots.is_empty() {
            return 0;
        }
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        for &slot in &slots {
            textures.changed(slot, frame, frame);
        }
        slots.len()
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    pub(super) fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key) && self.kept_in(index).is_some()
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.at(slot)) {
                self.put(slot);
                self.keep(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VEXPORT_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VEXPORT_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64, key: u64) {
        self.flip(list, index, handle, key, None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64, key: u64) {
        if self.show_later(index, handle, key) {
            self.flip(list, index, handle, key, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture of record `key` is shown.
    /// False: it shows it, there is none, or the title has written another
    /// record to `handle` since `key` was read.
    pub(super) fn show_later(&self, index: u32, handle: u64, key: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key || record_key(handle) != key {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| match kin(&old, &view) {
                Kin::Same => true,
                kin => kin.kept(keep_shown()),
            });
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.keep(index, kept);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64, key: u64) {
        if !self.show_later(index, handle, key) {
            return;
        }
        let heap = std::ptr::from_ref(self) as usize;
        let late = Some(crate::frame::current());
        job.then(move || {
            let flip = Flip { after: 0, heap, index, handle, key, late };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && !crate::texture::BAKING.get()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some((view, key)) = self.prepare_texture_slot(index, handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(crate::pool::fresh)
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle, key);
        }
        self.mirror(index, handle, true);
    }

    pub(super) fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, key: u64, late: Option<u64>) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let heap = std::ptr::from_ref(self) as usize;
        let id = NEXT_PENDING_FLIP.fetch_add(1, Relaxed);
        let origin = (std::ptr::from_ref(list) as usize, list.epoch());
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id,
                origin,
                flip: Flip { after: 0, heap, index, handle, key, late },
            });
            PENDING_LIST_COUNT.store(pending.len(), Release);
        }
        struct PendingGuard(u64);
        impl PendingGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for PendingGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let guard = PendingGuard(id);
        list.defer_host(move || {
            // Call a `&self` method so Rust 2021+ moves the whole `guard`
            // into this closure rather than copying `guard.0` and dropping
            // `guard` immediately at the end of `flip()`.
            let Some(mut flip) = take_pending_list_flip(guard.id()) else {
                return;
            };
            flip.after = crate::host::submissions().0;
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Whether any deferred slot flip or view remake for this heap requires
    /// settling in-flight GPU submissions before exposing real textures to a
    /// one-shot decoration bake draw.
    pub(crate) fn needs_gpu_settle_for_bake(&self) -> bool {
        let own = std::ptr::from_ref(self) as usize;
        let finished = crate::host::submissions().1;
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if pending.iter().any(|p| p.flip.heap == own) {
                return true;
            }
        }
        {
            let flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.iter().any(|f| f.heap == own && f.after > finished) {
                return true;
            }
        }
        let after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
        after.iter().any(|&(at, _)| at > finished)
    }

    /// Drains deferred flips still sitting in unsubmitted command lists for
    /// this heap so a decoration bake can mirror them out of `neutral()`.
    /// Entries that cannot be promoted yet (unmapped memory or deferred
    /// staging) must be returned via [`HostHeap::restore_pending_list_flip`].
    pub(crate) fn take_pending_list_flips(&self) -> Vec<PendingListFlip> {
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let own = std::ptr::from_ref(self) as usize;
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest): (Vec<PendingListFlip>, Vec<PendingListFlip>) =
            pending.drain(..).partition(|p| p.flip.heap == own);
        *pending = rest;
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        mine
    }

    /// Re-queues an unpromoted deferred flip drained by
    /// [`HostHeap::take_pending_list_flips`] so its originating command list
    /// still flips it out of `neutral()` once submitted.
    pub(crate) fn restore_pending_list_flip(&self, item: PendingListFlip) {
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(item);
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }

    /// Whether title descriptor slot `handle` still holds record `key`.
    pub(crate) fn slot_still_at(&self, handle: u64, key: u64) -> bool {
        key != 0 && record_key(handle) == key
    }

    /// The view of the record at `handle` and its key, read once and without
    /// touching what slot `index` shows. The upload of that view and what
    /// shows it later ([`HostHeap::publish_uploaded_slot`], the flips) all
    /// refer to this key, so a record the title writes to the slot meanwhile
    /// is never shown on the strength of the replaced record's upload.
    pub(crate) fn prepare_texture_slot(&self, index: u32, handle: u64) -> Option<(View, u64)> {
        if index >= self.count {
            return None;
        }
        let key = record_key(handle);
        let view = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten()?;
        Some((view, key))
    }

    /// Exposes the real host descriptor for slot `index` after its synchronous
    /// bake upload has completed on the GPU, updating `Spans`/stride tracking
    /// without re-queuing the slot in `TextureQueue`.
    pub(crate) fn publish_uploaded_slot(&self, index: u32, handle: u64, key: u64) -> bool {
        if index >= self.count || key == 0 {
            return false;
        }
        let (published, stale) = {
            let _made = self.made.lock(index);
            if self.made.get(index) == Some(key) {
                return false;
            }
            if record_key(handle) != key {
                return false;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                return false;
            };
            let stale = self.note_buffer(index, Some(&view), true);
            if let Some(kept) = make(&view, self.at(index)) {
                self.put(index);
                self.quick_is(index, 0);
                self.clear_twin(index);
                self.made.set(index, key);
                self.keep(index, kept);
                (true, stale)
            } else {
                (false, stale)
            }
        };
        self.unmake_stale(index, stale);
        published
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        {
            let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for f in &ready {
                    pending.remove(&(f.heap, f.index, f.key));
                }
            }
        }
        let mut flipped = 0;
        let mut late_flipped = 0;
        for f in ready {
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                continue;
            };
            // Its memory went meanwhile: the texture pass finds that.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    continue;
                }
            }
            if let Some(kept) = make(&view, self.at(f.index)) {
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.keep(f.index, kept);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                if let Some(since) = f.late {
                    late_flipped += 1;
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VEXPORT_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            }
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped + late_flipped
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() {
            away.remove(&index);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. Under its lock ([`Made`]).
    pub(super) fn unmake(&self, index: u32) {
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.at(index)),
            None => null_view(self.at(index)),
        }
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    pub(super) fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    pub(super) fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                // Not in the queue: nothing to take out.
                if self.queued(index) == Some(false) {
                    queue_spared(1);
                    return;
                }
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.take_out(index) {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        }
    }
}
