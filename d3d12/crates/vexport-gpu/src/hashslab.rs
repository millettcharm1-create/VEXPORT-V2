//! The hashes of copies in the card's memory, cut from a few large buffers (`VEXPORT_HASH_SLAB`, off unless set).
//!
//! Each copy in the card's memory (`crate::shadow::cards`) keeps 16 bytes of hash per 64 KiB piece (`before`) and,
//! with the 4 KiB compare, per 4 KiB page (`fine`): a few hundred bytes to a few KiB. Each was a committed buffer of
//! its own (`Host::uav_buffer`): 64 KiB of the card at least, a `MakeResident` and a wait on a queue of its own until
//! the card had it (`crate::host::mapped`), on the submitting thread, in `Host::card_before`. In session
//! play-1204-105213 (Series X, 1440p, RTX 5070 Ti) the part of the frame that makes them, "hashes of copies declared
//! the first time", was 6.0 to 6.3 ms a frame of a 58 ms world frame.
//!
//! Here a piece is cut from a slab of [`SLAB`] bytes made once (one creation, one residency wait), in classes of
//! powers of two from 256 bytes; a hash buffer above [`LARGEST`] is still a buffer of its own. Only GPU addresses
//! of the hashes are ever used (root unordered-access views, global unordered-access barriers), so a piece is as good
//! as a buffer. A piece let go comes back to its class through `crate::host::retire`, after every submission begun by
//! then has run. A piece handed out again holds old bytes: the hashes are always hashed whole before they are read
//! (`card_before`'s `whole`), as for a new buffer.
//!
//! Slabs are never given back: what they hold is the most hashes ever alive at once, rounded to powers of two.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The bytes of a slab.
pub(crate) const SLAB: u64 = 8 << 20;
/// The smallest piece: its class 0.
const SMALLEST_SHIFT: u32 = 8;
/// The largest piece cut from a slab; one above is a buffer of its own.
pub(crate) const LARGEST: u64 = 1 << 20;
const CLASSES: usize = (LARGEST.trailing_zeros() - SMALLEST_SHIFT + 1) as usize;

/// Whether hashes are cut from slabs (`VEXPORT_HASH_SLAB=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VEXPORT_HASH_SLAB").is_some_and(|v| v == "1"))
}

/// The class of a piece of `bytes`, `None` above [`LARGEST`].
pub(crate) fn class_of(bytes: u64) -> Option<usize> {
    if bytes > LARGEST {
        return None;
    }
    let size = bytes.max(1 << SMALLEST_SHIFT).next_power_of_two();
    Some((size.trailing_zeros() - SMALLEST_SHIFT) as usize)
}

/// The bytes of a piece of class `class`.
pub(crate) const fn class_bytes(class: usize) -> u64 {
    1 << (class as u32 + SMALLEST_SHIFT)
}

/// The hashes of a copy: a piece of a slab, or a buffer of its own.
pub(crate) struct Hashes {
    buffer: ID3D12Resource,
    offset: u64,
    /// The slab and class, of a piece.
    piece: Option<(usize, usize)>,
}

impl Hashes {
    /// A buffer of its own.
    pub(crate) fn own(buffer: ID3D12Resource) -> Hashes {
        Hashes { buffer, offset: 0, piece: None }
    }

    /// Where the hashes start, for the card.
    pub(crate) fn va(&self) -> u64 {
        // SAFETY: a live buffer.
        unsafe { self.buffer.GetGPUVirtualAddress() + self.offset }
    }
}

impl Drop for Hashes {
    fn drop(&mut self) {
        if let Some((slab, class)) = self.piece {
            crate::host::retire(Back { slab, class, offset: self.offset });
        }
    }
}

/// A piece on its way back: back in its class when dropped (by `crate::host::retire`, once the card is done with it).
struct Back {
    slab: usize,
    class: usize,
    offset: u64,
}

impl Drop for Back {
    fn drop(&mut self) {
        let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        slabs.free[self.class].push((self.slab, self.offset));
        slabs.held -= class_bytes(self.class);
    }
}

struct Slabs {
    buffers: Vec<ID3D12Resource>,
    /// Where the next piece is cut in the last slab.
    cursor: u64,
    /// Pieces let go, by class: (slab, offset).
    free: [Vec<(usize, u64)>; CLASSES],
    /// Bytes of pieces handed out and not back.
    held: u64,
}

static SLABS: Mutex<Slabs> = Mutex::new(Slabs { buffers: Vec::new(), cursor: SLAB, free: [const { Vec::new() }; CLASSES], held: 0 });

/// Where a piece of `class` goes, given the slabs there are, the cursor in the last and the free pieces: `Ok((slab,
/// offset, cursor after))`, or `Err(())` when a new slab is needed (then cut at 0 of it).
fn place(slabs: usize, cursor: u64, free: &mut Vec<(usize, u64)>, class: usize) -> Result<(usize, u64, u64), ()> {
    if let Some((slab, offset)) = free.pop() {
        return Ok((slab, offset, cursor));
    }
    let bytes = class_bytes(class);
    let at = cursor.next_multiple_of(bytes);
    if slabs == 0 || at + bytes > SLAB {
        return Err(());
    }
    Ok((slabs - 1, at, at + bytes))
}

/// Hashes of `bytes`: a piece of a slab with [`on`] (a new slab made with `make` when needed), else or above
/// [`LARGEST`] a buffer of its own made with `make`.
pub(crate) fn take(bytes: u64, make: impl Fn(u64) -> Option<ID3D12Resource>) -> Option<Hashes> {
    let class = on().then(|| class_of(bytes)).flatten();
    let Some(class) = class else {
        return make(bytes).map(Hashes::own);
    };
    let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    let s = &mut *slabs;
    let (slab, offset, cursor) = match place(s.buffers.len(), s.cursor, &mut s.free[class], class) {
        Ok(p) => p,
        Err(()) => {
            // (Made under the lock: one slab, not one per thread that found none, and it is rare.)
            let Some(buffer) = make(SLAB) else {
                drop(slabs);
                return make(bytes).map(Hashes::own);
            };
            s.buffers.push(buffer);
            tracing::info!(slabs = s.buffers.len(), mb = s.buffers.len() as u64 * SLAB >> 20, "hashes of copies in the card's memory: a slab made (VEXPORT_HASH_SLAB)");
            (s.buffers.len() - 1, 0, class_bytes(class))
        }
    };
    s.cursor = cursor;
    s.held += class_bytes(class);
    Some(Hashes { buffer: s.buffers[slab].clone(), offset, piece: Some((slab, class)) })
}

/// Slabs made and bytes of pieces held (diagnostics).
pub(crate) fn census() -> (usize, u64) {
    let slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    (slabs.buffers.len(), slabs.held)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_powers_of_two_from_256_bytes() {
        assert_eq!(class_of(1), Some(0));
        assert_eq!(class_of(256), Some(0));
        assert_eq!(class_of(257), Some(1));
        assert_eq!(class_bytes(class_of(288).unwrap()), 512);
        assert_eq!(class_bytes(class_of(LARGEST).unwrap()), LARGEST);
        assert_eq!(class_of(LARGEST + 1), None);
        assert_eq!(class_of(LARGEST).unwrap(), CLASSES - 1);
    }

    #[test]
    fn pieces_are_aligned_to_their_size_and_stay_in_the_slab() {
        let mut free = Vec::new();
        assert_eq!(place(0, SLAB, &mut free, 0), Err(()));
        // A small piece, then a larger one aligned past it.
        let (slab, at, cursor) = place(1, 256, &mut free, 0).unwrap();
        assert_eq!((slab, at, cursor), (0, 256, 512));
        let (_, at, cursor) = place(1, cursor, &mut free, 2).unwrap();
        assert_eq!((at, cursor), (1024, 2048));
        // The end of the slab: a new one is needed.
        assert_eq!(place(1, SLAB - 256, &mut free, 1), Err(()));
        // A piece let go is taken first, whatever the cursor.
        free.push((0, 4096));
        assert_eq!(place(1, SLAB, &mut free, 2), Ok((0, 4096, SLAB)));
    }
}
