# How textures load and stream

What the runtime does with the game's textures, in the order a texture goes through it, and where each part is.
Written on 2026-11-30, when the texture pass and the queue of texture slots were moved into files of their own;
the reasons and measurements are in each file's header and at each switch.

## What the game does

The game keeps its textures in its own streaming memory and decides by itself which are there. It describes every
level of a texture and places the whole chain at an address, but holds only some levels at a time: the smallest
first. It shows a texture to its shaders by writing a view of it into a slot of its view heap, and the shaders pick
slots by an index they compute. So the runtime cannot know which textures a frame will sample: it keeps every slot
of the heap right.

## The path of one texture

1. **A slot is due.** `crates/vexport-gpu/src/descriptor/host/texture_slots.rs` (`impl HostHeap`) keeps, for each
   host heap, which slots the texture pass has to look at and why: the game wrote the slot, memory was mapped,
   unmapped or written under the texture it shows, a look again some frames after an upload, or it waits (for room
   on the card, for its memory to be mapped).
2. **The pass serves it.** `crates/vexport-gpu/src/draw/textures.rs` (`State::heap_textures`), once a frame, within
   a budget of bytes and time: is the texture's memory mapped, has it changed since its upload, does the card have
   room. Before a decoration bake the same pass runs at once (`early_textures`).
3. **Its host copy is made** if it has none (`resource.rs`), in a block of the card's memory (`pool.rs`).
4. **Its bytes are staged and uploaded** (`texture.rs`): title memory is read and detiled from the console's layout
   (`vexport-formats`) into a staging buffer, and a list copies it into the host copy. Textures a submission reads
   through tables are brought up to date on several threads at once (`host.rs`, `VEXPORT_WIDE_TEXTURES`). A texture
   no list has used yet may go up on a queue of its own (`texture/ahead.rs`).
5. **The slot shows it**: at once, or once the submission with the upload has run (`VEXPORT_SHOW_AFTER`), until when
   the slot goes on showing what it showed (`texture_slots.rs`, the flips).
6. **It is looked at again** after its upload (`draw.rs`, `RECHECK_FRAMES`, `VEXPORT_PAINTED_EVERY`,
   `VEXPORT_HEAP_RECHECK_EVERY`): the game may fill a texture's memory after it wrote the view.
7. **It is let go** when no slot shows it and nothing asked for it for a while, or when the card needs room
   (`resource.rs`, `let_go_idle`); with `VEXPORT_TEXTURE_FAVOR_REUSED` (the launcher's) a texture that was let go
   and made again goes later than others.

Textures the host renders to or writes (targets, depth, unordered access) do not go through this.

## What it costs (one PC, an RTX 5070 Ti, 2026-11-30)

- 41 frame lines in the world (session play-1130-003832): 1.7 ms of a 51.7 ms frame on the thread that sets the
  frame rate, 46 MB of texture bytes a frame; 3.1 ms a frame over all threads. Copies of the game's other memory
  took 18 to 23 ms of the same frames: that, not textures, sets the frame rate.
- 289,796 host copies let go and 49,688 made again (3.9 GB sent up again) in one run (play-1130-001505).
- On the card: 4.8 GB of texture blocks, 4.1 GB of textures in them.

## Where to change what

| To change | Look in |
|---|---|
| Which slots are due, and when a slot shows a new texture | `descriptor/host/texture_slots.rs` |
| What the pass does with a due slot, its budget | `draw/textures.rs` |
| When a texture is looked at again after its upload | `draw.rs` (`recheck_frames` and the switches beside it) |
| A texture's host copy: when it is made, let go, which go first | `resource.rs` |
| Reading, detiling, staging, the upload itself | `texture.rs`, `texture/ahead.rs` |
| Blocks of the card's memory for textures | `pool.rs` |
