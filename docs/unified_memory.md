# Unified memory: what the console has, what a PC has, and how Vexport bridges them

Written 2026-12-01. Sources are listed at the end; measurements are from this repository's own runs (session
names in `play-MMDD-HHMMSS` form, Series X profile, RTX 5070 Ti, 32 GB, unless said otherwise).

## What "unified memory" means on the console

The Xbox Series X has one pool of memory, 16 GB of GDDR6 on a 320-bit bus, that the CPU and the GPU both reach
through the same addresses. It is not uniform in speed: 10 GB are reached at 560 GB/s and 6 GB at 336 GB/s,
because the board mixes GDDR6 chips of two densities. The system keeps part of the slower 6 GB; a title gets
13.5 GB (10 + 3.5). Series S titles get about 8 GB.

What makes it "unified" is not the speed but that there is one copy of every byte. A buffer the CPU fills is the
buffer the GPU draws from; a result a shader writes is the memory the CPU reads next. Nothing is copied between
the two processors, and nothing has to be told that something changed.

The console still lets a title say how each block will be used, when it asks for it (`XMemVirtualAlloc`): the
CPU's caching (cached, uncached, write-combined) and the GPU's access (none, read-only, read-write). That is the
console's own classification of its one memory, and `crate::memclass` keeps it for every block (see
[`memclass.rs`](../d3d12/crates/vexport-gpu/src/memclass.rs)).

## What a PC has instead

A PC with a discrete card has two memories joined by PCIe:

| | Where | Fast for | Slow for |
|---|---|---|---|
| System RAM (DDR5) | on the motherboard | the CPU (cached) | the GPU: every read crosses PCIe (~25-32 GB/s each way on 4.0 x16) |
| VRAM (GDDR7 on an RTX 5070 Ti) | on the card | the GPU (~900 GB/s) | the CPU: reads are uncached, one bus round trip each |

D3D12 exposes the PC's memories as heaps:

- `DEFAULT`: VRAM, GPU only.
- `UPLOAD` / `READBACK`: system RAM the CPU maps (write-combined / cached), for transfers.
- `CUSTOM` with memory pool L0: system RAM the GPU reads and writes over the bus.
- `GPU_UPLOAD` (Agility SDK 1.710+, `D3D12_FEATURE_D3D12_OPTIONS16::GPUUploadHeapSupported`): VRAM the CPU maps
  and writes directly. Needs Resizable BAR (the whole VRAM visible to the CPU). It is uncached for the CPU: write
  only, never read.

An integrated GPU (`D3D12_FEATURE_ARCHITECTURE1::UMA`) does have one memory, like the console; with
`CacheCoherentUMA` the CPU's caches see the GPU's writes too. Vexport asks this once (`crate::placement`) and
skips card-side copies there. On a discrete card there is no switch that makes the two memories one.

## Why "real" unified memory cannot be built on a discrete card

1. **Title memory in system RAM, read by the GPU in place.** Possible (`OpenExistingHeapFromAddress`, renderer
   ports 1 and 5, `-InPlaceHeap`), but the GPU then reads over PCIe. Measured: 6.4 fps against 20.4 with copies
   (2026-11-30, `docs/findings.md`).
2. **Title memory in VRAM through the BAR.** The CPU writes it well, but reads it one bus round trip at a time.
   The title's CPU reads most of its memory (everything but the write-combined class), so this is far slower
   than the copies. And D3D12 cannot place a heap at an address of the title's choosing: title memory is built
   from reserved placeholders and shared sections at constrained addresses (32-bit for some heaps, several views
   of one page), see `vexport-hle` `xmem.rs`.
3. **Fault-driven page migration (CUDA-style unified memory).** NVIDIA's own unified memory moves pages between
   the two memories on a fault. It is a compute feature, not reachable from D3D12, and its cost per far fault is a
   page-table walk plus a PCIe transfer; under pressure it thrashes.

So every PC runtime for a unified-memory console keeps copies and syncs them. The differences between them are
how little they copy and how cheaply they notice what changed.

## How others do it

- **shadPS4 (PS4).** A GPU-side mirror of the guest address space; CPU writes found by write protection with a
  4 KiB bit tracker, re-synced on demand when a buffer is bound; each page owned by one buffer at a time (no
  overlaps). A later direction maps GPU memory at the guest's own address with `VK_EXT_map_memory_placed`, which
  avoids most dirty tracking. That extension is Vulkan only (D3D12 has no equivalent), and its support on
  NVIDIA's Windows driver is not confirmed.
- **Xenia (Xbox 360).** Host page protection where possible, manual checks elsewhere; notes that changing
  protection is expensive (system calls, TLB flushes).
- **Linux kernel discussion of coherent CPU/GPU emulation.** Two ways to find what the CPU dirtied before the GPU
  reads: write-protect and take a fault per dirty page, or scan hardware dirty bits over the whole buffer. Which
  is cheaper depends on buffer size and access pattern, so the best results interleave both.

Vexport already does what these do, and more: guards (write protection, `crate::watch`) for view memory, the
kernel write watch for the rest, a journal of what changed with a 2 MiB region summary, compares on the card for
what shaders wrote, and per-class rules.

## How Vexport bridges the two memories

For each piece of title memory the GPU reads, a host copy (`crate::shadow`) lives on the card or in system RAM
the card reads. Each frame:

1. **Track**: find what the title's CPU wrote (guards: protect, fault, reopen; or the kernel write watch).
2. **Up**: copy those bytes into the host copy (refreshes) before a list that reads them runs.
3. **Back**: compare what shaders wrote on the card, fetch what changed and land it in title memory, in case the
   CPU reads it.

The console's classes say which of these each block needs:

| Class | Console | Track | Up | Back |
|---|---|---|---|---|
| CPU only | the GPU does not map it | no (no shader reads it) | no | no |
| GPU read-only | GPU reads, CPU reads and writes | yes | yes | no (a GPU write would fault) |
| Write-combined | CPU writes uncached, GPU reads and writes | yes | yes | mostly no (the CPU does not read it back; small results like exposure are the exception) |
| Shared | both read and write, cached | yes | yes | yes |

Measured cost per frame by class (session play-1201-014339 and after, the `memclass` cost line):

| Class | Copies alive | Up | Track | Back |
|---|---|---|---|---|
| GPU read-only | ~2,500, 3.1 GB | 38-44 MB, 5.2-5.8 ms | ~122 faults 1.7 ms, 10 MB made read-only 0.7 ms | 5.9 MB fetched |
| Write-combined | ~3,500, 946 MB | 10 MB, 1.9 ms | 1.6 GB asked of the write watch | 6.7 MB fetched |
| Shared | 92, 35 MB | 0.4 MB, 0.2 ms | ~75 faults 0.5 ms | 0.2 MB |
| CPU only | none | none | ~60 faults 0.7 ms, 4-5 MB made read-only 0.8 ms | none |

The class that needs both ways (shared) is the smallest. The cost is in keeping the one-way classes up to date.

## The strategies, in one table

Every rule that treats a class differently is a *strategy* in `crate::policy` (one row each: switch, class,
which of track/up/back/placement it changes, default, and what measured it). The runtime prints the table once
at start (`memory strategies:` in the log). See `policy.rs` for how to add one.

Ideas not built yet, from the measurements and the sources above:

- Compare what shaders wrote at 4 KiB instead of 64 KiB on the card: would cut write-combined fetches from 6.7 to
  ~2.7 MB a frame and GPU read-only from 5.9 to ~3.4 MB (counted by the cost line). Built since, off by default and
  not measured yet: `VEXPORT_CARD_COMPARE_4K` (policy.rs `CardCompare4K`). The compare (`CARD_COMPARE` compiled with
  `SHIFT` 12) hashes and flags 4 KiB pages of title memory, and a copy keeps a second set of hashes, one per page.
  The grain changes only when no compare is in the air, and a copy whose hashes are of the other grain is hashed
  whole first, so a switch by turns (`VEXPORT_AB`) leaves no changed page unflagged. The fetch check
  (`VEXPORT_FETCH_CHECK`) fetches and hashes whole pages then, not whole 64 KiB pieces. The cost line's last part
  says what it saved: pages compared and MB not fetched by class. The first runs with it on hung the card about
  7 s into the world (DEVICE_HUNG). The compare itself is cheap at that grain (2.3 GB hashed in 2.9 ms and compared
  in 16.5 ms on an RTX 5070 Ti, `card_compare_at_game_scale` in indirect.rs); what was wrong was the landing with
  the fetch check: touching pages joined into one run were merged from the first page's place, so other bytes went
  into title memory. Runs are now cut at the grain before they are placed (host/torn.rs `Check::new`); the
  strategy stays off until a run with the fix.
- Write-combined copies as a PC game's dynamic upload buffers: one card side in card memory the CPU maps
  (`D3D12_HEAP_TYPE_GPU_UPLOAD`, resizable BAR), which the refresh writes straight, instead of a copy on the card of
  what changed before each submission. Built since, off by default and not measured yet: `VEXPORT_WC_IN_BAR`
  (policy.rs `WriteCombinedInBar`). What it does and what it keeps:
  - A title buffer copy wholly in write-combined memory that gets a card side (the same room, budget line and
    `VEXPORT_CARD_BUFFERS_MB` as any other: it takes the place of a side in the card's own memory, of the same size)
    gets it in such memory when the card has it (`GPUUploadHeapSupported`) apart from the PC's memory (not an
    integrated GPU). `VEXPORT_WC_IN_BAR_MB` caps their bytes (unset: no cap of their own); past it, or where such
    memory cannot be made, the copy has a side in the card's own memory, as before.
  - The CPU's side stays, in the PC's memory: it is what every take (the changed dwords), merge, landing and check
    reads. The mapping is only ever written (uncached: a read is a bus round trip each few bytes). So the PC's memory
    and the card's hold what they held before; what goes is the copy on the card in `card_before` and its list of
    ranges.
  - A refresh takes title memory into the CPU's side as before and writes the same runs straight into the mapping
    (shadow.rs `card_took_runs`), with a store fence after them. They are still noted (`Card::dirty`): `card_before`
    hashes those pieces again on the card (no copy), so the compare after the next submission flags only what its
    shaders wrote, and the landing leaves them out as it leaves out bytes not sent yet (`Card::skip`).
  - Written straight is only what the title's CPU wrote, which submissions in the air do not read (as with the
    windows in such memory, `VEXPORT_WINDOWS_BAR_MB`). What lands or merges, what is sent again, and title memory our
    own steps wrote while a submission was prepared (the title's buffer copies done on the CPU, copies at their place,
    copies of memory to memory) go up on the card in the order of the queue, as before: such a step stands for the
    title's GPU, and written straight a submission still in the air would read it early. The 64 KiB pages such a
    step wrote go that way for as long as the copy lives (`ours_wrote`).
  - Decided when a copy is made: a copy keeps its kind for life, so switching the strategy by turns (`VEXPORT_AB`)
    changes only the copies made after the switch.
  - The cost line says, appended: copies in such memory and their MB, MB a frame written straight and in how many
    runs, ranges a frame not sent on the card, and MB a frame sent on the card all the same (our steps' pages).
  - Expected: the ~10 MB a frame of write-combined sends (about 3,500 copies' changes, thousands of ranges) no longer
    recorded and copied on the card before each submission; the CPU writes them over the bus instead (~10 MB a frame
    at several GB/s, write-combined), beside writing the CPU's side as before. Shaders read such a side from the
    card's memory, as before. Checked on the card (RTX 5070 Ti, `host/wc_bar_tests.rs`): pieces the CPU wrote
    straight and hashed again are not flagged, a shader's write is, and its bytes land.
- For GPU read-only blocks the title rewrites every frame: compare at refresh instead of fault and reprotect. Built
  since, off by default and not measured yet: `VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE` (policy.rs `GpuReadOnlyUploadOnce`,
  `watch/keep.rs`). A block wholly in GPU read-only memory that faults again within
  `VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE_QUIET` frames (4) of its last opening, and that a host copy took as lately (so
  not a texture's alone, which has no compare), is kept open: no protection, no more faults on the title's threads.
  It is told written at every asking, as a resting block always was, and a refresh compares it with the copy's CPU
  side and puts in and sends up only the dwords that changed (`shadow.rs` `take_kept`), with a card side or without.
  Once no compare has found a change for those frames, or the strategy is switched off (`VEXPORT_AB`), the next
  asking guards it again; other views of its page are told written while it is open, as with a resting block. The
  cost line says, appended, with or without the switch: GPU read-only faults by frames since the block's last
  opening (within a frame, within the quiet frames, later, first: hot against streaming), blocks left open at
  askings (resting, kept), MB taken again of blocks some copy took earlier in the frame; and with it, blocks kept,
  re-protections and faults avoided (estimated), and the compares' MB, time and what they sent. A compare of a block
  is 1.3 to 3.2 us in a synthetic run against 0.6 to 1.0 us for the whole copy it replaces (`compare_of_a_block_costs`
  in shadow.rs), but ~16 us in gameplay (the send-changed run), so it pays where a kept block is asked about at a
  few askings a frame.
- Sends to copies in the card's memory in a dispatch a copy instead of a copy command a run. Built, off by default
  and not measured yet in a game run: `VEXPORT_SEND_GATHER` (policy.rs `SendGather`, host/send.rs `GATHER`). With
  `VEXPORT_SEND_OWN` a run up to 256 bytes already goes as pairs of one dispatch a copy; every longer run was a
  `CopyBufferRegion` of its own, recorded on the submitting thread before each submission and run one after the
  other by the card. With the switch the runs of whole words go in one dispatch a copy, a group a 4 KiB piece, out of
  the same memory (the same bytes, so the hashes after the send are the same); runs not of whole words stay copies.
  Synthetic, on an RTX 5070 Ti (host/send/tests.rs `send_gather_benchmark`, release, 128 copies): 2,048 runs of
  4 KiB recorded in 0.015 ms against 0.45 and run by the card in 0.01 ms against 0.27; 3,072 runs of 260 B to 16 KiB
  in 0.025 ms against 0.72, on the card 0.05 against 0.79; two runs of 192 KiB a copy the same either way. The
  submitting thread's time for these copies is now split on the line of our passes over copies in the card's memory
  (diagnostics builds): settling for the compare's results, declaring, the locks, taking what changed, taking the
  bytes, recording the sends and the hash passes, waiting for the bytes, closing and sending, the compare; and the
  copy commands, barriers and dispatches recorded.
- The copy-back's hold on the submitting thread. The thread that lands flights (the relay) never takes the
  submission lock, but every wait for landings was made under it, also by threads that are not the submitting one
  (`settle_now`: a title thread blocked on a fence without an event, a queue at a memory value, a draw without
  descriptor slots, a bake's uploads). While such a thread waited for everything in the air to land, the submitting
  thread stood at the lock. Built, off by default and not measured yet: `VEXPORT_SETTLE_UNLOCKED` (policy.rs
  `SettleUnlocked`, `host/waits.rs`). Such a wait (fence or memory value) takes the lock only to note how far the
  line of flights goes (what was sent before it, and a submission being prepared), and waits without the lock until
  that has landed, read-backs and the title's fences included: what it may read is there as before; flights sent
  meanwhile may have landed too, as the console's card runs later work while a CPU thread waits. Diagnostics builds
  append to existing lines who held the lock when the submitting thread waited for it (the preparing line), what
  each wait for landings waited for: the relay landing or fetching against the card, flights in the air, landings
  to its end (the settles' line), and the relay's landing by part, so that its "copying back" adds up (the relay's
  line). The ignored benchmark `settle_unlocked_benchmark` is a model of the lock only (no card): with a landing of
  2 ms and a fence wait every 4 ms, 2,000 submissions took 1.0 s on against 1.8 s off, 0.1 ms against 0.7 s of it
  at the lock.
- GPU read-only title buffers in card memory the CPU maps, with one side. Built, off by default and not measured yet:
  `VEXPORT_GPU_READ_ONLY_IN_BAR` (policy.rs `GpuReadOnlyInBar`, shadow.rs `ro_bar_for`). A big title buffer copy (one
  that would get a side in the card's memory) has two sides today: a refresh copies what the title wrote into the CPU's
  side in the PC's memory, notes the runs, and the submitting thread records a copy of each onto the card's side before
  the submission (`card_before`), which the card then runs. With the switch, a new such copy of memory wholly GPU
  read-only (`crate::memclass`) is one buffer in card memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`, resizable BAR),
  as the windows of `VEXPORT_WINDOWS_BAR_MB` are: the refresh copies title memory straight into it (one copy where
  there were two, with a store fence after), and nothing is noted, recorded or copied on the card for it. It takes the
  room a card side would (`VEXPORT_CARD_BUFFERS_MB`, the budget's line), `VEXPORT_GPU_READ_ONLY_IN_BAR_MB` caps it
  (unset: no cap of its own), and where it cannot be made the copy has two sides as before.
  - Why it holds: the console's shaders cannot write GPU read-only memory, so nothing of such a copy comes back
    (`VEXPORT_GPU_READ_ONLY_NO_BACK`, which must be on when the copy is made; shader writes declared over it are left
    out for its life, and no snapshot reads the mapping). Kept blocks of "upload once" are taken whole in it, not
    compared (a compare reads the copy). What it gives up is what every copy with one side gives up (windows, small
    title buffers): a refresh for the next submission writes the buffer that submissions still in the air read; the
    title's CPU does not write what they read.
  - Decided when a copy is made, so `VEXPORT_AB` switches only copies made after; the window line says, appended, how
    many such copies are alive and made, how many were turned down, and the MB refreshes wrote straight into them.
  - Expected: the GPU read-only part of the submitting thread's sends and the card's copies go (for big buffers; the
    rest of the class is windows and small buffers, one side already), and the PC's memory of their CPU sides. The
    refresh writes across the bus instead of into the PC's memory: about as fast with write-combining, but not
    measured here, which is why it is off. The cost line's "into copies with a card side" against "without" (the
    `ro` part, `VEXPORT_GPU_READ_ONLY_SEND_CHANGED`'s) says how much of the class's "up" it can reach.
- The copy-back's own cost: in gameplay (2026-12-01) the relay was 9.0 ms a frame landing 1.6 MB, of 13.5 MB fetched in
  ~360 pieces (GPU read-only 5.6 MB, write-combined 7.9), and merging them took 2.1 + 2.6 ms of the landing threads.
  Built, not measured in a run yet (`host/waits.rs`, `land.rs`):
  - `VEXPORT_LAND_PAGE_TEST` (policy.rs `LandPageTest`, on): a piece landed through a view of ours compared every 4 KiB
    page cell by cell (8 bytes at a time) for the notes and then merged it, though about nine fetched bytes in ten
    are the ones the CPU's side holds. Now each page is first compared 32 bytes at a time and left out if it is the
    same; what lands, the CPU's side and the notes are the same either way (`land/tests.rs`
    `pages_left_out_as_the_same_land_what_every_page_lands`). The landing line counts the pages left out.
  - `VEXPORT_FETCH_JOIN` (policy.rs `FetchJoin`, on): the fetch recorded one `CopyBufferRegion` a piece; pieces one
    behind the other in the same copy and in the fetch's memory (64 KiB pieces of a long changed run) now go in one
    command (`land.rs` `joined_fetches`). The landing line counts pieces and commands.
  - `VEXPORT_WRITTEN_EARLY` (policy.rs `WrittenEarly`, off): a submission that reads title memory flights may write
    (`VEXPORT_RELAY=2`), a memory value and the steps done on the card look at the line's written ranges, which kept
    all a landing flight declared until its whole landing was done. Once the relay knows which pieces of copies in the
    card's memory it fetches (the compare's flags, after the card ran the flights), it lets go of the rest of what
    those flights declared in such copies (`waits::narrow`; copies in the PC's memory, textures read back and flights
    still on the card stay), and the waits look again: a read of memory a flight was declared to write but did not
    change goes on during the fetch and merge, not after. It rests on the compare's flags as the copy-back does; off
    until a run shows it pays. The settles' line says how often it narrowed and how many MB it let go.
- One owner per page (as shadPS4): overlapping copies of the same bytes (windows inside windows) are copied once
  each today (`VEXPORT_WINDOW_SHARE` handles those that begin together). For GPU read-only memory, built since, off
  by default and not measured yet: `VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS` (policy.rs `GpuReadOnlyWindowAlias`,
  `shadow/ro_windows.rs`). Windows made with it on are placed in heaps of ours (a block of shared buffers, or a
  heap of their own in card memory the CPU maps); a new window wholly GPU read-only that lies inside one of them
  is a buffer placed over that window's memory at its offset, not a copy. Its views are those of a window of its
  own; its refreshes, the asks whether they copy anything and the guards' hints are the larger window's, so bytes
  the larger window took since the title wrote them are not taken again, and it takes no memory. Shader writes
  declared over it are left out (made only with `VEXPORT_GPU_READ_ONLY_NO_BACK` on); the larger window lives while
  one placed over it does. Only windows made later than the larger one, and only one-sided ones (not
  `VEXPORT_CARD_WINDOWS_MB`). Checked on the card (RTX 5070 Ti, `on_the_card_a_placed_window_reads_what_the_larger_window_holds`):
  the placed buffer reads what the larger window's refresh wrote, in both kinds of memory. The window line counts
  them, their MB, those with no larger window and the MB their refreshes took.
- GPU read-only windows in card memory the CPU maps past the usual line. Built, off, not measured yet:
  `VEXPORT_GPU_READ_ONLY_WINDOWS_BAR` (policy.rs `GpuReadOnlyWindowsInBar`). `VEXPORT_WINDOWS_BAR_MB` puts windows in
  such memory only up to 80 hundredths of the card's budget while the PC is not short of memory (the line under
  pressure, `VEXPORT_WINDOWS_BAR_LINE`, only while it is); with the card at 82-86 % new windows were the PC's. With
  the switch a new window wholly GPU read-only takes the line under pressure at all times (within the same MB cap):
  no shader writes it, so nothing reads the mapping, and the PC's memory is spared. The refresh costs the same.
- A PC game's budget for the PC's memory in new-area bursts. Built since, off by default and not measured yet:
  `VEXPORT_PC_BUDGET` (policy.rs `PcBudget`, `residency/budget.rs`). Driving into a new area (session
  play-1130-232126) committed memory grew 3.5 GB in ~20 s: host copies of new title memory (mostly windows, ~1.1 GB),
  the shared-buffer blocks of their CPU sides (~0.5 GB), staging of textures (~0.4 GB) and the title's own
  streaming. What a list or descriptor slot holds cannot go, and idle windows and staging wait 2-5 s at a burst's free
  memory (`host::ram_idle_for`). With the switch, while `residency::pressured` says the PC is short: windows and
  staging that nothing holds go after 1 s idle (still 4 frames, and through the bury lag); new staging memory for
  textures fetched ahead is capped at `VEXPORT_PC_BUDGET_STAGING_MB_S` a second (64), pieces of blocks already made
  still taken (deferred textures are asked for again, as with `allow_staging_growth`). Host copies and their shared
  buffers are not capped: each is data a list reads. The residency line says, appended, with or without the switch:
  MB a second by kind since the last line (grew, the most in one second, let go and shrank with the PC short and
  not), and what the budget let go sooner and refused.
- Card first: what the CPU only writes, in the card's memory while the card has room. Built, off by default, not
  measured yet: `VEXPORT_CARD_FIRST` (policy.rs `CardFirst`; `residency/budget.rs` card first, `pool.rs` staging,
  `pool/small.rs` `card_first_shared`, memclass.rs `card_first_shared_wanted`). On the 32 GB PC with an RTX 5070 Ti
  (16 GB, resizable BAR, GPU upload heaps) the PC ran out of its memory (29-30 GB private) while the census had ~6.4 GB
  of ours on the card, and "the PC's shared with the card 2018 MB": shared buffers of host copies (855 MB), blocks of
  shared buffers (608 MB) and upload buffers, mostly blocks of texture staging (~400 MB). With the switch, while the
  card's use (QueryVideoMemoryInfo, which counts GPU upload heaps: they are the card's L1 memory), the new bytes and
  `VEXPORT_CARD_FIRST_MARGIN_MB` (512) stay under `VEXPORT_CARD_FIRST_LINE` percent of the card's budget (85, never
  past 4 under the textures' line), these are made in card memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`)
  instead: blocks of texture staging (a pool of card blocks looked in first), blocks of upload buffers of up to 4 MiB
  (upload memory is write-combined for the CPU already, so its use does not change), and shared buffers of host
  copies no CPU reads: windows (no shader is declared to write one) and one-sided title buffer copies wholly in GPU
  read-only memory with `VEXPORT_GPU_READ_ONLY_NO_BACK` on and neither `VEXPORT_GPU_READ_ONLY_SEND_CHANGED` nor
  `VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE`. What the CPU reads back (copies shaders write, snapshotted and compared on the
  CPU) stays the PC's: a CPU read of card memory crosses the bus uncached. Past the line the card is tight until its
  use is 5 points under it (looked at once a second): no new card memory for these, no empty card block kept, so card
  blocks go back as their pieces do and new pieces are the PC's. Live buffers are not moved (their address is what
  lists in the air read). Over its budget the system may page GPU upload memory out to the PC's memory, which is
  what the line and margin are for. The residency line (diagnostics builds) says the MB placed so by kind, alive and
  made since the start, the turned-down askings and how often the card was tight. What a run should show: private
  bytes and "the PC's shared with the card" lower by about what card first holds alive, the card's use higher by
  the same, frame time no worse (detile into staging now writes across the bus).
- Letting go of what title memory makes again, while the PC is short. Built, off by default, not measured yet:
  `VEXPORT_DROP_REBUILDABLE` (policy.rs `DropRebuildable`, `residency/drop.rs`; the looks at the tables are
  `shadow/rebuild.rs` and `texture/rebuild.rs`). Driving fast on a 32 GB PC the free memory fell under 1 GB, with
  10,000+ page faults a frame, 5-7 fps and crashes under 1 GB free, while windows of title memory (~2.7 GB in 4 MiB
  windows on a 1 MiB grid) and texture staging stayed until their idle time ran out. Both are caches: a window
  nothing declared shaders to write is filled from title memory at its first refresh, and a staging buffer only
  spares an upload (the texture on the card stays). With the switch, at each sweep after the usual letting go,
  while free physical memory is under `VEXPORT_DROP_REBUILDABLE_FREE_MB` (2048), the windows and staging buffers the
  usual sweep could let go but for their idle time (nothing holds them, unused 0.5 s and 4 frames) go oldest first,
  of either kind, until the shortfall to the line and 512 MB more is let go or `VEXPORT_DROP_REBUILDABLE_MB` (1024)
  is (as the age-ordered texture collectors of emulators do: yuzu's two-pass collection at an expected and a
  critical line). Kept: windows shaders were declared to write (with `VEXPORT_WC_NO_BACK` and the GPU read-only
  rules their bytes need not be in title memory), with a copy-back pending, in place, placed over another window, or
  in card memory the CPU maps. The next use makes them again by the usual paths; the residency line counts, since
  the start, by kind, what was let go here and what of it was made again, so a run shows whether it churns. The
  card: while its use is 90 % of its budget or more, the card sides of windows not asked for in 2 s get
  `D3D12_RESIDENCY_PRIORITY_MINIMUM` (`ID3D12Device1::SetResidencyPriority`), and `NORMAL` once asked for again, so
  the system moves them out of the card's memory first. Nothing is evicted: `Evict` on a buffer a list later reads
  without `MakeResident` is a device loss, and the title's lists name these by address. A buffer placed in a heap has
  no residency of its own (its heap has), so such calls are refused and counted. `OfferVirtualMemory` /
  `DiscardVirtualMemory` were looked at and not used: they offer pages the process allocated (reclaimed later, or
  told discarded, `ERROR_BUSY`), while these copies are D3D12 heaps the driver maps and the card may read, whose
  pages D3D12 says nothing about offering; letting the buffer go is the documented way.
- Textures the title fills, in view memory behind the guard, are hashed whole when the guard saw no write to them:
  at every refresh in their first 64 frames (`HOT_FRAMES`), at their turn every eighth frame, and at every refresh
  for a while after a hash found a change the guard did not see (texture.rs `Staging::refresh_timed`). That hashing
  is most of the textures' time on the helper threads (gameplay, 2026-12-01: 43.7 MB hashed a frame for 1.7 MB
  changed, 5.4-8.7 ms of the threads' time). Two strategies, off by default and not measured in a run yet, cut it;
  the copies line splits the hashes by why, with or without them:
  - `VEXPORT_TEXTURE_BLIND_ONCE` (policy.rs `TextureBlindOnceAFrame`): such a look at most once a frame. A texture
    is refreshed at each submission that samples it, and again after each step that writes title memory; the
    second look of a frame with no write seen since the first finds the same bytes, unless they were written a way
    the guard does not see. Writes the guard sees, textures ever caught changing unseen and exact refreshes are
    hashed as before.
  - `VEXPORT_TEXTURE_QUIET_RESTART` (policy.rs `TextureQuietRestart`): a staging buffer let go idle and made again
    for a texture whose last one was checked past its hot frames and never caught changing unseen starts past them,
    as if it had never been let go (`QUIET` in texture.rs). Its first refresh still reads, hashes and detiles it.
- Host texture memory for levels the title has not loaded. On the console a texture's levels are the title's memory
  and nothing more; the title streams the detailed levels in when it wants them. On the PC every host copy takes
  the card's memory for every level it has from the first upload, loaded or not (the memory lines: blocks of
  textures 2,880 MB in 45, textures in blocks ~2.1-2.2 GB in ~32-37k; driving fast, ~850 texture pages a frame and
  5-7 fps while the PC's memory ran out). Another port of the title (victory-fork) found more than half its texture
  memory held for levels the game had not loaded yet; here not measured yet. The memory lines now say, with or
  without the switch below, how many MB of host copies stand for levels whose title bytes were all zero at their
  last upload (`memory, host textures for levels not loaded`, resource.rs `UNLOADED`, texture.rs
  `Staging::zero_levels`). Built, off by default, not measured yet: `VEXPORT_TEXTURE_LOADED_LEVELS` (policy.rs
  `TextureLoadedLevels`, placement). It builds on levels on demand (tiles.rs, `VEXPORT_LEVELS_ON_DEMAND=1`, which it
  turns on for the run): a texture the title places and fills, 2D, one layer, more than one level, of
  `VEXPORT_LEVELS_MIN_KB` (1 MB) or more, is a reserved texture also when all its memory is mapped and its own, and
  a level the title holds whose bytes are all zero at the detiling gets no tiles. Its tiles come at the first upload
  after the title fills it, in the submission-time step ahead of the copy (`UpdateTileMappings` into heaps of ours,
  never into heaps opened on title memory). The views are not moved for such a level: on tiled resources tier 2 a
  tile with no memory reads zeros, which is what the level holds, as the console's view of an unloaded level reads
  its zeros. The tiles line counts the MB left without tiles so. What it gives up or does not know yet: levels
  of old bytes rather than zeros are backed as before; host copies made with all levels mapped lose the
  held-levels copies (`VEXPORT_HELD_LEVELS`, off while levels on demand is on) and pay a mapping call per level
  given (13 us a call on the software adapter, card not measured yet); a block of zero bytes is not what a tile
  without memory reads in every format (BC1 decodes it opaque black, the tile reads alpha 0); the tier 2 page says
  some first tier 2 cards return zero for the whole filter when a weighted texel lies in such a tile (a trilinear
  blend at that level's edge); a tier 2 write into a tile with no memory may land in a cache a later read sees
  (zeros here, so the same bytes). Tested on the software adapter (tiles.rs
  `an_empty_level_reads_zeros_without_tiles`); not run in the game yet. A play test should compare the two memory
  lines and the frame with it on and off driving fast, and look for textures black or blurred that are not so off.
- Asking the kernel's write watch is 3.6-3.8 ms a frame of the submitting thread in gameplay (~270-330 kernel
  askings over 1.0-1.9 GB, most of it write-combined memory; fitted at ~1.9 us an asking, ~0.94 us a MB asked and
  ~0.24 us a 4 KiB page found written). Of it ~0.7 ms is finding what to ask (the spans of the copies a submission's
  lists refresh, `host.rs`) and the rest the submission's one asking (`watch.rs` `ask_once`); the frame line of title
  memory now says, appended, where that goes: ending the last one, finding the runs (and what of it is diagnostics
  only), waiting for other askers, the kernel (its askings, MB and pages), reading and noting the answers. The kernel
  cannot be split over threads (it makes the askings one at a time; with pages to reset, several threads took twice as
  long as one), nor asked earlier for less (`VEXPORT_ASK_EARLY`: the cost is the bytes asked, which each submission
  still asks). Built since, off by default and not measured in a run yet: `VEXPORT_ASK_BESIDE` (policy.rs
  `AskBeside`, `watch/beside.rs`). The submitting thread holds every range it will ask about and hands the kernel
  askings to a thread of its own in pieces in address order, each noted and let go as it is answered; its refreshes,
  handed to the threads in address order, wait only for their own piece, so they copy while the rest is asked about.
  What ends the standing asking, or adds to it, waits for all of it. In a synthetic submission (release, 5 refreshing
  threads, ~190 MB asked) it took 14-18% less where its refreshes copied ~2.4 MB, and the same where they copied
  little: it pays as much as the refreshes copy, up to the asking's time.
- Re-guard a flush's view memory by runs of blocks, not refresh by refresh. Built since, off by default and not
  measured in the game yet: `VEXPORT_REGUARD_RUNS` (policy.rs `ReguardRuns`, `host/reguard.rs`).
  - What it is for: in gameplay (2026-12-01) the helper threads spent 22-37 ms a frame in the ~1,150 refreshes that
    copy (~57 MB), 20-30 us each, against ~0.45 us for a 2 KiB copy in write-watched memory. In view memory each such
    refresh asks the guards for itself: a hold of its range, the guards' look (and a `VirtualQuery` where its first
    block was written), a change of protection per run of its written blocks and per other view of their pages, a
    note in the journal and the bits published. Up to seven threads change protections at once, and each change
    takes the address space's lock and makes every core the process runs on forget the pages.
  - Where the time goes, in every diagnostics build whether the strategy is on or not: the preparing line's flushes
    handed to the helper threads end with "of the helpers' refreshes that copy": their own askings, of the askings
    to the guards `VirtualProtect` (ms, calls, blocks), the waits for the guards' lock and for claims (renderer port
    #6), for holding the ranges, the journal's note and publishing, then the copies themselves (ms, MB), the planning
    of what to take, and the rest (waiting for a run another thread guards among it); then what the runs did. Counted
    per thread (`watch.rs` `REFRESH_PARTS`, plain data) and taken per piece (host.rs `FlushClock`).
  - What it does: on the submitting thread, before the helpers are woken, the flush's refreshes of copies the guards
    watched when last asked, whose ranges are known view memory and not known by their bits, are sorted by their
    64 KiB blocks and joined into runs: touching blocks, and blocks with only quiet ones between them (known view
    memory, known by their bits: the guards' look passes over them), cut at 4 MiB. A run only one refresh wants is
    left to it. On the helpers, the first refresh of a run to come asks about all of it (`watch.rs` `reguard_run`, a
    refresh's own asking for more bytes): one hold, one look, one change of protection per run of written blocks, one
    note, one publishing, by one thread; the run's other refreshes wait for it, then find their ranges known by their
    bits and take what the journal says, with no guard of their own. The plan is a few loads of bits a refresh and a
    sort (0.04-0.11 ms a frame in the benchmark below).
  - Why no write is lost (the order of a refresh's own asking, kept): a block is made read-only and clean, and its
    note numbered, before any refresh of its run reads it (the run's asking is done before `Runs::before` returns).
    A write of the title's before the change of protection is in the bytes the refresh reads after it; one after it
    faults, and the fault takes the block's clean state and its bit before the write goes on, so the next asking
    tells it written under a higher number and the copy takes it again. A write between the run's asking and a
    refresh's look at the bits is one just after an asking, as before. Where a run cannot make a block clean (a fault
    holds its claim, it rests, bytes were put in beside its guard) the range is not known by its bits and the
    refresh asks for itself. Tested on real guarded view memory with a thread writing all over it while the flushes
    run (`refreshes_by_runs_lose_no_write_of_a_concurrent_writer`, with and without `VEXPORT_PORT_GUARD=1`; it fails
    when the guards do not protect).
  - Measured, synthetic only (`a_frame_of_copying_refreshes_by_runs_and_not`, release with diagnostics, 16 logical
    processors, an otherwise idle PC; 1,150 copying refreshes of ~50 KB in 16 flushes, medians of 11 frames each,
    `VEXPORT_PORT_GUARD=1`): copies side by side in one view, all written, 49.7 ms off against 4.8 on (the guards'
    look and changes of protection over a long run of written pages are dear: 1,150 calls 66 ms against 32 calls
    0.4 ms); a third of 3,450 blocks written at random in one view (the per-refresh cost nearest the game's, ~30 us),
    8.6 against 4.8 ms, the threads' time in them 37.7 against 19.9 ms, 1,150 calls 15.8 ms against 776 calls 1.2 ms;
    a view to a block, all written, 3.2 against 2.9 ms (a change cannot span two views: the run's fails and goes
    block by block). Without the port: 87.6 against 5.8, 9.2 against 5.4, 8.4 against 3.6 ms. Release without
    diagnostics, the same three: 51.1 against 4.7, 6.2 against 4.2, 3.1 against 2.7 ms (without the port 90.4
    against 5.3, 7.5 against 4.8, 6.6 against 3.2). In the game the
    helpers' threads compete with the title's for cores, so a change of protection and its waits cost more than
    here; which layout the title's copying refreshes have is what the line above says (calls against blocks).
  - What it may cost: a run's other refreshes wait while one thread guards it (up to 4 MiB of blocks; "the rest" on
    the line); the plan is on the submitting thread (~7,650 refreshes a frame in gameplay: some 0.2 ms if the
    benchmark's rate holds); a quiet block the title writes between the plan and the run is guarded again by the run,
    as any asking of it would. To measure: `VEXPORT_AB=10,VEXPORT_REGUARD_RUNS` and the `A/B phase` lines, with the
    preparing line's "of the helpers' refreshes that copy" for each phase.
- Leave guarded blocks the title writes between every two askings open, by askings and not by time. Built since,
  off by default and not measured yet: `VEXPORT_GUARD_STAY_OPEN` (policy.rs `GuardStayOpen`, `watch/stay.rs`).
  In gameplay (2026-12-01) the guards took ~440 faults a frame (CPU only 155, GPU read-only 171, shared 112) and made
  14-29 MB a class read-only again. The rests there were (`VEXPORT_GUARD_REST`, `VEXPORT_GUARD_HOT`,
  `VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE`) go by the clock, so a block asked about a dozen times a frame and written once
  is copied a dozen times while it rests. Here a block found written at `VEXPORT_GUARD_STAY_OPEN_STREAK` (3) askings in
  a row, so copied at each anyway, is not made read-only: it stays open 2 frames, then 4, 8, ... up to
  `VEXPORT_GUARD_STAY_OPEN_FRAMES` (32) while each probe (read-only again after a stay) finds it written again; an
  asking that finds it clean ends its record. It is told written at every asking, as a resting block is, so no write is
  missed. Its page's other views that no copy asks about (the CPU-only class's guards) stay open with it. Why not the
  write watch instead of guards for such blocks: they are views of sections, which the kernel does not write-watch
  (the reason the guards exist). A line of the frame lines, beside renderer port 6's (every build), says: stays begun, askings that left a
  block open (a change of protection and a fault each, left out), probes, records ended. To measure:
  `VEXPORT_AB=10,VEXPORT_GUARD_STAY_OPEN` and the class cost line's faults and MB made read-only per phase.
- Take refreshes off the submitting thread's path (gameplay 2026-12-01: 9.8 ms a frame of refreshes in 31 flushes,
  7.6 ms of it from waking the helpers to their join, 2.1 ms one at a time before shader writes). Built since, all off
  by default and not measured in the game yet (policy.rs; host.rs `Batch`):
  - `VEXPORT_FLUSH_PUT_OFF` (`FlushPutOff`, with `VEXPORT_ASK_ONCE`): a title buffer copy or a copy at its place
    flushes the pending refreshes only if one reads what it may write; else they go with the next flush. A pending
    refresh made before such a write is never widened over any place a write of the submission changed (then all is
    flushed first), so every refreshed range ends with the same bytes as with a flush at every write (test
    `refreshes_put_off_past_title_writes_hold_what_flushing_holds`, which runs both ways side by side).
  - `VEXPORT_SHADER_WRITES_TOGETHER` (`ShaderWritesTogether`): at a shader write, the pending refreshes of the copies
    the run of shader writes from there gives to shaders (up to a step that may write title memory or runs code) are
    done together on the helpers, not one at a time.
  - `VEXPORT_FRONT_BESIDE` (`FrontBeside`): the refreshes in front of a submission's steps run on the helpers while
    the submitting thread gathers the steps' refreshes and textures; the first step that does work, and every other
    `Batch` method, joins them first (`shadow.rs` `wide_each_begin`).
  - A line of the frame lines (diagnostics) counts each: writes that put a flush off and refreshes carried, runs
    refreshed together, and the submitting thread's other work and wait at the join. To measure:
    `VEXPORT_AB=10,VEXPORT_FLUSH_PUT_OFF,VEXPORT_SHADER_WRITES_TOGETHER,VEXPORT_FRONT_BESIDE` (or one at a time).
- Cut the guards' churn. Built since, not measured in the game yet. In gameplay (play-1201-210317, with
  `VEXPORT_GUARD_HOT=100` and `VEXPORT_GUARD_STAY_OPEN=1`) all threads spent 7.3 ms a frame changing protections
  (618 blocks made read-only) and 4.4 ms waiting for the guards' lock, and the stay by askings in a row began 1.0 stay
  a frame against 116.5 records ended by a clean asking: the title writes such blocks once a frame, and the askings
  between two writes find them clean.
  - `VEXPORT_GUARD_STAY_FRAMES` (off; policy.rs `GuardStayFrames`, `watch/stay.rs`): the record of a block keeps
    the frames an asking found it written by the title in (opened by a fault since it was made read-only); a clean
    asking ends nothing. Written in 3 of the last 4 frames (`VEXPORT_GUARD_STAY_FRAMES_WRITTEN`, `_WINDOW`) and asked
    about at most 4 times in the frame before (`VEXPORT_GUARD_STAY_FRAMES_ASKINGS`), it stays open 2, 4, ... 32
    frames, told written at every asking as before; the asking past that bound in a frame makes it read-only again.
    What it trades: a change of protection and a fault a frame against at most that many whole copies of the block
    a frame (the upload-once run showed copies are what an open block costs). Off: it changes what is copied.
  - `VEXPORT_GUARD_ALIAS_RUNS` (on; `GuardAliasRuns`, `watch.rs` `cover_by_runs`): the other views of a run of
    blocks being made read-only (the CPU-only class's guards: 25.5 MB a frame made read-only again) were changed a
    block at a time; now one `VirtualProtect` per run of touching blocks that one `VirtualQuery` finds one region of
    one view (committed, read-write or read-only), block by block otherwise. The same blocks end read-only and noted
    the same before the asking returns, so it is on.
  - `VEXPORT_GUARD_ONE_HOLD` (on; `GuardOneHold`, `watch.rs` `guard`, `guard_shared`): with renderer port #6 an
    asking took the guards' lock shared for its look and again for its changes; a waiting writer (a view mapped,
    memory freed, a file read) makes readers wait, so each taking could. Where the look finds blocks written and no
    hole to ask Windows about, the hold is kept to the end of the changes. Nothing it looked at can change between,
    so it is on.
  - Counted on a line beside renderer port 6's (every build): runs of other views and the changes they left out,
    askings that kept their hold; the stay line says which rule left blocks open and the stays cut by the bound. To
    measure: `VEXPORT_AB=10,VEXPORT_GUARD_STAY_FRAMES` (or `VEXPORT_GUARD_ALIAS_RUNS`, `VEXPORT_GUARD_ONE_HOLD`) and
    the asking line's "waiting for the guards" and "changing protections" per phase.
- One copy of the title's GPU read-only memory, for the PC's RAM (the game reaches 29-30 GB private and runs the
  32 GB test PC out of memory: the title's own memory plus host copies of it, card buffers ~1.1 GB, shared buffers
  ~1.4 GB, windows ~2.7 GB). Built, off by default and not measured yet: `VEXPORT_TITLE_ONE_COPY` (policy.rs
  `TitleOneCopy`, `inplace/one_copy.rs`). Emulators keep one copy by mapping (yuzu's fastmem maps guest memory at a
  fixed offset; shadPS4 moves to GPU memory mapped at the guest's address, `VK_EXT_map_memory_placed`, Vulkan only).
  D3D12's way is `OpenExistingHeapFromFileMapping`, which inplace.rs measured: it opens a `SEC_COMMIT` section as a
  heap that is the section's pages (not a view: the title stays free to unmap and remap), locking nothing, and
  refuses the `SEC_RESERVE` sections xmem made on Windows.
  - xmem (`whole_sections`) makes the physical-page sections `SEC_COMMIT` with the switch, as it does under Wine. That
    charges each section's whole size to the commit limit when it is made (the title asks for 6.1 GiB at once) but
    takes RAM only for pages touched, as committed private memory does. A section whose charge is refused is made
    `SEC_RESERVE` as before (a warning says so) and its memory is copied as before. Views of such a section are not
    committed again (`Section::whole`).
  - A new window or title buffer copy wholly GPU read-only (`crate::memclass`) that is one run of a view of such a
    section is a buffer placed at the view's offset in the section's heap (`inplace::place_in_pool`, the placement
    `VEXPORT_INPLACE_PAGE_POOL` makes under Wine): no CPU side, no card side, no refresh, no guard, no copy-back.
    Only with `VEXPORT_GPU_READ_ONLY_NO_BACK` on; the big title buffers that get a side in the card's memory only
    with `VEXPORT_TITLE_ONE_COPY=2`. Everything else keeps the copy path: other classes, private memory, scattered
    pages, a host refusal. inplace.rs's rules hold: the buffer is `ALLOW_CROSS_ADAPTER`, placed on a 64 KiB line of
    the section (the rest is a bias), and nothing is tile-mapped into such a heap. Remaps, unmaps and frees let it go
    (`inplace::title_memory_freeing`), and a placement that raced a remap is dropped.
  - What it trades: the card reads such memory across PCIe at every use, where a copy in the card's memory is read
    at the card's speed. Renderer ports 1 and 5, which read all title buffers so, were 6.4 fps against 20.4; GPU
    read-only memory alone is not measured. A CPU write lands in what a submission still in the air reads (as for
    every copy with one side).
  - Counted on a line of the memory lines (diagnostics builds; with the in-place line every 10 s otherwise), with the
    switch or without: MB served in place now against MB of host copies alive, what it placed (windows, buffers)
    and what it turned down by why. To measure: private MB and the frame time with and without; how much of the
    GPU read-only class is runs of committed sections is what the line's "not one run" says.

- **The driver's own memory** (all four off; `policy.rs` `HostListCap`, `SharedAllocators`, `PipelinesAheadCap`, `PipelinesAheadLetGo`).
  On the 32 GB test PC (RTX 5070 Ti, 2026-12-01) the process reached 29-30 GB private, and about 10 GB of it no
  memory line explained; free memory fell from 15.7 to 2.4 GB in the run's first minute. Suspected, not measured
  yet: the driver's memory behind ~1,700 host lists (each a command allocator, which never gives back the most it
  once recorded) and ~4,800-5,000 host pipelines (with the launcher's `VEXPORT_PIPELINES_AHEAD=1`, every pipeline
  any earlier run drew is made at the start). Each memory line (diagnostics builds) now says "memory the driver
  holds (estimate)": private bytes less the title's heaps (from the last walk of the map, so unknown before the
  first: `VEXPORT_MEMORY_MAP_EVERY=1`), our own allocations and what the census counts in the PC's memory; with
  it host lists alive, idle, closed waiting, spare preludes and pipelines made ahead, handed out, given to the
  title, left out and let go. It assumes upload and read-back heaps are committed to the process and BAR and card
  memory are not (not measured yet).
  - `VEXPORT_HOST_LIST_CAP` (`list.rs` `recycle`, `over_cap`): past `VEXPORT_HOST_LIST_CAP_N` (1024) host lists
    alive, one whose submission has run is let go with its allocator instead of waiting idle (up to 512 idle and
    96 closed before), and the idle ones put by longest ago go first. Title lists and lists in flight keep theirs;
    the cap bounds the spares. Of the ~1,700: some 632 are the title's own lists, made at its start (run 69).
  - `VEXPORT_SHARED_ALLOCATORS` (`host/allocators.rs`; `list.rs` `recycle`, `fresh_list`, `fresh_closed`; off):
    the command allocator belongs to the recording, not the host list, as PC titles do it. Measured before it
    (session play-1202-175944, RTX 5070 Ti 16 GB, 32 GB RAM, private memory ~29 GB): a walk of the address space
    found 803 write-combined private allocations of 32 MB (8.4 GB) and 47 of 64 MB (3 GB) that no count of the
    runtime's explains, going with the host lists alive (~1,750; with the list cap making and letting go ~230 lists a
    frame, 5,000-6,600 alive and private memory 9 GB higher). With the switch a list takes an allocator from a shared
    pool (or a new one) when it is opened for recording and holds it while it records, is closed and is in flight;
    once its submission has run (`recycle` is called only for submissions waited for, so the fence passed) or if it
    never ran, the allocator is reset and goes back to the pool, and the list waits idle, closed, holding none (a
    closed list can be reset on any allocator). An allocator goes into the pool only from where the path without the
    switch resets it already, so none taken from it can hold work that still runs (resetting one that does is a
    removed device). The pool keeps at most `VEXPORT_SHARED_ALLOCATORS_KEEP` (256) allocators and
    `VEXPORT_SHARED_ALLOCATORS_CALLS` (2,000,000) title calls' worth (the most calls one recording put into each
    stands for its size, as D3D12 does not say an allocator's bytes; not measured yet what a call costs the driver);
    past either the largest go first, and those not taken for 30 s go; a quarter of both while the PC is short of
    memory. Allocators held by lists in flight are not bounded (that would stall the title). A list waiting
    without an allocator still holds what it recorded before its allocator went back, and the driver refuses to
    run it: the first run with the switch (session play-1202-213706, frame 2) lost the device for an invalid call,
    and the debug layer names it, "the command allocator was reset after the command list was recorded" (`list.rs`
    test `shared_allocators_keep_every_list_valid`, `VEXPORT_SHARED_ALLOCATORS=1 VEXPORT_D3D12_DEBUG=1`). It comes
    when the title submits a list again without resetting it; such a list is now opened on an allocator of the
    pool's and closed empty at its submission (`HostList::runnable`), as the path without the switch leaves it,
    counted on the allocator line. Preludes keep their own
    (their pool, `VEXPORT_PRELUDE_POOL`). Decided once at the start. The memory lines add a command allocator line:
    shared allocators alive, pooled, held by lists, and made, taken, given back and let go a second. Not measured
    yet; a run should show allocators alive near the lists recording and in flight plus the pool (hundreds, not the
    ~1,750 host lists), few made a second once warm, and the 32 MB write-combined allocations of the map walk fewer
    by as much. Measured (session play-1202-215947): 861 allocators alive, ~980 made and let go a second, the 643
    write-combined 32 MB allocations unchanged; the title keeps most lists closed and waiting with their commands, so
    there is little to share. Left off.
  - `VEXPORT_PIPELINE_MEMORY_GATE=<GB>` (`pipeline/gate.rs`, `pipeline/make.rs` workers; off): a worker waits before
    making a host pipeline until the PC's free physical memory is `<GB>` plus 1 GB for each pipeline being made; one
    always goes when none is being made, up to 4 a draw or a pass over the screen waits for, and any after 60 s.
    After xcl (github.com/xcl-dev/xcl, GPL-3.0, `gpu/recomp/dxc.rs` `wait_for_memory`, which keeps 6 GB of commit
    free plus 1 GB a compile and, with its other fix, took that port from dying in the driver's pipeline compiler at
    28.7 GB of commit to 16-17 GB); here on physical memory, which ran out on this PC while 10-20 GB of commit stayed
    free. Before it: free memory 15.7 -> 2.4 GB in the first minute while ~5,000 pipelines were made ahead (session
    play-1202-040835). A wait of a second or more is logged with the totals. Not measured yet: pipelines may be made
    later (dropped draws, "SHADERS COMPILING") while memory is short.
  - xcl's other memory finding, to check here: its driver showed the card's own heaps (64 MB pool heaps) as private
    write-combined process memory (`HANDOFF.md`, the 28.7 GB entry). The map walk here finds 14.6 GB write-combined
    private (643 of 32 MB, 49 of 64 MB) while the card reports ~13.3 GB of its own memory in use, so "private bytes"
    may count card memory and overstate the PC's RAM by that much. Checked (2026-12-03, RTX 5070 Ti, driver 621.24,
    vexport-gpu `wcwhere.rs` test `write_combined_memory_on_the_card_and_in_the_pc`): it does. A buffer the driver
    puts in the card (UPLOAD and CUSTOM L0 write-combine for the first ~1.75 GB, GPU_UPLOAD always) is mapped into the
    process as private, read-write write-combined memory (type `MEM_PRIVATE`, protection 0x404), its pages are valid
    in the working set for `QueryWorkingSetEx`, and it adds its whole size to private bytes (256 MB on the card: +256
    MB private) — exactly as one in the PC's memory does. So private bytes and the map's "in memory" count both.
    What tells them apart is the CPU's read: 67-75 µs for 4 KiB from the card, 10-13 µs from the PC's
    write-combined memory. The memory map (diagnostics builds) now reads one resident page of each write-combined
    allocation and says how many MB are the card's and how many the PC's (`copystat.rs`
    `log_write_combined_where`), and the driver estimate line gives the PC's part without the card's. Which the
    game's 294 allocations of 32 MB and 44 of 64 MB are needs a run: if they are the card's, the PC's RAM goes
    elsewhere and the free-memory figure (GlobalMemoryStatusEx, which counts only RAM) is the one to follow.
  - `VEXPORT_PIPELINES_AHEAD_CAP` (`pipeline/ahead.rs` `begin`): at most `VEXPORT_PIPELINES_AHEAD_MOST` (1500) of
    the early list made ahead, in the book's order (the order the title first created them). The book does not
    say which area a pipeline is drawn in, so "the current area's only" cannot be picked from it yet.
  - `VEXPORT_PIPELINES_AHEAD_LET_GO` (`pipeline/ahead.rs` `let_go`): `VEXPORT_PIPELINES_AHEAD_LET_GO_S` (180) after
    they were handed out, those the title has not created go; a later creation makes its own, from the pipeline
    library on disk or compiled again. Those known to take long stay (on NVIDIA they are not in the library)
    unless `VEXPORT_PIPELINES_AHEAD_LET_GO_SLOW=1`. The title's own host pipelines are not retired: a list may have
    one bound with no reference held for it, and a `Pending` sets its host pipeline once; retiring them would need
    that cell made replaceable and the release put behind the submissions (`host::retire`).
  - Outside reading: NVIDIA's DX12 Do's and Don'ts and Microsoft's documentation say allocators grow and never
    shrink, to be pooled and reused; AMD's "Practical DX12" says hundreds of allocators is too many (recording
    threads times frames in flight, plus a few). Another port (XCL) is said to have gone from 28.7 to 15-17 GB
    after fixing out-of-memory during pipeline compilation; no public account of it was found.
  - To measure: one run each with the switch on and off (A/B by turns cannot switch what is decided at the start),
    comparing the estimate line, private bytes and free memory at the same minute, and the frame times; with the
    list cap, also lists made per second (`host lists: N made by the host`).

## Physical pages committed on first use (ported from XCL, 2026-12-03)

`VEXPORT_LAZY_PAGES=1` (off by default; never under Wine, where sections are committed whole). Today mapping physical
pages commits them (`show` → `Section::commit_shown`), so every page the title maps is charged to the commit limit
whether or not the CPU ever touches it. The title maps pages for its render targets and depth buffers too, which the
PC keeps in video memory; another port of the same console family, XCL (`crates/xcl/src/hle/kernelx/lazy.rs`,
GPL-3.0-or-later), measured 5.4 GB of such pages in a retail game and commits them on first use instead. That is
ported here (vexport-hle `modules/xmem/lazy.rs`), adapted to sections a page can be shown through at several addresses:

- At mapping, a page whose section page is not committed yet is left reserved and noted (address → section page).
- A vectored handler (first in the chain) commits it on the first access from any thread, through the faulting view,
  which commits the section page for every view; sets the section's committed bit; and tells the GPU side the page
  was written at every address that shows it (`title_memory_written`, from a thread of its own, since the handler may
  run on a thread holding the GPU side's locks). Two threads touching the page together: the second finds it
  committed and goes on (XCL's rule).
- Unmapping forgets the view's pages (`Shown::forget`). `XMemVirtualQuery` reports a lazy page as committed.
- Kernel calls fail on such pages instead of faulting: the title's `ReadFile` (files.rs) and DirectStorage's reads
  (dstorage.rs `read_at`, every way a file is read; the first run, play-1203-104323, failed a synchronous read with error 998 before this covered it) commit their destination first (`lazy_ensure`); DirectStorage writes through a
  section's own view commit what they write already (`Section::window`).
- Guards cannot protect a page that is not committed, so its block stays unguarded; it cannot be written without
  faulting into the handler, which reports the write. Readers that do not fault (`ReadProcessMemory`, working-set
  queries in texture.rs `readable`) find the page not there, as for memory with nothing in it.

Tested (vexport-hle, no game): a lazy page is reserved until used, reads zeros, commits on first touch and then shows
at a second view with its bytes; untouched pages stay lazy; `XMemVirtualQuery` says committed; unmapping forgets;
`lazy_ensure` commits without a fault; eight threads first-touching 32 pages together all go on with every write kept.
Measured in play-1203-104510 (2.5 min): no read failures, but no visible gain in commit headroom at equal private
bytes; this run's commit was never short (0 of 5,204 checks critical) and its limit was physical memory. The first log
line counted mappings (160,750 left lazy), not pages: one physical page is mapped at many addresses. The log now says
every 30 s the distinct pages never committed, in MB (`never_committed_mb`), which is the commit saved and whether a kernel call other than the two covered writes into such pages. To measure:
one run each way, comparing commit charge and private bytes at the same minute.

## The title's own GPU addresses, and the write watch asked in parts (2026-12-03)

Two steps of `XBOX_UNIFIED_MEMORY_RESEARCH.md` Part 4.

**4.3, the write watch's answer array** (watch.rs `kernel_written`, `answer_most`). `GetWriteWatch` was offered an
entry for every 4 KiB page of the range it was asked about; the kernel's work grows with the array offered (research:
a 1 GiB range with 40,000 pages written, 2.2 ms against 1.25 ms asked 8,192 entries at a time; a 64 KiB query 18.7 µs
offered 262,144 entries against 0.28 µs offered 64). Now at most `VEXPORT_WATCH_ANSWER_MOST` entries (8,192) a call,
asked again from the page after the last one reported while an answer comes back full. The answer is the same: tested
(`the_write_watch_asked_in_parts_finds_and_resets_every_page`, 1 to 100,000 entries a call against one call, every
written part found once, in order, and reset). On by default because it changes the cost, not the answer; `=0`
offers the whole range in one call, as before. Not measured in the game yet: compare the kernel line of a diagnostics
run with `=0`.

**4.1, the base: the title's GPU address ranges claimed** (`VEXPORT_GPU_VA_CLAIM=1`, off; vexport-gpu `gpuva.rs`).
D3D12 places a buffer at a chosen GPU address with `ID3D12DeviceTools::SetNextAllocationAddress` (research 1.2, Agility
SDK 1.618 and later; not in the `windows` crate, bound by hand). With the switch on:

- right after the host device is made, one reserved buffer is made at each title range, 32-bit memory in
  [512 MiB, 4 GiB) and the rest in [64 GiB, 64 GiB + `VEXPORT_GPU_VA_CLAIM_GB`) (64 by default). The driver then keeps
  its own allocations out of them (research 1.14), and they take no memory until tiles are mapped;
- xmem hands out title addresses only inside those ranges (`address_range`), so every page the title maps can have a
  GPU address the same as its CPU address, as on the console;
- addresses the research saw remove the device or hang the GPU instead of failing are refused before they are asked
  (`refused`: not 64 KiB aligned, [0, 128 MiB), [4 GiB, 12 GiB), 2^44 and up, reserved buffers past 2^40), and the
  last address asked is logged with a removed device;
- `map` maps 64 KiB tiles of a heap at title addresses of a claim, one tile at several addresses as one physical
  page mapped twice.

Nothing maps into the claim yet, so it changes no copy and no address the GPU uses: it is the ground the next steps
stand on (the card sides of title buffer copies made as tiles of the claim at their title address, checked against
the translation; then root views and descriptors without lookups; then one raw view per 4 GiB of claim in place of
the shaders' page directory). Where the D3D12 runtime cannot place at chosen addresses (`RecreateAtTier` 0: Windows'
own runtime, and the Agility SDK 1.614 `scripts/get-d3d12.ps1` fetches), a warning says so and nothing is claimed.

Tested: the address rules and ranges (unit tests); on the card, RTX 5070 Ti, driver 621.24, Agility SDK 1.621 loaded
through a device factory (`VEXPORT_TEST_AGILITY=<folder> VEXPORT_TEST_AGILITY_VERSION=621 cargo test -p vexport-gpu
--lib gpuva -- --ignored`): both claims at their addresses, 64 later driver-placed buffers all outside them, and one
UPLOAD-heap tile mapped at two title addresses of the claim read back through the claim with the CPU's bytes. With
Windows' own D3D12 the test skips. vexport-hle's xmem tests pass with the switch on and off. Not run in the game.

Where a driving frame's time went (play-1203-132143, world medians 19.5 fps, 11-13 fps while driving with 140-340 MB
of the PC's memory free and ~16,000 page faults a frame): on the submitting thread 15.7 ms of refreshes (29 flushes,
9,032 refreshes of which 7,675 copy nothing), 8.4 ms waiting for the submission lock (held 4.1 ms by synchronous
submissions waiting for flights to land), 7.3 ms for copies in the card's memory, 4.3 ms waiting for flights and
3.7 ms asking the write watch; on the helpers, 1,350 refreshes a frame took 136 MB, 21.5 ms of their time taking the
bytes (much of it written into card memory through the BAR, `VEXPORT_GPU_READ_ONLY_IN_BAR`,
`VEXPORT_GPU_READ_ONLY_WINDOWS_BAR`, both on in that run and not measured) and 7.3 ms in `VirtualProtect` (1,330
calls, 1,955 blocks). `VEXPORT_REGUARD_RUNS`, which joins re-guarding into runs, showed no gain in three runs by turns
(policy.rs). Next by turns: `VEXPORT_SETTLE_UNLOCKED` (the lock wait) and `VEXPORT_GPU_READ_ONLY_WINDOWS_BAR` (the bus).

## Pages held as write-watched memory, the census's upload memory on the card, and card sides at title addresses (2026-12-03)

The rest of `XBOX_UNIFIED_MEMORY_RESEARCH.md` Part 4 that can be built without the game, each behind a switch that is
off. Normal runs are as before.

**4.3, physical pages held as write-watched memory** (`VEXPORT_PAGES_WATCHED=1`; vexport-hle `xmem/watched.rs`). A
mapped physical page is a view of a section, which Windows' write watch cannot report on, so what the title writes
there is found with guards (a fault and `VirtualProtect` per block). With the switch, a run of pages the title maps
with `XMemMapPhysicalPages` that no other address shows is *held*: the placeholder is replaced with write-watched
private memory (`VirtualAlloc2`, `MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH`), the section's bytes are copied in, and
the section's copy is reset (its RAM freed; its commit stays, so at most `VEXPORT_PAGES_WATCHED_MB`, 2048, are held at
once). The run becomes a view of its section again, bytes copied back, when the title unmaps or maps over it, when
one of its pages is mapped at another address (`show`, scatter, aliases), and before DirectStorage or a page window
writes its pages in the section (`write_physical`, `page_window`; pages being written that way are not taken
meanwhile). A move while the title may use the run makes it read-only, then a placeholder, then the view; a thread
that faults in it meanwhile waits in a vectored handler first in the chain and goes on. The GPU side is told a
remapping, so it copies the range again. Not with `VEXPORT_LAZY_PAGES`, `VEXPORT_TITLE_ONE_COPY`,
`VEXPORT_SECTION_WINDOW=0` or Wine.

Tested without the game: four xmem tests (held pages are write-watched and keep their bytes through unmapping and
mapping again; a held page shown at a second address is one page at both; a DirectStorage write moves a held page
back and keeps the title's bytes, and a live page window keeps it from being taken; a thread writing a held page
without pause loses no write while it moves). All 228 vexport-hle tests pass with `VEXPORT_PAGES_WATCHED=1` set for
the whole suite and without it.

Run in the game once (play-1203-162132, Series S, 20 fps cap): a regression, off again. Loading held 20 fps; in
the city frames fell to 1-4 a second (837 ms a frame at the end). 8,192 runs were taken (2.5 GB), 2,051 given back
and 4,486 moved back while mapped: the title maps the same pages again at other addresses constantly, and each move
is told to the GPU side as a remapping, which copies the range again whole: 14,230 refreshes and 12 GB a frame,
928,000 page faults a frame. A held run also gives the GPU side no view (`title_memory_view` is not called for it),
so its write watch is not asked for it either (3.5 GB "checked" a frame). Before this can help, the GPU side must
ask the write watch for held runs, and runs that move should not be taken again (or not be taken at all where the
title shows pages twice).

Redesigned the same day (`watched.rs` `note_mapped`, `promote_due`, `promote`): runs are no longer taken when
mapped. A thread of ours promotes a run only after it has stayed mapped at one address for
`VEXPORT_PAGES_WATCHED_AFTER_MS` (5000), oldest first and at most `VEXPORT_PAGES_WATCHED_TICK_MB` (32) a pass of
half a second, taking the mapping lock for each, so the title's own mapping calls wait at most one run's copy. A page
that went back to its section while mapped is never taken again, so a page is copied to the card again for a move
at most once. Unmapped runs held are freed as before. A held run is private memory the GPU side's unmapping already
forgot as a view, so its write watch is asked from the promotion on. Tested: the six held-page tests (a view until
it has stayed; promoted with its bytes and watched; a bounced page not promoted again; a write into it; writes going
on during a promotion and during a move back), and the whole vexport-hle suite with `VEXPORT_PAGES_WATCHED=1
VEXPORT_PAGES_WATCHED_AFTER_MS=0`, the thread promoting while every other test maps and unmaps, and without it.

Its first game run (play-1203-163855) promoted one 16 MB run 5 s in, during loading, and the title crashed 85 s
later on a null pointer read from its own data. The likely cause, now ruled out: the title's file reads go straight
into title memory, and a read that goes on after `ReadFile` returns (`ERROR_IO_PENDING`) lands in the pages the
kernel locked at its start. Had a run been promoted under such a read, the bytes would land in the section's copy
the promotion gives back, and the title's copy would keep the old bytes. Now `ReadFile`, `fread` and DirectStorage's
reads into memory announce their destination first (`xmem::kernel_target`): those pages are never promoted, a held
run there goes back to its section before the read is made, and a promotion holds the set for its whole length, so
an announced read either comes before it starts or waits for it to end (`kernel_targets_are_never_held`). Whether
this was the crash's cause is not proven: one crash, in one run.

The next run (play-1203-164421) crashed the same way with the read rule in place (one 16 MB run promoted at 5 s, a
null pointer in the title's heap at 0xab5...). Two more holes, both closed:

- **What the GPU side is told.** A promotion is told as a new mapping (`title_memory_unmapping`, then
  `title_memory_remapped`), so the GPU side sends the whole range again from the title's bytes. For memory shaders
  write and that is not copied back (write-combined and shared memory under `VEXPORT_WC_NO_BACK`), that undoes what
  they wrote on the card. Now only runs all of whose memory is CPU-only or GPU read-only by the console's class are
  promoted (`vexport_gpu::title_memory_gpu_never_writes`), where the title's bytes are all there is. The write watch
  is also reset after the copy in, so the GPU side's first asking finds the title's writes only.
- **The title's own `VirtualFree`.** It splits placeholders (`MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`) and frees
  memory through the runtime (`title_virtual_free`). On a view such a call fails and changes nothing; on a held run,
  private memory, it succeeds and throws the bytes away (shown by `the_titles_virtual_free_never_throws_held_bytes_away`,
  which fails without the fix). Now held runs the call touches go back to their section first.

The first 32 promotions are logged with their address, to tell a crash in one from one elsewhere.

The next run (play-1203-165247) did not crash, but fell from 20 to 1.2 fps once runs were promoted. Five runs (10, 1,
2, 16 and 9 MB) lay inside the title's 174 MB heap at 0x6780000, which the GPU side copies as one buffer. That
range became part views, part private runs: the guards refuse it (not all views) and so does the kernel's write watch
(not one allocation). The copy was marked not watched and copied whole 10 times a frame, 1.85 GB a frame. Two fixes:

- A run is not promoted where a title buffer the GPU side knows overlaps it and reaches past it
  (`vexport_gpu::title_memory_buffer_straddles`); its pages are bounced and not asked about again.
- A copy whose range the GPU side cannot watch asks xmem whether held runs are in it
  (`vexport_gpu::title_memory_held_hook`). If they are, xmem's thread moves them back to being views within 50 ms
  and bounces them, and the copy is not marked not watched for good: it is asked again next time.

Bounced pages are now forgotten when their section is dropped, since a later section can get its address.

Play-1203-173959 ran without a crash and without whole copies (16 to 20 fps under `VEXPORT_FPS_CAP=20`), but both
rules turned most runs away: the title's large heaps are GPU-side buffers, and most mapped pages are memory shaders
write. (Its one "held" line was the first run's; that line is said at the 1st and every 4096th, so the total was
not in the log. Now a status line every 10 s gives what is held and the bytes turned away by why.) Two changes:

- **Ranges asked a part at a time** (`VEXPORT_PAGES_WATCHED_PARTS`, on). A GPU-side range that is part held runs,
  part views is asked run by run of the kernel's write watch and part by part of the guards
  (`shadow.rs` `writes_in_parts`, through `vexport_gpu::title_memory_held_runs_hook`). The number that stands is
  the lowest of the parts': a page noted at a higher one is copied once more, never one too few. The straddle rule
  holds only with the switch at 0; the give-back stays for a range the parts cannot answer either.
- **Promotions tell the GPU side the bytes are the same** (`vexport_gpu::title_memory_became_private`), not a
  new mapping. The guards forget the range without telling it written, and name the blocks they did not know
  unwritten (not guarded, or not clean). xmem writes those blocks' pages again as they are, after resetting the
  write watch and with the title's writes still waiting, so the first kernel asking reports them as a guard asking
  would have. Nothing else is sent again. With that, memory shaders write may be promoted too:
  `VEXPORT_PAGES_WATCHED_GPU_WRITTEN=1` (off by default; never with `VEXPORT_INPLACE`, which opens pages by their
  section). A run moved back is still told as a new mapping and sent again whole; move-backs are rare, and the run
  is never taken again.

Tests: `a_range_that_became_private_names_only_the_blocks_not_known_unwritten` (vexport-gpu); the xmem suite with
the switches on and off.

**The crash's cause, found (play-1203-175146).** With both changes 2.1 GB was promoted in a minute (297 runs), and
then three title threads read null pointers at once. New private memory reads as zeros. Between `VirtualAlloc2` and
the end of the copy of the bytes into it, any title thread reading the run read zeros, and took them for pointers:
no fault, so [`handler`] never held it. It is the likely cause of the two crashes before as well, which promoted
rarely read memory and so met it rarely. Now the run is made `PAGE_NOACCESS` (a read faults and waits for the
move), and the process's other threads are suspended while our thread makes it writable and copies the bytes in
(`Paused`: everything asked and allocated before the first is suspended, nothing taken after). Test:
`reads_during_a_promotion_never_see_zeros`, a read from another thread in that moment (it reads 0 without the
fix, the written value with it).

**Copied whole for good again (play-1203-175824).** No crash, 2.5 GB promoted, 20 fps for a minute, then 1.4: the
title's 174 MB heap copied whole 7 times a frame. The parts were never asked (`gpu_asked_in_parts=0`). A GPU-side
asking that meets a run in the middle of its promotion or move back fails: the run is neither a view nor held yet,
or no longer. The give-back hook then found no held run and said so, and the copy was marked not watched for the
rest of the session. Now the hook answers "ask again" for a range a move is going on in
(`an_asking_in_the_middle_of_a_move_is_asked_again`). While xmem's hooks are set, one refresh in 64 of a range
marked not watched asks again, so a range that can be watched is watched again whatever made it fail. The status
line counts both: `gpu_asked_while_moving` and `gpu_gave_up_mb`.

**4.5, upload memory on the card in the census** (vexport-gpu `census.rs`, diagnostics builds). A buffer classed
as the PC's kind (UPLOAD, or CUSTOM L0 write-combine) of 64 KiB or more is mapped once when made, its middle page
read at its speed (`wcwhere.rs`) when `VEXPORT_CENSUS_WHERE=1` (off: the read takes 70 to 180 µs on the thread that makes the buffer), and counted as "the PC's kind that the driver put in the card" when it reads at the
card's speed through the BAR. NVIDIA puts the first ~1.75 GB of such memory in the card.

**4.1, card sides at the title's own GPU addresses** (`VEXPORT_GPU_VA_SAME=1`; `gpuva.rs` `at_title`, shadow.rs
`window_room_for`). The first piece that uses a chosen address: the card side of a window of title memory (the buffer
shaders read, `VEXPORT_WINDOWS_CARD_MB`) is made at the window's own title address, so `Shadow::gpu(address)` gives
the title address back. Title memory is kept in the claim's ranges as with `VEXPORT_GPU_VA_CLAIM`, but nothing is
reserved there (a buffer cannot be made over a reservation; with both switches, this one wins). An address is not
asked for when it is not 64 KiB aligned, lies in a band `refused` keeps out, or overlaps a card side made earlier that
something still holds (one only the bookkeeping holds is let go first). Where the address cannot be had, the buffer
is made where the driver puts it, as before. The address translation itself is unchanged: this makes it the identity
where it can, the ground for binding without lookups. Tested on the card as above
(`card_sides_at_title_addresses_on_the_card`: a buffer at a title address in each range, an overlap and a refused
band not asked, the address had again once let go, the device not removed). Not run in the game; a driver
allocation already at a title address is not known before asking, which is why it is off.

## The audit of 2026-12-01 (issue #1 of this repository)

An outside read-only audit of the unified-memory and Resizable BAR code, at commit `98c633f`. What was taken, and
what was not and why:

Taken:

- **A raw NUL byte in `placement.rs`** (a char literal written with the byte itself, not `'\0'`): replaced by the
  escape, same meaning; tools now read the file as text.
- **`scratch_card` and an integrated GPU** (host.rs): the default now asks `placement::separate_card_memory()` before
  the budget test, so an integrated GPU does not put list scratch in "card memory the CPU maps", which is the PC's
  memory there anyway.
- **`VEXPORT_INPLACE=2` with `VEXPORT_LATE_WAIT`**: the two read stale bytes together and nothing connected them;
  the runtime now warns once at the start when both are set.
- **The free path tells the in-place registry** (item A5): `watch::title_memory_freed` now lets go of what is read in
  place over freed memory and forgets the views there, as the remap path did (`inplace::title_memory_freeing`,
  `views_gone`). Nothing is in place unless `VEXPORT_INPLACE` is on, and then it returns at once.
- **A budget of 0 (as under Wine) falls back to the adapter's sizes** (item B1): `Host::video_memory` uses the
  adapter's dedicated and shared memory sizes where the system says a budget of 0, and says so once in the log, so
  what decides by the budget does not quietly turn off.
- **Doc findings** (items B5 and C): `README-fxceless.md` no longer says "first stage only" of `VEXPORT_INPLACE`; the
  README points to the switch table below; `VEXPORT_LATE_WAITS` is described as what it is.
- **Textures in place, for the subset that can be** (item A3), taken off: `VEXPORT_INPLACE_TEXTURES` (policy.rs
  `InPlaceTextures`, placement, every class, off, not measured yet), only with `VEXPORT_INPLACE` 1 or 2. When a
  host copy is made (resource.rs `hosted`, `in_place_copy`), a texture the title fills whose console layout is the
  host's row-major one is a row-major cross-adapter texture placed in a heap opened on its own title memory
  (inplace.rs `texture_shape`, `rows_match`, `place_texture`, `texture_for`): no staging buffer, hash, detiling or
  upload (texture.rs `upload_from`, `staging`, `unchanged`); the title's CPU writes are in the memory the card
  samples, seen at the next submission, as for buffers in place; a copy into it writes title memory (no zeros
  first, texture.rs `zeros`; no copy-back, texback.rs). Freeing the memory lets the copy go (inplace.rs
  `title_memory_freeing`, resource.rs `in_place_let_go`). The subset, and what decides it:
  - D3D12 allows a texture in such a heap only with the row-major layout, which it allows only for 2D, one level,
    one layer, no MSAA, no depth, not YUV, cross-adapter (the `D3D12_TEXTURE_LAYOUT` reference); shaders may read
    one only where `CrossAdapterRowMajorTextureSupported` is true ("FALSE means the device only supports copy
    operations to and from cross-adapter row-major textures", the `D3D12_FEATURE_DATA_D3D12_OPTIONS` reference).
  - The console's layout must be the host's: linear (every swizzle mode needs detiling), one plane, not
    block-compressed, not a depth format, no view in another format over it (`resource::aliased`), on a 64 KiB line
    (a placed texture's alignment), in private memory committed whole (as for buffers; not view memory), and the
    same rows. The console rounds a linear row up to 256 bytes (addrlib's `HwlComputeSurfaceInfoLinear`); the
    device's rounding is not documented and `GetCopyableFootprints` does not give it (it gives a copy's 256):
    measured once by copying out of placed textures (inplace.rs `row_major_alignment`), the software adapter and
    the RTX 5070 Ti round to 128 bytes, so only rows whose 128-byte rounding is a multiple of 256 are taken (a row
    of 33 bytes is turned down, one of 400 taken).
  - Measured on this PC (2026-12-01): the RTX 5070 Ti says `CrossAdapterRowMajorTextureSupported` false, so on it
    the subset is empty and every texture keeps the staged path (counted "refused" on the in-place line). On the
    software adapter, which samples them, seven textures of seven formats sample bit for bit what the staged path
    samples (Load and bilinear SampleLevel), see the CPU's later writes with no upload, and a copy into one lands in
    its memory (`inplace/texture_tests.rs`). What is left: the subset is empty on a card like this one (copies out
    of such a texture are allowed there, but a copy is what the staged path makes already); where a card samples
    them, a run to say how many of the title's textures are linear single-level 2D in private memory, and whether
    reading them across the bus pays (it did not for buffers).

Taken, off by default, needs hardware to test:

- **The page pool in place where its section is committed** (item A2): `VEXPORT_INPLACE_PAGE_POOL` (policy.rs
  `InplacePagePool`, "not measured yet: needs Wine (a committed page pool) to test"). `xmem` makes the pool's
  sections `SEC_COMMIT` under Wine only and tells the GPU side so (`title_memory_section(.., committed)`); on Windows
  they are `SEC_RESERVE`, which the host refuses, and nothing changes there with the switch on or off. With
  `VEXPORT_INPLACE` on and the switch on, title memory that is one run of a view of a committed section
  (`inplace::pool_run`) is a buffer placed at the view's offset in a heap opened on the whole section, once a section
  (`inplace::place_in_pool`, `OpenExistingHeapFromFileMapping`: the heap is the section's pages, not the view, so the
  title can still unmap and remap, and it locks nothing). The identity problem the code named: a view's bytes change
  when the title maps other pages at its address. The remap, the unmap and the free all reach
  `inplace::title_memory_freeing` (watch.rs `title_memory_changed_outside`, `title_memory_freed`), which lets go what
  is in place over the range from the tables (`shadow::in_place_let_go`) right after the runtime maps, before the
  title's next submission; the next ask places it anew at the pages shown then. A placement that raced a remap (the
  views looked at, then changed before the copy was in the tables) is counted first and then checked against the
  views again (`inplace::still_shows`): if they changed it is dropped, and a remap after the check finds it counted
  and lets it go once the table it goes into is free. What it still assumes, as renderer port 1 does: a list recorded
  before a remap and submitted after reads the pages it was recorded with. Tested on the software adapter with
  sections made committed in the tests (`inplace.rs` `warp_a_view_of_a_committed_section_is_placed_through_the_section`,
  `page_pool_views_are_placed_only_with_the_switch_and_a_committed_section`; `shadow.rs`
  `warp_a_view_in_place_is_let_go_when_the_title_maps_other_pages_there`); whether Wine's D3D12 opens such a heap at
  all is what a run there has to say (the `title memory in place` line counts what was placed and dropped).
- **Cache-coherent UMA** (item A6): `VEXPORT_UMA_COHERENT` (policy.rs `UmaCoherent`, "not measured yet: needs an
  integrated GPU with cache-coherent UMA to test"; `placement::uma_coherent`). Only on
  `HostMemory::Integrated { cache_coherent: true }`, never on a card of its own (there the switch is not even read).
  Taken: the F1 menu's and the stats panel's boxes (`host/menu.rs`, `host/panel.rs`) are copied onto the swap chain's
  buffer straight from the upload buffer the CPU painted, with no buffer in the card's memory and no copy into it in
  between; one upload buffer more keeps the one painted over read frames ago. Left, and why: upload and read-back
  heaps are write-back in the PC's memory there already (checked with `GetCustomHeapProperties` on the software
  adapter, which is such a GPU: `upload_and_read_back_heaps_are_write_back_on_cache_coherent_uma`), so a custom heap
  gains nothing; texture staging would need host textures in a heap the CPU maps and `WriteToSubresource`, which
  writes at once while lists in the air may still sample the texture; capture read-back (diagnostics) is one copy of
  the swap chain's buffer, which the CPU cannot map.

Not taken, on purpose:

- **Turning the in-place ("zero-copy") paths on** (item A1; the page pool, A2, and textures, A3, are taken
  above, off). These are the unified-memory way: the card reads the title's memory where it lies, across the
  bus. Measured here they are slower (6.4 against 20.4 fps with renderer ports 1 and 5, 2026-11-30); the direction
  of this work is the opposite (each kind of memory a home on the PC side, `policy.rs`). The in-place code stays,
  off by default.
- **Splitting wide stores for root UAVs in the PC's memory** (`XBOX_UNIFIED_MEMORY_RESEARCH.md` step 1, Part 4.4).
  Measured 2026-12-03 (RTX 5070 Ti, driver 621.24, `host/wide_store_tests.rs`, 16 MiB of CUSTOM write-back L0, GB/s):
  through a root UAV, `Store4` at a lane's own 16 bytes 0.10, four `Store`s at the same 16 bytes 0.10, four `Store`s
  each contiguous across the lanes 23.2; through a one-view descriptor table, `Store4` 22.9 and four `Store`s 23.1. So
  the slow path is lanes writing more than one dword of their own through a root UAV, whatever the store's width: a
  translator split (written, measured with that test, taken out) changes nothing, and the translator cannot move where
  the title's lanes write. And no title root UAV takes that path by default: `bounded_root_srvs()`
  (`pipeline/host.rs`, on unless `VEXPORT_ROOT_SRV_DIRECT=1`) makes every title root UAV and SRV a one-view table
  (`draw.rs` `root_uav`, `put_table`). The root UAVs left are the runtime's own passes (`SLOT_FAULTS`, the compare,
  hash, send and indirect passes), which write the card's memory or a few dwords. Do not set
  `VEXPORT_ROOT_SRV_DIRECT=1` where a title root UAV can lie in the PC's memory (in place, windows in the PC's memory
  alone, shared copies without a card side). Only NVIDIA was measured.
- **The BAR aperture size** (item B2): in D3D12 `GPUUploadHeapSupported` is only true when the whole of the card's
  memory is visible to the CPU (the GPU upload heaps spec), so a D3D12 path that checks it cannot meet a 256 MiB
  window. The Vulkan runtime's heap-size check stays the reference for the Vulkan side.
- **Porting `VICTORY_WC_BAR`** (item B4): the BAR copies of write-combined buffers were built here instead and
  measured (`VEXPORT_WC_IN_BAR`: almost nothing goes through them, off).

Switches the audit found documented only in code comments:

| Switch | What it does | Default |
|---|---|---|
| `VEXPORT_INPLACE` | the card reads title memory in place: 1 private committed windows, 2 also title buffers (but not big card-memory ones) | 0, off |
| `VEXPORT_INPLACE_MB` | the most title memory in place at once | 4096 |
| `VEXPORT_INPLACE_TEXTURES` | with `VEXPORT_INPLACE`, linear single-level 2D textures in place (a strategy row: policy.rs `InPlaceTextures`) | off |
| `VEXPORT_INPLACE_PAGE_POOL` | with `VEXPORT_INPLACE`, view memory of a committed page pool section (Wine) in place (policy.rs `InplacePagePool`) | off |
| `VEXPORT_TITLE_ONE_COPY` | physical-page sections made `SEC_COMMIT`; GPU read-only copies of their runs read in place (1; 2 also big card buffers; policy.rs `TitleOneCopy`) | off |
| `VEXPORT_UMA_COHERENT` | on an integrated GPU with cache-coherent UMA, the F1 menu and stats panel skip their staging copy (policy.rs `UmaCoherent`) | off |
| `VEXPORT_INPLACE_PROBE` | test the host's support for placed memory at the start | off |
| `VEXPORT_LATE_WAIT` | lists wait for what they read as late as possible (0, 1, 2); not with `VEXPORT_INPLACE=2` | see host.rs `late_stage` |
| `VEXPORT_LATE_WAITS` | not `VEXPORT_LATE_WAIT`: with `=1`, the title's frame waits sleep to the next timer tick, as before a change of 17 ms a frame (`frame.rs`) | off |
| `VEXPORT_SCRATCH_CARD` | list scratch in card memory the CPU maps (1 on, 0 off; unset: with a separate card and a budget of 9 GiB or more) | auto |
| `VEXPORT_WINDOWS_BAR_MB` | the most title memory windows in card memory the CPU maps | 0; the launcher gives 3072 on PCs under 48 GB |
| `VEXPORT_WINDOWS_BAR_LINE` | how full the card may be (percent of its budget) before windows stop going into BAR memory while the PC is short | 86 |
| `VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS` | a new GPU read-only window inside a window made earlier is a buffer placed over its memory, refreshed as it | off |
| `VEXPORT_GPU_READ_ONLY_WINDOWS_BAR` | GPU read-only windows take the windows' BAR line under pressure at all times | off |
| `VEXPORT_SEND_BAR` | sends to copies on the card through BAR memory | off (measured a loss) |
| `VEXPORT_CARD_FIRST` | texture staging, small upload buffers and shared buffers no CPU reads in card memory the CPU maps while the card has room (policy.rs `CardFirst`) | off |
| `VEXPORT_CARD_FIRST_LINE` | with `VEXPORT_CARD_FIRST`, percent of the card's budget it fills up to (never past 4 under the textures' line) | 85 |
| `VEXPORT_CARD_FIRST_MARGIN_MB` | with `VEXPORT_CARD_FIRST`, MB of the card's budget left free under that line | 512 |
| `VEXPORT_DROP_REBUILDABLE_FREE_MB` | with `VEXPORT_DROP_REBUILDABLE`: under this much free physical memory, copies title memory makes again go oldest first | 2048 |
| `VEXPORT_DROP_REBUILDABLE_MB` | with `VEXPORT_DROP_REBUILDABLE`: the most let go in one sweep (0: only the card part) | 1024 |
| `VEXPORT_ALLOCATOR_RETIRE_CALLS` | a host list whose recording took this many title calls or more gets a fresh allocator once it has run (host.rs `allocator_retire_calls`): NVIDIA pools released allocator memory and reuses it, so this keeps only what is in use at once (simulated: 2,619 MB against 332 MB) | off |
| `VEXPORT_DSTORAGE_WORKERS` | DirectStorage workers (unset: one a logical processor); each keeps allocator memory of its own | processors |
| `VEXPORT_HOST_LIST_IDLE_MOST` | how many finished host lists the idle pool keeps (8 to 512; list.rs `idle_most`); each holds the driver's memory for the most it recorded | 512 |
| `VEXPORT_DSTORAGE_COLLECT` | idle DirectStorage workers give their freed buffers back (`mi_collect`, at most every 250 ms a worker; dstorage.rs `work`) | off |
| `VEXPORT_LAZY_PAGES` | physical pages committed on the first access instead of when mapped (vexport-hle `xmem/lazy.rs`; ported from XCL) | off |
| `VEXPORT_WATCH_ANSWER_MOST` | most entries the write watch's answer array offers the kernel a call (watch.rs `answer_most`); 0: the whole range in one call | 8192 |
| `VEXPORT_GPU_VA_CLAIM` | claims the title's GPU address ranges at device creation and keeps xmem's addresses inside them (vexport-gpu `gpuva.rs`); needs Agility SDK 1.618+ | off |
| `VEXPORT_GPU_VA_CLAIM_GB` | with `VEXPORT_GPU_VA_CLAIM`: GiB of the wide claim at 64 GiB (1 to 960) | 64 |
| `VEXPORT_PAGES_WATCHED` | physical pages mapped at one address held as write-watched private memory instead of a section's view (vexport-hle `xmem/watched.rs`) | off |
| `VEXPORT_PAGES_WATCHED_AFTER_MS` | with `VEXPORT_PAGES_WATCHED`: how long a run stays mapped at one address before it is promoted | 5000 |
| `VEXPORT_PAGES_WATCHED_GPU_WRITTEN` | off | `1`: runs of memory shaders write are promoted too (with the same-bytes notice) |
| `VEXPORT_PAGES_WATCHED_PARTS` | on | `0`: no part-at-a-time asking; runs inside larger GPU-side buffers are refused |
| `VEXPORT_PAGES_WATCHED_TICK_MB` | with `VEXPORT_PAGES_WATCHED`: the most MB promoted in one pass (every 500 ms) | 32 |
| `VEXPORT_PAGES_WATCHED_MB` | with `VEXPORT_PAGES_WATCHED`: the most MB held at once (each charged twice to commit) | 2048 |
| `VEXPORT_CENSUS_WHERE` | diagnostics: the census reads a page of each new upload buffer to tell the card's memory from the PC's (`census.rs` `where_probed`) | off |
| `VEXPORT_GPU_VA_SAME` | card sides of title memory windows made at their title GPU address (`gpuva.rs` `at_title`); keeps xmem's addresses in the claim's ranges, reserves nothing; needs Agility SDK 1.618+ | off |

## Sources

- [Xbox Series X specs (GameSpot)](https://www.gamespot.com/articles/xbox-series-x-official-specs-target-performance-an/1100-6474792/)
- [The Xbox Series X Review (AnandTech)](https://www.anandtech.com/show/16217/the-xbox-series-x-review-ushering-in-next-gen/2)
- [D3D12 GPU Upload Heaps spec (Microsoft DirectX-Specs)](https://microsoft.github.io/DirectX-Specs/d3d/D3D12GPUUploadHeaps.html)
- [Effective use of D3D12_HEAP_TYPE_GPU_UPLOAD (GPUOpen)](https://gpuopen.com/learn/using-d3d12-heap-type-gpu-upload/)
- [GPU memory pools in D3D12 (MJP)](https://therealmjp.github.io/posts/gpu-memory-pool)
- [Optimizing DX12 resource uploads with CPU-visible VRAM (NVIDIA)](https://developer.nvidia.com/blog/optimizing-dx12-resource-uploads-to-the-gpu-using-cpu-visible-vram)
- [shadPS4: guest buffer manager](https://shadps4.net/index.php/category/developing)
- [VK_EXT_map_memory_placed (Khronos)](https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_EXT_map_memory_placed.html)
- [Xenia memory architecture (third-party docs)](https://www.mintlify.com/emoose/xenia/architecture/memory)
- [Coherent CPU/GPU memory emulation, Linux kernel list](https://lists.openwall.net/linux-kernel/2019/03/20/701)
- [Improving GPU memory oversubscription performance (NVIDIA)](https://developer.nvidia.com/blog/improving-gpu-memory-oversubscription-performance/)
- [DirectX 12 Do's and Don'ts (NVIDIA)](https://developer.nvidia.com/dx12-dos-and-donts)
- [Recording command lists and bundles (Microsoft)](https://learn.microsoft.com/en-us/windows/win32/direct3d12/recording-command-lists-and-bundles)
- [Practical DX12: programming model and hardware capabilities (AMD GPUOpen)](https://gpuopen.com/wp-content/uploads/2016/03/Practical_DX12_Programming_Model_and_Hardware_Capabilities.pdf)
- [ID3D12PipelineLibrary (Microsoft)](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nn-d3d12-id3d12pipelinelibrary)
- [Residency: budgets, and demotion to the PC's memory as a last resort (Microsoft)](https://learn.microsoft.com/windows/win32/direct3d12/residency)
- [DXGI_QUERY_VIDEO_MEMORY_INFO (Microsoft)](https://learn.microsoft.com/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info)
- [OfferVirtualMemory (Microsoft Learn)](https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-offervirtualmemory)
- [ReclaimVirtualMemory (Microsoft Learn)](https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-reclaimvirtualmemory)
- [Residency in Direct3D 12 (Microsoft Learn)](https://learn.microsoft.com/windows/win32/direct3d12/residency)
- [ID3D12Device1::SetResidencyPriority (Microsoft Learn)](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device1-setresidencypriority)
- [Advanced API performance: memory and resources (NVIDIA)](https://developer.nvidia.com/blog/advanced-api-performance-memory-and-resources)
- [yuzu texture cache: two-pass collection (commit mirror)](https://git.morozoff.pro/aiden/yuzu/commit/9bc85dda5fce187e90cbca4644ebea17cc058d7f)
