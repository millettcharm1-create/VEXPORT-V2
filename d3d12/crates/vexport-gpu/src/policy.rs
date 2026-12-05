//! The memory strategies: every rule that bridges the console's one memory to the PC's two in a way of its own,
//! in one table.
//!
//! The console has one memory that its CPU and GPU both reach; a PC with a card has two, joined by the bus, and
//! this crate keeps copies of title memory on the card in step with it (`docs/unified_memory.md`). For each piece
//! of title memory the GPU reads there are three jobs: **track** what the title's CPU wrote (guards, the write
//! watch), send it **up** into the copies, and bring **back** what shaders wrote, in case the CPU reads it. The
//! console's own class of each block (`crate::memclass`) says which of the three it needs, and the rules that
//! act on that are the strategies here.
//!
//! Before this table each strategy read its own environment variable its own way, in the file that used it
//! (`shadow.rs`, `watch.rs`, `host.rs`, `memclass.rs`); some were on unless `0`, some off unless asked for, some
//! could be switched by `VEXPORT_AB` and some not. Now each is one row of [`TABLE`] and is asked with [`on`],
//! the same way for all: its default, its variable, and `VEXPORT_AB` naming it (diagnostics builds) to switch it
//! by turns in one run. [`log_once`] prints which are on at the start.
//!
//! # Adding a strategy
//!
//! 1. Add a variant to [`Strategy`] and a row to [`TABLE`] at the same index (a test checks the order): the
//!    variable (`VEXPORT_...`), the class it is for, which job it changes ([`Job`]), whether it is on by default,
//!    what it does, and how it was measured ("not measured yet" until a run says).
//! 2. Where the job is done, ask `crate::policy::on(Strategy::YourVariant)`. It is a load of a cached value after
//!    the first call, fit for paths taken thousands of times a frame.
//! 3. Count what it saves on the class cost line (`memclass::cost_line`), so a run shows it.
//! 4. Measure it on and off in one run: `VEXPORT_AB=10,VEXPORT_YOUR_SWITCH` in `vexport-settings.txt`, and compare
//!    the `A/B phase` lines. A new strategy starts off by default; it is turned on once a run shows it pays.

use crate::memclass::Class;
use std::sync::OnceLock;

/// Which of the bridge's jobs a strategy changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Job {
    /// Finding what the title's CPU wrote: guards (protection, faults) and the kernel's write watch.
    Track,
    /// Sending what the CPU wrote into the host copies before a list reads them.
    Up,
    /// Bringing what shaders wrote back into title memory.
    Back,
    /// Where a copy lives, or whether it is kept at all. (The placement switches that take numbers, not on/off,
    /// have no row: `VEXPORT_WINDOW_SHARE`, `VEXPORT_WINDOWS_BAR_MB`, `VEXPORT_SMALL_BUFFER_BLOCK_MB`.)
    Placement,
}

/// The strategies, in the order of [`TABLE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Strategy {
    /// Everything shaders write is copied back (off: nothing is).
    CopyBack,
    /// Shader writes over GPU read-only memory are not copied back.
    GpuReadOnlyNoBack,
    /// Shader writes in big write-combined copies stay on the card.
    WriteCombinedNoBack,
    /// Shader writes over CPU-only memory are not copied back.
    CpuOnlyNoBack,
    /// Blocks wholly in CPU-only memory are neither guarded nor refreshed.
    CpuOnlyUnguarded,
    /// The write watch is not asked about gaps between write-combined ranges.
    WriteCombinedAskTight,
    /// Write-combined copies are asked about and refreshed by the ranges lists read, not their span.
    WriteCombinedAskRanges,
    /// GPU read-only blocks send only the dwords that changed.
    GpuReadOnlySendChanged,
    /// What shaders wrote to copies in the card's memory is compared and fetched by 4 KiB page, not 64 KiB piece.
    CardCompare4K,
    /// New write-combined title buffer copies get their card side in card memory the CPU maps, and refreshes write
    /// it straight.
    WriteCombinedInBar,
    /// GPU read-only blocks the title rewrites often are kept open (no more faults) and compared at refresh, only
    /// what changed going up.
    GpuReadOnlyUploadOnce,
    /// A flush's refreshes that a quick look finds with nothing to copy are set aside on the submitting thread
    /// before any helper thread is woken; a flush with few left runs them itself.
    RefreshEarly,
    /// A PC game's budget for the PC's memory while it is under pressure: idle windows and texture staging go
    /// sooner, and new staging blocks for textures fetched ahead are capped per second.
    PcBudget,
    /// A texture the title fills, behind the guard, with no write seen since the frame's last hash of it, is not
    /// hashed again in that frame.
    TextureBlindOnceAFrame,
    /// A staging buffer made again for a texture the title fills whose last one left it quiet starts past its hot
    /// frames.
    TextureQuietRestart,
    /// A send's runs of whole words go up to a copy in the card's memory in one dispatch a copy, not a copy command
    /// each.
    SendGather,
    /// With the relay, a thread that waits for flights to land for a blocking fence wait or a memory value notes
    /// how far the line goes under the submission lock and waits without it.
    SettleUnlocked,
    /// A submission's one asking of the write watch is made on a thread of its own, in pieces in address order,
    /// while the submitting thread goes on; what reads a range waits for its piece only.
    AskBeside,
    /// A flush's refreshes that ask the guards are joined into runs of touching blocks, each guarded once (one
    /// change of protection a run of written blocks, one note, one publishing) before its refreshes copy.
    ReguardRuns,
    /// With `VEXPORT_INPLACE`, view memory of the page pool whose section was made committed (Wine) is read in
    /// place through a heap opened on the section, and let go when the title maps other pages there.
    InplacePagePool,
    /// On an integrated GPU whose caches see the CPU's writes, the paths that stage for a card of its own skip
    /// the staging copy where D3D12 lets them.
    UmaCoherent,
    /// With `VEXPORT_INPLACE` on, a title texture whose console layout is the host's row-major one (linear, one 2D
    /// level, one layer) is a texture placed over its title memory, read where it lies: no staging, no upload.
    InPlaceTextures,
    /// A guarded block that askings found written at several askings in a row stays open (not made read-only) for
    /// frames that double while it goes on so, told written at every asking.
    GuardStayOpen,
    /// A new big title buffer copy wholly in GPU read-only memory is one buffer in card memory the CPU maps: the
    /// refresh writes title memory straight into it, with no CPU side, no copy on the card and nothing recorded for
    /// it before a submission.
    GpuReadOnlyInBar,
    /// A fetched piece landed through a view of ours leaves out, with one compare, the 4 KiB pages the card did
    /// not change, instead of scanning and merging every page.
    LandPageTest,
    /// The relay's fetch records one copy command per run of pieces that lie one behind the other, not one per
    /// piece.
    FetchJoin,
    /// With the relay, once the pieces of copies in the card's memory to fetch are known, the memory flights may
    /// write no longer holds the rest of what the landing flights declared there, so a wait for a read of it ends.
    WrittenEarly,
    /// A new window wholly in GPU read-only memory that lies inside a window already made is no copy of its own: a
    /// buffer placed over that window's memory, whose refreshes are the larger window's.
    GpuReadOnlyWindowAlias,
    /// A new window wholly in GPU read-only memory goes into card memory the CPU maps up to the windows' line under
    /// memory pressure, whether the PC is under pressure or not.
    GpuReadOnlyWindowsInBar,
    /// A step that writes title memory at a known place flushes the pending refreshes only when one of them reads
    /// what it may change; the others wait for the next flush.
    FlushPutOff,
    /// At a shader write, the pending refreshes of the copies the run of shader writes from there gives to shaders
    /// are done together on the helper threads, not one at a time.
    ShaderWritesTogether,
    /// A submission's refreshes in front of its steps run on the helper threads while the submitting thread goes
    /// through its lists' steps, up to the first step that does work.
    FrontBeside,
    /// A guarded block that askings found written in several of the last frames (not askings in a row) stays open
    /// while frames go on so, told written at every asking, unless it is asked about too often in a frame.
    GuardStayFrames,
    /// The other views of a run of blocks being made read-only are made read-only by runs too, one change of
    /// protection per run of them, not one per block.
    GuardAliasRuns,
    /// An asking that guards view memory holds the guards' lock once, from its look at the range to its changes.
    GuardOneHold,
    /// The title's physical-page sections are made committed, and GPU read-only title memory in one run of one is
    /// read by the card where it lies, through a heap opened on the section: one copy, not a title copy and a host
    /// copy.
    TitleOneCopy,
    /// Host lists that have run are kept for reuse only while fewer than a cap are alive; past it they are let go
    /// with their command allocators.
    HostListCap,
    /// At most so many pipelines are made ahead from the book, in the book's order.
    PipelinesAheadCap,
    /// Pipelines made ahead that the title has not created after a while are let go.
    PipelinesAheadLetGo,
    /// While the card's own budget has room, host buffers the CPU only writes (texture staging, small upload
    /// buffers, shared buffers of copies no CPU reads) go into card memory the CPU maps, not the PC's memory.
    CardFirst,
    /// Host copies of mipped title textures take the card's memory only for the levels the title has filled (not
    /// all zero); the others stay without memory and read zeros, as they hold, until the title fills them.
    TextureLoadedLevels,
    /// While the PC's free memory is under a line, host copies title memory makes again (windows, texture staging)
    /// go oldest first until the shortfall is let go; card sides of windows not used lately go last in line for the
    /// card while it is short.
    DropRebuildable,
    /// Host lists hold a command allocator only while they record and run; once their submission has run it is
    /// reset and goes to a small shared pool, and idle lists hold none.
    SharedAllocators,
    /// Pipeline workers wait for the PC's free physical memory before they make a pipeline (one at least, and
    /// those a draw waits for, always go).
    PipelineMemoryGate,
}

/// One row of [`TABLE`].
pub(crate) struct Row {
    pub(crate) strategy: Strategy,
    /// Its environment variable; `VEXPORT_AB` names it by this too.
    pub(crate) switch: &'static str,
    /// The class it is for (`None`: every class).
    pub(crate) class: Option<Class>,
    pub(crate) job: Job,
    /// On unless its variable is `0` (true), or off unless it is set and not `0` (false).
    pub(crate) on_by_default: bool,
    pub(crate) what: &'static str,
    /// How it was measured, or "not measured yet".
    pub(crate) measured: &'static str,
}

/// Every strategy. Where it is used: the function named in `what`.
pub(crate) static TABLE: [Row; 44] = [
    Row {
        strategy: Strategy::CopyBack,
        switch: "VEXPORT_COPYBACK",
        class: None,
        job: Job::Back,
        on_by_default: true,
        what: "shader writes are declared, compared, fetched and landed at all (shadow.rs copyback)",
        measured: "off against on in one run (2026-12-01, 16 phases each): median 38.2 against 41.5 ms, pairs even",
    },
    Row {
        strategy: Strategy::GpuReadOnlyNoBack,
        switch: "VEXPORT_GPU_READ_ONLY_NO_BACK",
        class: Some(Class::GpuReadOnly),
        job: Job::Back,
        on_by_default: true,
        what: "shader writes over GPU read-only memory are left out of the copy-back (shadow.rs gpu_ro_no_back)",
        measured: "2026-11-29, 23 phases of 3 s: the frame 0.76 +-0.72 ms shorter",
    },
    Row {
        strategy: Strategy::WriteCombinedNoBack,
        switch: "VEXPORT_WC_NO_BACK",
        class: Some(Class::WriteCombined),
        job: Job::Back,
        on_by_default: false,
        what: "shader writes in write-combined copies from VEXPORT_WC_NO_BACK_MIN_KB up stay on the card (shadow.rs wc_no_back; the launcher turns it on)",
        measured: "source fork: gameplay 38.3 -> 33.3 ms a frame; with no size floor cutscenes went near black",
    },
    Row {
        strategy: Strategy::CpuOnlyNoBack,
        switch: "VEXPORT_CPU_ONLY_NO_BACK",
        class: Some(Class::CpuOnly),
        job: Job::Back,
        on_by_default: false,
        what: "shader writes over CPU-only memory are left out of the copy-back (memclass.rs cpu_only_no_back)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::CpuOnlyUnguarded,
        switch: "VEXPORT_CPU_ONLY_UNGUARDED",
        class: Some(Class::CpuOnly),
        job: Job::Track,
        on_by_default: false,
        what: "64 KiB blocks wholly in CPU-only memory are neither guarded nor refreshed (memclass.rs cpu_only_unguarded, watch.rs)",
        measured: "one run, 11 phases each (2026-12-01): left 0 blocks unguarded; the CPU-only guards left (26 faults 0.31 ms, 1.8 MB made read-only 0.29 ms a frame) are other views of pages the GPU reads, kept on purpose; the frame differences were the scene's (on faster in 8 of 21)",
    },
    Row {
        strategy: Strategy::WriteCombinedAskTight,
        switch: "VEXPORT_WC_ASK_TIGHT",
        class: Some(Class::WriteCombined),
        job: Job::Track,
        on_by_default: true,
        what: "a submission's write-watch askings are not joined over write-combined gaps over 2 MiB (watch.rs wc_ask_tight)",
        measured: "one run, 22 pairs: on faster in 15, ~2 ms a frame, ~1 ms on the submitting thread, 210-280 MB a frame less asked",
    },
    Row {
        strategy: Strategy::WriteCombinedAskRanges,
        switch: "VEXPORT_WC_ASK_RANGES",
        class: Some(Class::WriteCombined),
        job: Job::Track,
        on_by_default: false,
        what: "write-combined copies asked about and refreshed by the ranges lists read (host.rs wc_ask_ranges)",
        measured: "one run: split no copy (0 copies a frame), so nothing saved",
    },
    Row {
        strategy: Strategy::GpuReadOnlySendChanged,
        switch: "VEXPORT_GPU_READ_ONLY_SEND_CHANGED",
        class: Some(Class::GpuReadOnly),
        job: Job::Up,
        on_by_default: false,
        what: "written GPU read-only blocks send only the dwords that changed (shadow.rs gpu_ro_send_changed)",
        measured: "one run, 7 phases each: 11 MB a frame less sent, the frame the same (38.6 against 38.5 ms)",
    },
    Row {
        strategy: Strategy::CardCompare4K,
        switch: "VEXPORT_CARD_COMPARE_4K",
        class: None,
        job: Job::Back,
        on_by_default: false,
        what: "the card's compare of what shaders wrote hashes and flags 4 KiB pages, not 64 KiB pieces, so only changed pages are fetched and merged (host.rs CARD_COMPARE with SHIFT 12, card_before; switched only with no compare in the air)",
        measured: "the first runs hung the card (DEVICE_HUNG): the merge read a landed run of touching pages from its first page's place (torn.rs Check::new, fixed: runs cut at the grain). With the fix, one run by turns of 10 s (2026-12-01, 11 and 10 phases): no device loss; 4.8 to 6.8 MB a frame less fetched (write-combined 3.0-4.2, GPU read-only 1.8-2.6), but the frame no shorter (median 39.2 on, 38.0 off; on faster in 7 of 20 pairs): the compare after the lists costs ~16.5 ms of the card against ~3.1 at 64 KiB (2.3 GB, indirect.rs card_compare_at_game_scale)",
    },
    Row {
        strategy: Strategy::WriteCombinedInBar,
        switch: "VEXPORT_WC_IN_BAR",
        class: Some(Class::WriteCombined),
        job: Job::Placement,
        on_by_default: false,
        what: "a new title buffer copy wholly in write-combined memory that gets a card side gets it in card memory the CPU maps (D3D12_HEAP_TYPE_GPU_UPLOAD), and the refresh writes what the title changed straight into it: no copy on the card for it in card_before, which only hashes it again (shadow.rs card_took_runs, card_bar_for; VEXPORT_WC_IN_BAR_MB caps it; decided when a copy is made, so VEXPORT_AB switches only copies made after)",
        measured: "one run always on (2026-12-01, about a minute of the world before the run ended): no device loss; 3,447 write-combined copies, 978 MB, in BAR memory, but only 0.3 MB a frame written straight into them in 14 runs (14 sends a frame saved): the write-combined bytes sent up a frame mostly go elsewhere, so it saves next to nothing"
    },
    Row {
        strategy: Strategy::GpuReadOnlyUploadOnce,
        switch: "VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE",
        class: Some(Class::GpuReadOnly),
        job: Job::Track,
        on_by_default: false,
        what: "a 64 KiB block wholly in GPU read-only memory that faults again within VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE_QUIET frames (4) of its last opening, and that a host copy took as lately, is kept open: no protection and no more faults; it is told written at every asking, as a resting block is, and refreshes compare it with the copy's CPU side and send up only the dwords that changed; once no compare found a change for those frames it is guarded again (watch/keep.rs; watch.rs Guards::rests; shadow.rs take_kept; asked at each asking, so VEXPORT_AB switches it by turns)",
        measured: "one run by turns of 10 s (2026-12-01, 8 phases each): slower in all 15 pairs, median frame 42.8 ms on against 36.5 off, the submitting thread 35.3 against 28.0; copies rose to 285-360 MB a frame. Of ~121 GPU read-only faults a frame, 84 came within 4 frames of the block's last opening (hot) and 37 later: the hot blocks are real, but comparing them at every asking costs more than the faults it saves"
    },
    Row {
        strategy: Strategy::RefreshEarly,
        switch: "VEXPORT_REFRESH_EARLY",
        class: None,
        job: Job::Up,
        on_by_default: false,
        what: "a flush of refreshes that would go to the helper threads whole (more than 256, or every flush of 4 or more with VEXPORT_PORT_GUARD's planning beside) first sets aside, on the submitting thread, those a quick look finds with nothing to copy: the copy's notes, the bits of view memory and the 2 MiB region summary, no walk of the journal's notes (shadow.rs nothing_new_quick, watch.rs nothing_new_quick; true only where the full look says so too); the threads are woken for the rest, and a flush left with under 4 runs them itself, looked at in full first (host.rs Batch::set_aside_early, flush_all, refresh_spans; asked at each flush, so VEXPORT_AB switches it by turns)",
        measured: "one run by turns of 10 s (2026-12-01, 8 and 7 phases): no gain (median 35.0 ms on, 35.9 off; on faster in 6 of 14). The helpers' time a frame was 46-62 ms over 16 flushes (9-12 ms from waking to the join): refreshes that copy 22-37 ms, textures beside them 5-9, those that copy nothing only 4-4.6: the cost is in the refreshes that copy, not the no-ops"
    },
    Row {
        strategy: Strategy::PcBudget,
        switch: "VEXPORT_PC_BUDGET",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "while the PC's memory is under pressure (residency.rs pressured): host copies of windows and staging buffers of textures that nothing holds go after 1 s idle (and 4 frames, as before) instead of ram_idle_ms's 2-5 s (shadow.rs let_go_idle, texture.rs let_go_idle); new staging memory for textures fetched ahead (speculative: deferred and asked again, never one a list needs) is capped at VEXPORT_PC_BUDGET_STAGING_MB_S a second (64; 0: none) while pieces of the blocks already made are still taken (pool.rs staging, texture.rs staging). What a list or slot holds, the bury lag and the 2.5 s rest of pieces are kept (residency/budget.rs; asked at each sweep and growth, so VEXPORT_AB switches it by turns)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::TextureBlindOnceAFrame,
        switch: "VEXPORT_TEXTURE_BLIND_ONCE",
        class: None,
        job: Job::Track,
        on_by_default: false,
        what: "a texture the title fills whose memory the guard watches is hashed at a refresh it saw no write before (its first 64 frames, its turn every eighth frame) once a frame at most: a refresh again in the frame, with no write seen since the frame's hash, leaves it out. A write the guard sees is hashed at the next refresh as before; a texture a hash ever found changed with no write seen (a video's ring) is hashed at every refresh as before; an exact refresh (a bake) always. What it delays: a change made another way than the guard sees, after the frame's hash and before a later list of the same frame, shows at the texture's next look (next frame while it is in its first frames, else its next turn) (texture.rs Last::look; asked at each refresh, so VEXPORT_AB switches it by turns)",
        measured: "not measured yet. The copies line says, with or without it: MB hashed again in a frame with no write seen, the changes such a hash found (what it would delay) and the looks it left out; the gameplay line of 2026-12-01 had 43.7 MB a frame hashed for 1.7 MB changed. Synthetic, one thread, release (texture.rs blind_once_saves_hashes_bench: 3,000 textures of 64 KiB, three lists a frame, 30 written and 12 made again a frame): 177.5 MB hashed a frame in 10.1 ms off, 61.1 MB in 2.6 ms on, 27.9 MB in 2.2 ms with VEXPORT_TEXTURE_QUIET_RESTART too; every write the guard sees is still taken before the next list (every_seen_write_is_taken_before_the_next_list)",
    },
    Row {
        strategy: Strategy::TextureQuietRestart,
        switch: "VEXPORT_TEXTURE_QUIET_RESTART",
        class: None,
        job: Job::Track,
        on_by_default: false,
        what: "a staging buffer made again (its texture's host copy or staging buffer let go idle and asked for again) for a texture the title fills whose last staging buffer was checked under the guard past its 64 hot frames and never found changed with no write seen, of the same memory and no more of it, starts past its hot frames: hashed at its turns (every eighth frame) and at writes the guard sees, as if it had never been let go, not at every refresh for 64 frames. Its first refresh still reads, hashes and detiles it whole (texture.rs QUIET, note_leaving, Last::starting; decided when a staging buffer is made, so VEXPORT_AB switches only those made after)",
        measured: "not measured yet. The copies line says, with or without it: staging buffers made again quiet, the MB they hashed in their first frames, and how many started past them; the memory line of 2026-12-01 had 254,711 host copies let go and 59,043 made again (2,995 MB) since the start. Synthetic, as VEXPORT_TEXTURE_BLIND_ONCE's: 76.8 MB hashed a frame in 4.3 ms on, against 177.5 MB in 10.1 ms off",
    },
    Row {
        strategy: Strategy::SendGather,
        switch: "VEXPORT_SEND_GATHER",
        class: None,
        job: Job::Up,
        on_by_default: false,
        what: "with VEXPORT_SEND_OWN (on by default), the runs of whole words longer than 256 bytes that a submission sends up to a copy in the card's memory go in one dispatch a copy (a group a 4 KiB piece, out of the submission's own memory, where the runs lie as before) instead of a CopyBufferRegion each; runs not of whole words still go as copies, runs up to 256 bytes as pairs (host/send.rs take_from, record_into, GATHER; asked at each take, so VEXPORT_AB switches it by turns; the split of the submitting thread's time for these copies is on the line of our passes over copies in the card's memory, diagnostics builds)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::SettleUnlocked,
        switch: "VEXPORT_SETTLE_UNLOCKED",
        class: None,
        job: Job::Back,
        on_by_default: false,
        what: "with the relay, a thread that waits for flights to land for a blocking fence wait (with descriptor slots and a bake's uploads, which wait that way) or a memory value takes the submission lock only to note how far the line of flights goes (what was sent before it, and a submission being prepared), and waits for that to land without the lock, so the submitting thread prepares and sends meanwhile instead of standing at the lock until everything in the air has landed; what was sent before it still lands, read-backs included, before it goes on (host.rs settle_now, host/waits.rs Line::ticket, landed_through; asked at each settle, so VEXPORT_AB switches it by turns). Diagnostics builds say on the preparing line who held the lock while the submitting thread waited for it",
        measured: "not measured yet in a run. A synthetic model of the lock only, no card (host/waits.rs settle_unlocked_benchmark, release, 2026-12-01: landings of 2 ms, submissions of 0.3 ms, a blocking fence wait every 4 ms): 2,000 submissions in 1.0 s on against 1.8 s off, 0.1 ms on against 0.67-0.72 s off of it at the submission lock",
    },
    Row {
        strategy: Strategy::AskBeside,
        switch: "VEXPORT_ASK_BESIDE",
        class: None,
        job: Job::Track,
        on_by_default: false,
        what: "a submission's one asking of the write watch (watch.rs ask_once) holds its ranges, then hands the kernel askings to a thread of its own in VEXPORT_ASK_BESIDE_PIECES pieces (8) in address order, each noted in the journal and let go as soon as it is answered; the submitting thread goes on to its refreshes, which a flush hands to the threads in the order of their addresses while pieces are pending, and what reads a range (writes, asked) waits for that range's piece only, so the askings run beside the refreshes' copying instead of before it (watch/beside.rs, host.rs refresh_spans; what ends or adds to the standing asking waits for all of it; asked at each asking, so VEXPORT_AB switches it by turns)",
        measured: "not measured in a run yet. Synthetic (release, a 16-thread desktop shared with other builds, 5 refreshing threads, watch/beside.rs ask_beside_benchmark: 48 copies of 3 MiB, ~190 MB asked in 32 kernel askings a submission, 4 threads writing meanwhile): with ~3,100 pages found and ~2.4 MB copied a submission, 1.10-1.26 ms asked before the refreshes against 0.90-1.09 beside them (157 to 213 us less, 14-18%, in five runs); with ~700 pages found and little to copy, -50 to +40 us (nothing to hide the asking behind). Splitting the kernel askings themselves over threads was measured first and does not pay: the kernel makes them one at a time, and with 3,000 pages to reset two to eight threads took 1.7-2.2 ms where one took 0.84",
    },
    Row {
        strategy: Strategy::ReguardRuns,
        switch: "VEXPORT_REGUARD_RUNS",
        class: None,
        job: Job::Track,
        on_by_default: false,
        what: "a flush's refreshes of copies the guards watch whose ranges are not known by their bits are joined, by their 64 KiB blocks of known view memory, into runs of touching blocks, or with only blocks known by their bits between them (4 MiB at most; a run only one refresh wants is left to it); the first refresh of a run to come asks about all of it once, as a refresh's own asking does (the written blocks made read-only by one change of protection per run of them, one note in the journal, one publishing of the bits), the others wait for it and then take what the journal says with no guard of their own; the order of guarding before copying is kept (host/reguard.rs Runs, watch.rs reguard_candidate, reguard_run; host.rs flush_all, refresh_spans; asked at each flush, so VEXPORT_AB switches it by turns)",
        measured: "three runs by turns of 10 s (play-1203-115914, -122543, -132143; world phases of 500+ draws): no gain. Medians on 62.0 / 51.8 / 52.3 ms against off 52.7 / 52.0 / 54.2; p90 on 134.7 / 99.3 / 68.3 against 75.9 / 73.0 / 80.7 (the first two with spikes in on phases). The driving frames of the last run spent 7.3 ms of the helpers' time in VirtualProtect, 1,330 calls for 1,955 blocks, and 2.4 ms waiting for the guards' lock: the blocks a flush re-guards are mostly apart, so runs join few. Left off",
    },
    Row {
        strategy: Strategy::InplacePagePool,
        switch: "VEXPORT_INPLACE_PAGE_POOL",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "with VEXPORT_INPLACE (1: windows, 2: title buffers too), title memory that is one run of a view of a section of the page pool made with SEC_COMMIT (xmem makes it so under Wine only; on Windows it is SEC_RESERVE, which the host refuses, so nothing changes there) is read in place: the section is opened as a host heap once (OpenExistingHeapFromFileMapping: the heap is the section, not a view, so the title stays free to unmap and remap), and a buffer is placed at the view's offset in it. A view's bytes change identity when the title maps other pages at its address: the remap, the unmap and the free let go what is in place over the range (watch.rs title_memory_changed_outside, title_memory_freed; inplace.rs title_memory_freeing, shadow.rs in_place_let_go) before the title's next submission, and a placement that raced a remap is checked against the views after it is counted and dropped if they changed (inplace.rs place_for, pool_run, place_in_pool; decided when a copy is made, so VEXPORT_AB switches only copies made after)",
        measured: "not measured yet: needs Wine (a committed page pool) to test",
    },
    Row {
        strategy: Strategy::UmaCoherent,
        switch: "VEXPORT_UMA_COHERENT",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "on an integrated GPU whose caches see the CPU's writes (placement.rs HostMemory::Integrated { cache_coherent: true }; changes nothing on a card of its own, nor on an integrated GPU without it): the F1 menu's and the stats panel's boxes are copied onto the swap chain's buffer straight from the upload buffer the CPU painted, with no buffer in the card's memory and no copy into it between (host/menu.rs, host/panel.rs Buffers; a fifth upload buffer keeps the one painted last read frames ago; decided when the box's buffers are made). Upload and read-back heaps are write-back there already (D3D12's heap-type equivalents), so a custom heap gains nothing; texture staging and capture read-back are left (placement.rs uma_coherent)",
        measured: "not measured yet: needs an integrated GPU with cache-coherent UMA to test",
    },
    Row {
        strategy: Strategy::InPlaceTextures,
        switch: "VEXPORT_INPLACE_TEXTURES",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "with VEXPORT_INPLACE on (1 or 2), a title texture the title fills whose console layout is the host's row-major one (linear, 2D, one level, one layer, one sample, not block-compressed, not a depth format, no other view in another format over it, starting on a 64 KiB line, rows of the same bytes and pitch as the host's row-major footprint) in private memory committed whole is a row-major cross-adapter texture placed in a heap opened over that memory (OpenExistingHeapFromAddress1), if the card samples such textures (CrossAdapterRowMajorTextureSupported): the card reads the title's bytes where they lie, so the title's CPU writes are seen at the next submission with no staging buffer, hash, detiling or upload, and the title's copies into it land in its memory (no zeros first, no copy-back). Every other texture keeps the staged path (inplace.rs texture_shape, rows_match, place_texture, texture_for; resource.rs in_place_copy; texture.rs upload_from, staging, unchanged, zeros; decided when a host copy is made, so VEXPORT_AB switches only copies made after)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::GuardStayOpen,
        switch: "VEXPORT_GUARD_STAY_OPEN",
        class: None,
        job: Job::Track,
        on_by_default: false,
        what: "a 64 KiB block of view memory that askings found written at VEXPORT_GUARD_STAY_OPEN_STREAK askings in a row (3: every asking copied it anyway) is not made read-only again: it stays open 2 frames, then 4, 8, ... up to VEXPORT_GUARD_STAY_OPEN_FRAMES (32) while each probe after a stay finds it written again, told written at every asking as a resting block is (so no write is missed), and the other views of its page stay open with it; an asking that finds it clean ends its record. Saves a change of protection at each asking of such a block and the title's fault after it (watch/stay.rs keeps_open, asked; watch.rs guard, guard_shared, protect_alias; asked at each asking, so VEXPORT_AB switches it by turns)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::GpuReadOnlyInBar,
        switch: "VEXPORT_GPU_READ_ONLY_IN_BAR",
        class: Some(Class::GpuReadOnly),
        job: Job::Placement,
        on_by_default: false,
        what: "a new title buffer copy wholly in GPU read-only memory that would get a side in the card's memory (cards(), card_limits' least size or more) is instead one buffer in card memory the CPU maps (D3D12_HEAP_TYPE_GPU_UPLOAD, resizable BAR), with no CPU side: a refresh copies what the title wrote straight from title memory into it, one copy where there were two (title memory to the CPU side, and the CPU side to the card on the card, recorded by the submitting thread before each submission), and the copy is in no list of copies sent up (shadow.rs ro_bar_for, gpu_ro_bar_wanted, Shadow::copy_as). Same room as a card side (VEXPORT_CARD_BUFFERS_MB, the card budget's line); VEXPORT_GPU_READ_ONLY_IN_BAR_MB caps it (unset: no cap of its own). Only with VEXPORT_GPU_READ_ONLY_NO_BACK on when it is made; shader writes declared over such a copy are never copied back (the console cannot write GPU read-only memory) and the mapping is never read. What it gives up: as every copy with one side (windows, small title buffers), a refresh for the next submission writes the buffer that submissions in the air read; the title's CPU does not write what they still read, and the console's GPU cannot write such memory (decided when a copy is made, so VEXPORT_AB switches only copies made after)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::LandPageTest,
        switch: "VEXPORT_LAND_PAGE_TEST",
        class: None,
        job: Job::Back,
        on_by_default: true,
        what: "a piece of a copy in the card's memory landed through a view of ours (VEXPORT_LAND_BESIDE) first compares each 4 KiB page of what was fetched with the copy's CPU side, 32 bytes at a time (safecopy.rs differ), and leaves out the pages that are the same: no scan of 8-byte cells for the notes and no merge of them, which found nothing there and stored nothing. Through the title's own address the pages were already compared so (the guard is opened only for those that differ). Title memory, the CPU side and the notes end the same either way, so it is on (land.rs page_test, piece_with; asked at each piece, so VEXPORT_AB switches it by turns; the landing line counts the pages left out)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::FetchJoin,
        switch: "VEXPORT_FETCH_JOIN",
        class: None,
        job: Job::Back,
        on_by_default: true,
        what: "the relay's fetch of the pieces shaders changed in copies in the card's memory records one CopyBufferRegion for each run of pieces that begin in the same copy where the one before ends and lie right behind it in the fetch's memory, not one for each piece (64 KiB, or 4 KiB with VEXPORT_CARD_COMPARE_4K): the same bytes to the same places, fewer commands for the relay's thread to record and the copy queue to run (land.rs joined_fetches; host.rs relay_card_back; asked at each fetch, so VEXPORT_AB switches it by turns; the landing line counts pieces and commands)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::WrittenEarly,
        switch: "VEXPORT_WRITTEN_EARLY",
        class: None,
        job: Job::Back,
        on_by_default: false,
        what: "with the relay: as soon as the thread that lands flights knows which pieces of copies in the card's memory it fetches for the flights it lands (the compare's flags, after the card ran them), the title memory flights may write (the line's written ranges, which a submission that reads title memory waits on: VEXPORT_RELAY=2's waits for reads, memory values, the steps done on the card) keeps of those flights' declared writes to such copies only the pieces fetched; what they declared in copies in the PC's memory and in textures read back stays, as do the flights still on the card, and waiters look again at once. A read of title memory that a landing flight was declared to write but did not change goes on while the fetch and merge run, not after the whole landing (host/waits.rs narrowed; host.rs relay_land, relay_card_back; asked at each landing, so VEXPORT_AB switches it by turns; the waits line counts the narrowings and the MB let go). Off by default: it lets submissions be prepared earlier, resting on the compare's flags as the copy-back already does",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::GpuReadOnlyWindowAlias,
        switch: "VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS",
        class: Some(Class::GpuReadOnly),
        job: Job::Up,
        on_by_default: false,
        what: "a new window of title memory outside buffers wholly in GPU read-only memory (crate::memclass), made while VEXPORT_GPU_READ_ONLY_NO_BACK is on, that lies wholly inside a window made earlier whose buffer was placed in a heap of ours (windows made while this is on: shared buffers in the small buffers' blocks, and windows in card memory the CPU maps, each then in a heap of its own) is no copy of its own: its buffer is placed over the larger window's memory at its offset (the same bytes), and its refreshes, the asks whether they copy anything and the guards' hints are the larger window's (shadow/ro_windows.rs alias_for, Shadow::update). Overlapping windows (1 MiB grid with tails) took the same title bytes once for each window holding them and kept them in memory once for each; now the bytes inside are taken once (a later refresh of the same bytes finds nothing written since) and kept once. Shader writes declared over it are left out (the console cannot write GPU read-only memory). The larger window stays as long as one placed over it does. Decided when a window is made, so VEXPORT_AB switches only windows made after; the window line counts them, their MB, those turned down and the MB their refreshes copied. Off: buffers placed over memory another buffer is placed over (allowed for buffers) are new here",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::GpuReadOnlyWindowsInBar,
        switch: "VEXPORT_GPU_READ_ONLY_WINDOWS_BAR",
        class: Some(Class::GpuReadOnly),
        job: Job::Placement,
        on_by_default: false,
        what: "a new window of title memory outside buffers wholly in GPU read-only memory goes into card memory the CPU maps (VEXPORT_WINDOWS_BAR_MB, which must be set and counts it) up to the line windows have while the PC's memory is under pressure (VEXPORT_WINDOWS_BAR_LINE, or 4 below the textures' line), also while it is not (the line is 80 then for other windows): such a window only goes up (no shader writes it, so no snapshot or compare reads the mapping), and in the card's memory it is not the PC's, which the title then has for itself; the refresh writes it as it wrote the PC's memory (shadow.rs window_mapped_for, shadow/ro_windows.rs line_for). Past the line or the MB the window is the PC's as before. Decided when a window is made; the window line counts those placed so",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::FlushPutOff,
        switch: "VEXPORT_FLUSH_PUT_OFF",
        class: None,
        job: Job::Up,
        on_by_default: false,
        what: "with the submission's one asking (VEXPORT_ASK_ONCE), a step that writes title memory at a known place (a title's buffer copy done on the CPU, a copy at its place) flushes the refreshes gathered before it only if one of them reads a byte of what it may write (written_places: its bytes and every page the title shows them at; too many places: all are flushed, as before); else they stay pending, and the next flush does them with the refreshes gathered after the write: fewer, larger flushes, each a fork and join of the helper threads less. A pending refresh is of title bytes the write did not change, so it copies the same bytes later; one of a copy gathered before such a write that a later refresh of the copy would widen over what was written is flushed first, with all others (host.rs Batch::title_written_at, put_off, add; asked at each write, so VEXPORT_AB switches it by turns; the preparing line's flush scheduling line counts writes that put a flush off, refreshes carried, and flushes made because a refresh read what was written)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::ShaderWritesTogether,
        switch: "VEXPORT_SHADER_WRITES_TOGETHER",
        class: None,
        job: Job::Up,
        on_by_default: false,
        what: "at a step that gives a range of a copy to shaders (the preparing line's refreshes one at a time before shader writes), the pending refreshes of every copy that the run of such steps from there gives to shaders (up to the first step that is neither that, a refresh, a fill nor a texture: nothing in the run writes title memory or runs code) are done together on the helper threads when two or more are pending, not each alone on the submitting thread at its own step; each copy's step then finds its refresh done, refreshes only what was gathered for it since, and snapshots as before. Title memory does not change within the run, so each copy gets the same bytes, and a copy's refresh still comes before its own snapshot (host.rs Batch::flush_together, shader_write_run, run_deferred; asked at each shader write, so VEXPORT_AB switches it by turns)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::FrontBeside,
        switch: "VEXPORT_FRONT_BESIDE",
        class: None,
        job: Job::Up,
        on_by_default: false,
        what: "the refreshes a submission makes in front of its steps (VEXPORT_REFRESH_FRONT, or with VEXPORT_JOIN_PARTS), when handed to the helper threads, run there while the submitting thread goes on through its lists' steps; it joins them (runs what no helper took, waits for the rest) before the first step that does work: a title's buffer copy, a fill done, a copy at its place, a step of ours, a shader write's refresh and snapshot, a texture or plane brought up, the last flush, or anything else the batch does. Until then it only gathers refreshes and textures, so nothing it does reads a copy being refreshed or writes title memory (host.rs Batch::refresh_spans, settle_beside; shadow.rs wide_each_begin; asked at each submission's front, so VEXPORT_AB switches it by turns; the flush scheduling line gives the submitting thread's time beside and its wait at the join)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::GuardStayFrames,
        switch: "VEXPORT_GUARD_STAY_FRAMES",
        class: None,
        job: Job::Track,
        on_by_default: false,
        what: "a 64 KiB block of view memory that askings found written (opened by a fault of the title's since it was made read-only) in VEXPORT_GUARD_STAY_FRAMES_WRITTEN (3) of the last VEXPORT_GUARD_STAY_FRAMES_WINDOW (4) frames, and asked about at most VEXPORT_GUARD_STAY_FRAMES_ASKINGS (4) times in the frame before, is not made read-only again: it stays open 2 frames, then 4, 8, ... up to VEXPORT_GUARD_STAY_OPEN_FRAMES (32), told written at every asking as a resting block is (so no write is missed), with the other views of its page. A clean asking does not end its record (a block written once a frame and asked about several times is found clean between: that ended 116 records a frame of VEXPORT_GUARD_STAY_OPEN's askings in a row); frames with no write found do. A stay ends at once, the block made read-only again (a probe), at an asking past the askings' bound in a frame (each asking of an open block copies it whole); a block found written again in the frame of its probe or the next stays open again at once, twice as long. Saves a change of protection and the title's fault after it per frame of such a block, for at most the askings' bound of whole copies a frame (watch/stay.rs Record::found_written_in_frames; watch.rs guard, guard_shared, protect_alias; supersedes VEXPORT_GUARD_STAY_OPEN while on; asked at each asking, so VEXPORT_AB switches it by turns)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::GuardAliasRuns,
        switch: "VEXPORT_GUARD_ALIAS_RUNS",
        class: None,
        job: Job::Track,
        on_by_default: true,
        what: "the other views of the pages of blocks an asking makes read-only (the CPU-only class's guards are such views) are made read-only by runs of touching blocks, one VirtualProtect per run, where one VirtualQuery finds the whole run in one region (one view, committed, read-write); anything else block by block as before. The same blocks end read-only and noted the same, before the asking returns, so nothing the title writes is seen otherwise (watch.rs cover, alias_runs; asked at each asking, so VEXPORT_AB switches it by turns)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::GuardOneHold,
        switch: "VEXPORT_GUARD_ONE_HOLD",
        class: None,
        job: Job::Track,
        on_by_default: true,
        what: "with renderer port #6, an asking of view memory that finds blocks written and no hole to look at keeps the guards' lock (shared) from its look at the range to the end of its changes of protection, instead of letting it go and taking it again: one wait behind a thread that holds or waits to hold the lock alone where there were two; what it looked at cannot change between (watch.rs guard, guard_shared; asked at each asking, so VEXPORT_AB switches it by turns)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::TitleOneCopy,
        switch: "VEXPORT_TITLE_ONE_COPY",
        class: Some(Class::GpuReadOnly),
        job: Job::Placement,
        on_by_default: false,
        what: "the title's physical-page sections (xmem.rs XMemAllocatePhysicalPages, whole_sections) are made with SEC_COMMIT on Windows too (the whole section charged to the commit limit when made, RAM only when touched; reserved as before where the charge is refused), so the card can open one as a heap (OpenExistingHeapFromFileMapping: the heap is the section, it locks nothing). A new window or title buffer copy wholly GPU read-only (crate::memclass) that is one run of a view of such a section is then a buffer placed at the view's offset in the section's heap (inplace/one_copy.rs one_copy_for; inplace.rs place_in_pool): no host copy, no refresh, no guard, no copy-back; the title's CPU writes are in what the card reads at its next submission, as on the console. Only with VEXPORT_GPU_READ_ONLY_NO_BACK on (shader writes over such memory are never copied back); the big title buffers that get a side in the card's memory only with the switch at 2 (they are then read across the bus at every use); everything else is copied as before (private memory, scattered pages, other classes). Remaps and frees let it go as the page pool's placements are let go (inplace.rs title_memory_freeing). The sections' kind is decided once at the start (ever_on); which copies are placed is decided when each is made, so VEXPORT_AB switches only copies made after. The one-copy line (with the memory lines in diagnostics builds; with the in-place line every 10 s otherwise) gives MB served in place against MB still copied",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::HostListCap,
        switch: "VEXPORT_HOST_LIST_CAP",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "a host list (a command allocator and a command list of the driver's) whose submission has run is kept for the next one (list.rs IDLE, up to 512, and IDLE_CLOSED, up to 96) only while fewer than VEXPORT_HOST_LIST_CAP_N (1024; 128 to 65536) host lists are alive; past it the list is let go at once with its allocator, and the idle ones put by longest ago go first until the count is under the cap. An allocator never gives back what its list once recorded, so every list kept holds the most it ever took. Title lists and lists in flight are not bounded (each title list holds one host list for its next reset); the cap bounds the spares. What it costs: lists made anew when a burst wants more than the cap left spare (list.rs recycle, over_cap; asked at each recycle, so VEXPORT_AB switches it by turns; the memory line of host lists says alive, idle, closed, spare preludes and let go by the cap)",
        measured: "not measured yet. Before it: about 1,700 host lists alive on the 32 GB RTX 5070 Ti (2026-12-01), with some 10 GB of private memory nothing the runtime counts explains; 632 of them are made by the title at its start (run 69), 0.68 MB of private memory each when made",
    },
    Row {
        strategy: Strategy::PipelinesAheadCap,
        switch: "VEXPORT_PIPELINES_AHEAD_CAP",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "with VEXPORT_PIPELINES_AHEAD=1, at most VEXPORT_PIPELINES_AHEAD_MOST (1500) pipelines of the early list are rebuilt from the book and handed to the workers at the start, in the book's order (the order the title first created them in, so its loading's first); the rest are made as before, when the title creates them (pipeline/ahead.rs begin; decided once at the start, so VEXPORT_AB does not switch it)",
        measured: "not measured yet. Before it: 4,800-5,000 host pipelines alive with the launcher's VEXPORT_PIPELINES_AHEAD=1 (2026-12-01); what a pipeline holds in the driver is not measured yet",
    },
    Row {
        strategy: Strategy::PipelinesAheadLetGo,
        switch: "VEXPORT_PIPELINES_AHEAD_LET_GO",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "with VEXPORT_PIPELINES_AHEAD=1, a pipeline made ahead that the title has not created VEXPORT_PIPELINES_AHEAD_LET_GO_S (180; 30 to 3600) seconds after the ahead thread handed them out is let go, with its host pipeline (nothing bound it: only the title's own pipelines are bound, and those are taken out of the ahead table when created); when the title creates it later, it is made as without the switch (loaded from the pipeline library on disk in milliseconds, or compiled again). Those known to take long (slow-pipelines.txt; on NVIDIA none of them is in the library, their static samplers) are kept unless VEXPORT_PIPELINES_AHEAD_LET_GO_SLOW=1. The title's own host pipelines are never let go here (pipeline/ahead.rs let_go; decided by the ahead thread at its sweeps, so VEXPORT_AB does not switch it)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::CardFirst,
        switch: "VEXPORT_CARD_FIRST",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "while the card's own budget has room (residency/budget.rs card_first_room: the card's use as QueryVideoMemoryInfo counts it, plus the new bytes, plus VEXPORT_CARD_FIRST_MARGIN_MB (512), under VEXPORT_CARD_FIRST_LINE percent of its budget (85; never past 4 under the textures' line)), host memory the CPU only writes is made in card memory the CPU maps (D3D12_HEAP_TYPE_GPU_UPLOAD, resizable BAR) instead of the PC's: blocks of texture staging (pool.rs staging: a pool of card blocks beside the PC's), blocks of small upload buffers (pool/small.rs: upload buffers of up to 4 MiB; upload memory is write-combined already, so the CPU's way of using it does not change), and shared buffers of host copies no CPU reads (memclass.rs card_first_shared_wanted, pool/small.rs card_first_shared): windows outside buffers (no shader is declared to write one, as VEXPORT_WINDOWS_BAR_MB already counts on) and title buffer copies wholly in GPU read-only memory while VEXPORT_GPU_READ_ONLY_NO_BACK is on and neither VEXPORT_GPU_READ_ONLY_SEND_CHANGED nor VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE can be. What the CPU reads back (copies shaders write, compared and fetched on the CPU) stays the PC's. Once the card's use passes the line it is tight until it is 5 points under it again (looked at once a second, pool.rs room): no new card memory for these and no empty card block kept, so the blocks drain back as their pieces go and new pieces are the PC's; live buffers are not moved. Decided when a block or buffer is made, so VEXPORT_AB switches only those made after; the residency line counts the MB placed so, alive, and turned down",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::TextureLoadedLevels,
        switch: "VEXPORT_TEXTURE_LOADED_LEVELS",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "a title texture the title places in memory and fills (2D, one layer, more than one level, VEXPORT_LEVELS_MIN_KB or more, on a card of tiled resources tier 2) is a reserved texture given the card's memory level by level (tiles.rs, as with VEXPORT_LEVELS_ON_DEMAND=1, which this turns on for the run), also when all its memory is mapped and its own; and a level the title holds whose bytes are all zero at the detiling (mapped, not loaded yet) gets no tiles: unbacked it reads zeros, the bytes it holds, so no view is moved for it (tiles.rs Tiled::uploaded_on, empty). Its tiles come at the first upload after the title fills it, in the submission-time step ahead of the copy, as for any level on demand; tiles are not taken back while the host copy lives (texture.rs Staging::zero_levels, detile; resource.rs hosted). The reserved kind is decided when a host copy is made, the empty levels at each detiling, so VEXPORT_AB switches the second by turns and the first only for copies made after. With or without it the memory lines count the host texture bytes of levels found all zero at their last upload (resource.rs UNLOADED), and the tiles line the bytes left without tiles for it",
        measured: "not measured yet. Reported by another port of the same title (victory-fork): more than half its texture memory was for levels the game had not loaded yet; whether such levels are zeros or old bytes in this title is not measured yet",
    },
    Row {
        strategy: Strategy::DropRebuildable,
        switch: "VEXPORT_DROP_REBUILDABLE",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "at each sweep (host.rs sweep, once a second, after the usual letting go), while the PC's free physical memory is under VEXPORT_DROP_REBUILDABLE_FREE_MB (2048): of the windows of title memory outside buffers and the staging buffers of textures that the usual sweep could let go but for their idle time (nothing holds them; unused 0.5 s and 4 frames), those used longest ago go first, whatever the kind, until the shortfall to the line and 512 MB more is let go or VEXPORT_DROP_REBUILDABLE_MB (1024) is; windows shaders were declared to write, with a copy-back pending, in place, placed over another or in card memory the CPU maps stay. The next use makes them again from title memory by the usual paths, counted on the residency line (bytes let go and made again, by kind). While the card's use is 90 % of its budget or more, the card sides of windows not asked for in 2 s get D3D12_RESIDENCY_PRIORITY_MINIMUM, and NORMAL again once asked for; nothing is evicted (residency/drop.rs, shadow/rebuild.rs, texture/rebuild.rs; asked at each sweep, so VEXPORT_AB switches it by turns)",
        measured: "not measured yet",
    },
    Row {
        strategy: Strategy::SharedAllocators,
        switch: "VEXPORT_SHARED_ALLOCATORS",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "command allocators are the recording's, not the host list's (host/allocators.rs): a host list takes one from a shared pool (or a new one) when it is opened for recording and holds it while it records, is closed and is in flight; once its submission has run (list.rs recycle, only for submissions waited for: the fence passed) or if it never ran, the allocator is reset and goes back to the pool, and the list waits idle, closed, holding none (list.rs IDLE; IDLE_CLOSED is not used), to be reset later on any allocator; one submitted while it holds none (the title submits a list again without a reset) is opened on an allocator and closed empty first (host.rs HostList::runnable: what it recorded before its allocator went back is refused by the driver, a device removed for an invalid call, session play-1202-213706). The pool keeps at most VEXPORT_SHARED_ALLOCATORS_KEEP (256; 8 to 4096) allocators and VEXPORT_SHARED_ALLOCATORS_CALLS (2,000,000) title calls' worth of them (the most calls one recording put into each stands for its size: what the driver holds per call is not measured yet); past either the largest go first, and those not taken for 30 s go; a quarter of both while the PC is short of memory. An allocator goes into the pool only from where the path without the switch resets it already, so nothing taken from it can hold work that runs. Lists of ours that are never let idle (copy lists, bakes) hold the one they took, as they held their own. Preludes keep their own allocators (their pool, VEXPORT_PRELUDE_POOL). Decided once at the start, so VEXPORT_AB does not switch it; the command allocator line (with the memory lines in diagnostics builds) gives allocators alive, pooled, held by lists and made a second",
        measured: "not measured yet. Before it (session play-1202-175944, RTX 5070 Ti 16 GB, 32 GB RAM): 803 write-combined private allocations of 32 MB (8.4 GB) and 47 of 64 MB (3 GB) that no count of the runtime's explains, going with the host lists alive (~1,750; 5,000-6,600 with VEXPORT_HOST_LIST_CAP, private memory 9 GB higher), each holding an allocator of its own",
    },
    Row {
        strategy: Strategy::PipelineMemoryGate,
        switch: "VEXPORT_PIPELINE_MEMORY_GATE",
        class: None,
        job: Job::Placement,
        on_by_default: false,
        what: "VEXPORT_PIPELINE_MEMORY_GATE=<GB>: a pipeline worker (pipeline/make.rs) waits before making a host pipeline until the PC's free physical memory is <GB> plus 1 GB for each pipeline being made (pipeline/gate.rs); one is always let through when none is being made, up to 4 that a draw or a pass over the screen waits for, and any after 60 s. After xcl's wait_for_memory (gpu/recomp/dxc.rs: 6 GB of free commit, 1 GB more a compile), here on physical memory, which ran out on this PC while commit stayed free. Read once at the start",
        measured: "not measured yet. Before it (session play-1202-040835, RTX 5070 Ti 16 GB, 32 GB RAM): free memory 15.7 -> 2.4 GB in the first minute while ~5,000 pipelines were made ahead; every crash seen came with under 1 GB free",
    },
];

/// Whether a strategy is on now: its variable once (on unless `0`, or off unless set and not `0`, as its row
/// says); in diagnostics builds, `VEXPORT_AB` naming it decides it by turns.
pub(crate) fn on(strategy: Strategy) -> bool {
    static READ: [OnceLock<Read>; TABLE.len()] = [const { OnceLock::new() }; TABLE.len()];
    match *READ[strategy as usize].get_or_init(|| read(&TABLE[strategy as usize])) {
        Read::Fixed(on) => on,
        #[cfg(feature = "diagnostics")]
        Read::ByTurns(bit) => crate::ab::on(bit),
    }
}

/// Whether a strategy can be on at some time in this run: on by its variable, or switched by `VEXPORT_AB`. For
/// what has to be made ready once, ahead of the first use (a pipeline, a bigger buffer).
pub(crate) fn ever_on(strategy: Strategy) -> bool {
    let row = &TABLE[strategy as usize];
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit(row.switch).is_some() {
        return true;
    }
    setting_on(row.on_by_default, std::env::var(row.switch).ok().as_deref())
}

#[derive(Clone, Copy)]
enum Read {
    Fixed(bool),
    #[cfg(feature = "diagnostics")]
    ByTurns(u32),
}

fn read(row: &Row) -> Read {
    #[cfg(feature = "diagnostics")]
    if let Some(bit) = crate::ab::bit(row.switch) {
        return Read::ByTurns(bit);
    }
    Read::Fixed(setting_on(row.on_by_default, std::env::var(row.switch).ok().as_deref()))
}

/// A strategy's setting: unset is its default, `0` off, anything else on.
fn setting_on(on_by_default: bool, value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None => on_by_default,
        Some("0") => false,
        Some(_) => true,
    }
}

/// Logs the table once: each strategy, on or off, and its switch.
pub(crate) fn log_once() {
    static SAID: OnceLock<()> = OnceLock::new();
    SAID.get_or_init(|| {
        let rows: Vec<String> = TABLE
            .iter()
            .map(|r| {
                let class = r.class.map_or("all".to_owned(), |c| format!("{c:?}"));
                format!("{} {} ({class}, {:?})", r.switch, if on(r.strategy) { "on" } else { "off" }, r.job)
            })
            .collect();
        tracing::info!("memory strategies (policy.rs, docs/unified_memory.md): {}", rows.join("; "));
        for r in &TABLE {
            tracing::debug!(switch = r.switch, what = r.what, measured = r.measured, "memory strategy");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{Strategy, TABLE, setting_on};

    /// Each row stands at its strategy's index, with a switch of its own.
    #[test]
    fn the_table_is_in_the_order_of_the_strategies() {
        for (i, row) in TABLE.iter().enumerate() {
            assert_eq!(row.strategy as usize, i, "{} is not at its index", row.switch);
            assert!(row.switch.starts_with("VEXPORT_"), "{}", row.switch);
            assert!(!row.what.is_empty() && !row.measured.is_empty(), "{}", row.switch);
        }
        let mut names: Vec<&str> = TABLE.iter().map(|r| r.switch).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), TABLE.len(), "two rows share a switch");
        assert_eq!(TABLE[Strategy::GpuReadOnlySendChanged as usize].switch, "VEXPORT_GPU_READ_ONLY_SEND_CHANGED");
        let fine = &TABLE[Strategy::CardCompare4K as usize];
        assert_eq!((fine.switch, fine.on_by_default, fine.class), ("VEXPORT_CARD_COMPARE_4K", false, None));
        let once = &TABLE[Strategy::GpuReadOnlyUploadOnce as usize];
        assert_eq!(
            (once.switch, once.on_by_default, once.class, once.job),
            ("VEXPORT_GPU_READ_ONLY_UPLOAD_ONCE", false, Some(crate::memclass::Class::GpuReadOnly), super::Job::Track)
        );
        let bar = &TABLE[Strategy::WriteCombinedInBar as usize];
        assert_eq!(
            (bar.switch, bar.on_by_default, bar.class, bar.job),
            ("VEXPORT_WC_IN_BAR", false, Some(crate::memclass::Class::WriteCombined), super::Job::Placement)
        );
        let budget = &TABLE[Strategy::PcBudget as usize];
        assert_eq!(
            (budget.switch, budget.on_by_default, budget.class, budget.job, budget.measured),
            ("VEXPORT_PC_BUDGET", false, None, super::Job::Placement, "not measured yet")
        );
        let unlocked = &TABLE[Strategy::SettleUnlocked as usize];
        assert_eq!(
            (unlocked.switch, unlocked.on_by_default, unlocked.class, unlocked.job),
            ("VEXPORT_SETTLE_UNLOCKED", false, None, super::Job::Back)
        );
        let beside = &TABLE[Strategy::AskBeside as usize];
        assert_eq!(
            (beside.switch, beside.on_by_default, beside.class, beside.job),
            ("VEXPORT_ASK_BESIDE", false, None, super::Job::Track)
        );
        let early = &TABLE[Strategy::RefreshEarly as usize];
        assert_eq!(
            (early.switch, early.on_by_default, early.class, early.job),
            ("VEXPORT_REFRESH_EARLY", false, None, super::Job::Up)
        );
        let once = &TABLE[Strategy::TextureBlindOnceAFrame as usize];
        assert_eq!(
            (once.switch, once.on_by_default, once.class, once.job),
            ("VEXPORT_TEXTURE_BLIND_ONCE", false, None, super::Job::Track)
        );
        let quiet = &TABLE[Strategy::TextureQuietRestart as usize];
        assert_eq!(
            (quiet.switch, quiet.on_by_default, quiet.class, quiet.job),
            ("VEXPORT_TEXTURE_QUIET_RESTART", false, None, super::Job::Track)
        );
        let gather = &TABLE[Strategy::SendGather as usize];
        assert_eq!(
            (gather.switch, gather.on_by_default, gather.class, gather.job, gather.measured),
            ("VEXPORT_SEND_GATHER", false, None, super::Job::Up, "not measured yet")
        );
        let pool = &TABLE[Strategy::InplacePagePool as usize];
        assert_eq!(
            (pool.switch, pool.on_by_default, pool.class, pool.job, pool.measured),
            ("VEXPORT_INPLACE_PAGE_POOL", false, None, super::Job::Placement, "not measured yet: needs Wine (a committed page pool) to test")
        );
        let uma = &TABLE[Strategy::UmaCoherent as usize];
        assert_eq!(
            (uma.switch, uma.on_by_default, uma.class, uma.job),
            ("VEXPORT_UMA_COHERENT", false, None, super::Job::Placement)
        );
        let runs = &TABLE[Strategy::ReguardRuns as usize];
        assert_eq!(
            (runs.switch, runs.on_by_default, runs.class, runs.job),
            ("VEXPORT_REGUARD_RUNS", false, None, super::Job::Track)
        );
        assert!(runs.measured.starts_with("three runs"));
        let stay = &TABLE[Strategy::GuardStayOpen as usize];
        assert_eq!(
            (stay.switch, stay.on_by_default, stay.class, stay.job, stay.measured),
            ("VEXPORT_GUARD_STAY_OPEN", false, None, super::Job::Track, "not measured yet")
        );
        let textures = &TABLE[Strategy::InPlaceTextures as usize];
        assert_eq!(
            (textures.switch, textures.on_by_default, textures.class, textures.job, textures.measured),
            ("VEXPORT_INPLACE_TEXTURES", false, None, super::Job::Placement, "not measured yet")
        );
        let ro_bar = &TABLE[Strategy::GpuReadOnlyInBar as usize];
        assert_eq!(
            (ro_bar.switch, ro_bar.on_by_default, ro_bar.class, ro_bar.job, ro_bar.measured),
            ("VEXPORT_GPU_READ_ONLY_IN_BAR", false, Some(crate::memclass::Class::GpuReadOnly), super::Job::Placement, "not measured yet")
        );
        // The copy-back's: two pure cost cuts on, the change of when waits end off.
        for (strategy, switch, on) in [
            (Strategy::LandPageTest, "VEXPORT_LAND_PAGE_TEST", true),
            (Strategy::FetchJoin, "VEXPORT_FETCH_JOIN", true),
            (Strategy::WrittenEarly, "VEXPORT_WRITTEN_EARLY", false),
        ] {
            let row = &TABLE[strategy as usize];
            assert_eq!(
                (row.switch, row.on_by_default, row.class, row.job, row.measured),
                (switch, on, None, super::Job::Back, "not measured yet")
            );
        }
        // The GPU read-only windows': both off until a run shows them.
        for (strategy, switch, job) in [
            (Strategy::GpuReadOnlyWindowAlias, "VEXPORT_GPU_READ_ONLY_WINDOW_ALIAS", super::Job::Up),
            (Strategy::GpuReadOnlyWindowsInBar, "VEXPORT_GPU_READ_ONLY_WINDOWS_BAR", super::Job::Placement),
        ] {
            let row = &TABLE[strategy as usize];
            assert_eq!(
                (row.switch, row.on_by_default, row.class, row.job, row.measured),
                (switch, false, Some(crate::memclass::Class::GpuReadOnly), job, "not measured yet")
            );
        }
        // The submitting thread's refresh scheduling: all off until a run says.
        for (strategy, switch) in [
            (Strategy::FlushPutOff, "VEXPORT_FLUSH_PUT_OFF"),
            (Strategy::ShaderWritesTogether, "VEXPORT_SHADER_WRITES_TOGETHER"),
            (Strategy::FrontBeside, "VEXPORT_FRONT_BESIDE"),
        ] {
            let row = &TABLE[strategy as usize];
            assert_eq!(
                (row.switch, row.on_by_default, row.class, row.job, row.measured),
                (switch, false, None, super::Job::Up, "not measured yet")
            );
        }
    }

    /// The guards' churn: the stay by frames changes what is copied, so off; the other two only cut costs, so on.
    #[test]
    fn the_guard_churn_rows() {
        for (strategy, switch, on) in [
            (Strategy::GuardStayFrames, "VEXPORT_GUARD_STAY_FRAMES", false),
            (Strategy::GuardAliasRuns, "VEXPORT_GUARD_ALIAS_RUNS", true),
            (Strategy::GuardOneHold, "VEXPORT_GUARD_ONE_HOLD", true),
        ] {
            let row = &TABLE[strategy as usize];
            assert_eq!(
                (row.switch, row.on_by_default, row.class, row.job, row.measured),
                (switch, on, None, super::Job::Track, "not measured yet")
            );
        }
    }

    /// One copy of the title's GPU read-only memory: off until a run says.
    #[test]
    fn the_one_copy_row() {
        let row = &TABLE[Strategy::TitleOneCopy as usize];
        assert_eq!(
            (row.switch, row.on_by_default, row.class, row.job, row.measured),
            ("VEXPORT_TITLE_ONE_COPY", false, Some(crate::memclass::Class::GpuReadOnly), super::Job::Placement, "not measured yet")
        );
    }

    /// The driver's memory: all three off until a run says.
    #[test]
    fn the_driver_memory_rows() {
        for (strategy, switch) in [
            (Strategy::HostListCap, "VEXPORT_HOST_LIST_CAP"),
            (Strategy::PipelinesAheadCap, "VEXPORT_PIPELINES_AHEAD_CAP"),
            (Strategy::PipelinesAheadLetGo, "VEXPORT_PIPELINES_AHEAD_LET_GO"),
        ] {
            let row = &TABLE[strategy as usize];
            assert_eq!((row.switch, row.on_by_default, row.class, row.job), (switch, false, None, super::Job::Placement));
            assert!(row.measured.starts_with("not measured yet"), "{switch}");
        }
    }

    /// Card first changes where memory lies, not what is copied: off until a run says it pays.
    #[test]
    fn the_card_first_row() {
        let row = &TABLE[Strategy::CardFirst as usize];
        assert_eq!(
            (row.switch, row.on_by_default, row.class, row.job, row.measured),
            ("VEXPORT_CARD_FIRST", false, None, super::Job::Placement, "not measured yet")
        );
    }

    /// Loaded levels changes where host textures live: off until a run shows it pays.
    #[test]
    fn the_loaded_levels_row() {
        let row = &TABLE[Strategy::TextureLoadedLevels as usize];
        assert_eq!(
            (row.switch, row.on_by_default, row.class, row.job),
            ("VEXPORT_TEXTURE_LOADED_LEVELS", false, None, super::Job::Placement)
        );
        assert!(row.measured.starts_with("not measured yet"));
    }

    /// Letting go of what title memory makes again: off until a run shows it pays.
    #[test]
    fn the_drop_rebuildable_row() {
        let row = &TABLE[Strategy::DropRebuildable as usize];
        assert_eq!(
            (row.switch, row.on_by_default, row.class, row.job, row.measured),
            ("VEXPORT_DROP_REBUILDABLE", false, None, super::Job::Placement, "not measured yet")
        );
    }

    /// Shared command allocators: off until a run shows what they save.
    #[test]
    fn the_shared_allocators_row() {
        let row = &TABLE[Strategy::SharedAllocators as usize];
        assert_eq!((row.switch, row.on_by_default, row.class, row.job), ("VEXPORT_SHARED_ALLOCATORS", false, None, super::Job::Placement));
        assert!(row.measured.starts_with("not measured yet"));
    }

    /// Unset is the default; `0` is off; anything else is on.
    #[test]
    fn a_setting_is_read_the_same_way_for_every_strategy() {
        assert!(setting_on(true, None));
        assert!(!setting_on(false, None));
        assert!(!setting_on(true, Some("0")));
        assert!(!setting_on(true, Some(" 0 ")));
        assert!(setting_on(false, Some("1")));
        assert!(setting_on(false, Some("2")));
    }
}
