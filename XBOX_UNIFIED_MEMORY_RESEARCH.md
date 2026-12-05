# Xbox unified memory, and translating it to a PC: new research (2026-12-02)

Researched and written 2026-12-02 to 12-03 (about 23:00 to 00:20 local). This is **new** research. It does not repeat
[docs/unified_memory.md](docs/unified_memory.md), which already describes the runtime's own design (host copies, guards,
write watch, the per-class strategies) and its measurements. Read that one for how Vexport works today; read this one
for what else exists, what was measured on the test PC tonight, and what it means for the next steps.

How it was made:

- **About thirty small test programs run on the test PC** (Part 1). Where they disagree with a written source, the
  measurement wins, and Part 5 lists the corrections.
- **Ten research passes** over public sources: console hardware, console memory APIs, PC memory APIs, emulators and
  ports, dirty tracking, binary instrumentation, driver and platform options, GPU-side transfers, the Recreate At GPUVA
  documents, and a read of this repository's own address-translation code. Their full notes are the appendices,
  unedited apart from formatting, with a source URL on each fact.
- Public sources only: no leaked SDK, no gated GDK page (titles of gated pages were used only to confirm a name exists),
  no game data. The probe programs are self-contained and touch no game file.

Test PC for every measurement: AMD Ryzen 7 9800X3D (8 cores / 16 threads), 32 GB, NVIDIA GeForce RTX 5070 Ti 16 GB
(driver 621.24, WDDM 32.0.16.2124), Resizable BAR on, **PCIe link 4.0 x16** (the board's maximum, so not 5.0),
Windows 11 with developer mode **off**, D3D12 Agility SDK 1.621.0 (latest retail on NuGet tonight), Vulkan SDK
1.4.363.1. One machine, one driver: every vendor-specific result below needs repeating on AMD and Intel.

Labels: **[measured]** = run tonight on the test PC; **[C]** = confirmed by a primary source; **[R]** = reported by a
secondary source; **[I]** = inference; **[S]** = speculation.

---

## Part 0. The findings that change what is possible

1. **[measured] D3D12 can put a buffer at a GPU virtual address of our choosing, today, on this card, without
   developer mode.** `ID3D12DeviceTools::SetNextAllocationAddress(va)` (the "Recreate At GPUVA" feature, retail since
   Agility SDK 1.618) made committed buffers of every heap type, heaps (placed buffers land at heap + offset) and
   reserved (tiled) buffers appear at exactly the requested GPU VA. That includes low "title-like" addresses
   (0x10000000) and the address of a live CPU allocation. So **the host GPU copy of title memory can sit at the same GPU
   address as the title's CPU address**, which is what the console does (GPU VA == CPU VA). The repository's docs say
   D3D12 has no way to do this (`docs/unified_memory.md`, `inplace/one_copy.rs`), and the research pass on PC APIs said
   the same. Both are out of date.
2. **[measured] The GPU address space can be made flat like the console's.** Buffers created back to back at
   consecutive chosen addresses behave as one range: a single shader store that straddles two of them lands half in
   each, and a shader can follow a title-computed pointer from one into the other. A **reserved buffer** at a chosen
   address can map **one 64 KiB VRAM page at two addresses**, which is how the console maps one physical page twice
   (`XMemMapPhysicalPages`). Remapping is ~0.9 µs a tile when batched (16,384 tiles in 14.6 ms), ~97 µs when one call a
   tile.
3. **[measured] The sharp edges of that feature, on this driver:** no collision check (asking for an address already
   in use, even one the driver chose itself, *succeeds and silently aliases the pages*); an address that is only 4 KiB
   aligned, or at or above 2^44, removes the device (`DXGI_ERROR_DRIVER_INTERNAL_ERROR`) instead of returning an error,
   contrary to the spec; the reservation API that would keep the driver out of a range (`ID3D12Tools1::
   ReserveGPUVARangesAtCreate`) is unreachable without developer mode; heaps opened on CPU memory
   (`OpenExistingHeapFromAddress`/`FromFileMapping`) ignore the requested address and cannot back tiles (the debug
   layer refuses cross-adapter heaps); a **reserved** buffer placed at or above 2^40 is created but **hangs the GPU on
   first access** whatever backs its tiles (committed buffers up there are fine). Below 2^40, DEFAULT, UPLOAD, GPU_UPLOAD
   and CUSTOM L0 heaps all back tiles correctly. The driver holds two address bands of its own from
   device creation ([0, ~6 MiB) plus a block that moves between ~16 and ~100 MiB, [4 GiB, 8 GiB), and patches up to
   ~12 GiB); a chosen range that partly overlaps them removes the device. In the other direction the driver's own
   allocator *does* avoid ranges placed earlier, so a title range **claimed at start-up with one reserved buffer** stays
   free (hundreds of later driver allocations, none inside). Reserved buffers up to 512 GiB were placed at size-aligned
   addresses clear of those bands; the space below 2^40 holds ~960 GiB of them, and running it out removes the device
   (1.14).
4. **[measured] Vulkan cannot do the same on this Windows driver.** `bufferDeviceAddressCaptureReplay` refuses every
   address it did not hand out itself (`VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`), including addresses inside its own
   replay window (0xE0_0000_0000). `VK_EXT_map_memory_placed` is not exposed. On Windows + NVIDIA, address identity is a
   D3D12-only path.
5. **[measured] NVIDIA quietly puts the first ~1.75 GB of UPLOAD heaps, and of CUSTOM L0 write-combine heaps, in VRAM
   behind the BAR**, counted in the LOCAL (card) budget; later ones go to the PC's memory. CPU reads of such a buffer
   run at **0.044 GB/s** (VRAM over the bus) instead of 0.31 GB/s (write-combined PC memory). AMD documents doing this
   for Smart Access Memory; no NVIDIA document says so. The runtime's memory census assumes upload heaps are the PC's
   memory (`docs/unified_memory.md`, "not measured yet"): this is the measurement.
6. **[measured] Shaders that write PC memory with vector stores *through a root UAV* are ~240x slow on this card.**
   A compute shader writing write-back (or no-CPU-access) L0 memory through a **root** UAV (a raw GPU address,
   `SetComputeRootUnorderedAccessView`) reaches 23.9 GB/s with 4-byte stores but **0.10-0.15 GB/s with 8-, 12- or
   16-byte stores** (`Store2/3/4`), with both FXC (DXBC) and DXC (DXIL). The same 16-byte stores into the same buffer
   through a **descriptor-table** UAV run at 23.8 GB/s, as do structured and typed `uint4` stores. VRAM is not affected
   either way. The runtime binds title root views as root UAVs (`draw.rs:3170-3173`) and the translator emits
   `buffer_store_dwordx2/x4` as multi-component `rawBufferStore` (`lower.rs:4598-4603`, `13977-13983`), so any root UAV
   that points at a copy in the PC's memory (in-place title memory, shared buffers the card reads) takes this path. It
   is a candidate explanation for the in-place renderer ports' 6.4 fps against 20.4 (`docs/unified_memory.md`); not yet
   checked in the game.
7. **[measured] `VirtualProtect` is serialized per process.** Throughput stays at ~0.45-0.85 µs a call whether 1 or 16
   threads call it, so each thread's call takes ~5 µs with 7 threads at once and ~12 µs with 16. Changing protection
   from seven helper threads buys nothing and costs lock waits (the game's 4.4 ms a frame of "waiting for the guards'
   lock" fits). One call over a 16 MiB run costs 68 µs against 1,568 µs page by page. Uncontended, a call is 0.33-0.48 µs
   and a guard fault round trip (fault, vectored handler, reopen, resume) is 1.9-2.9 µs.
8. **[measured] Write watch is possible inside placeholder-managed memory.** A placeholder cannot be reserved with
   `MEM_WRITE_WATCH`, but replacing a placeholder (whole or split) with
   `VirtualAlloc2(MEM_RESERVE|MEM_COMMIT|MEM_REPLACE_PLACEHOLDER|MEM_WRITE_WATCH)` gives watched private memory at that
   address. Section views stay unwatchable (`MapViewOfFile3` with `MEM_WRITE_WATCH` is refused; `ResetWriteWatch` on a
   view fails). So only memory that really needs aliasing has to stay behind guards.
9. **[measured] A D3D12 write-watch heap works on an ordinary graphics device.** `D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH` on
   a CUSTOM L0 write-back heap is accepted (the device reports `ComputeOnlyWriteWatchSupported = 1`), and
   `GetWriteWatch` on its mapping reports the pages the CPU wrote **and not the pages the GPU wrote**, although the card
   reports `IsolatedMMU = 1`, for which Microsoft's documentation warns GPU writes may show up. The same holds for
   `MEM_WRITE_WATCH` memory opened as a heap with `OpenExistingHeapFromAddress`. And a write-combine write-watch heap
   that NVIDIA placed **in VRAM** still reported the CPU's writes, although PIX's blog says write-watch memory cannot
   live in video memory.
10. **[measured] The Windows Hypervisor Platform is not a cheaper dirty tracker.** Its dirty-page bitmap is exact for
    guest writes, but querying it costs 2.9 ms a GiB (11.5 ms for 4 GiB), about six times `GetWriteWatch` (0.49 ms a
    GiB here), and it never sees writes made outside the VM. A VM exit round trip is 2.8 µs.
11. **[measured] Transfers on this PC:** 28-29 GB/s each way over PCIe 4.0 x16, from either queue; uploads and
    read-backs on two copy queues at once **serialize** (28.4 GB/s combined); a 4 KiB `CopyBufferRegion` among thousands
    costs ~0.16 µs of GPU time and a 256 B one ~0.03 µs; a submission's GPU round trip is ~40-60 µs; a fence wakes a
    waiting thread **~3 µs** after the GPU signals it (p99 9 µs); `ExecuteCommandLists` of an empty list costs ~0.1 µs
    of CPU.

Part 4 turns these into a ranked list of next steps for the runtime.

---

## Part 1. Measured on the test PC

The probe programs are C++ against the D3D12 Agility SDK 1.621.0 (and Vulkan 1.4 for one), built with MSVC from
Visual Studio 18. Sources are in this session's scratchpad (`probe/probe*.cpp`, `vkprobe.cpp`, `whp.cpp`); each case that
could remove the device was rerun in its own process.

### 1.1 What the card and driver report

| Query | RTX 5070 Ti, driver 621.24 |
|---|---|
| `ARCHITECTURE1`: UMA / CacheCoherentUMA / IsolatedMMU | 0 / 0 / **1** |
| `OPTIONS16.GPUUploadHeapSupported` | 1 |
| `OPTIONS20.RecreateAtTier` | **1** (`D3D12_RECREATE_AT_TIER_1`) |
| `OPTIONS20.ComputeOnlyWriteWatchSupported` | **1** |
| `GPU_VIRTUAL_ADDRESS_SUPPORT`: bits per resource / per process | 40 / **44** |
| Resource heap tier / tiled resources tier | 2 / 4 |
| `CrossAdapterRowMajorTextureSupported` | 0 |
| `EXISTING_HEAPS.Supported` | 1 |
| `ID3D12Tools1` (GPU VA reservation) through `D3D12GetDebugInterface` or `ID3D12DeviceFactory::GetConfigurationInterface(CLSID_D3D12Tools)` | `E_NOINTERFACE` (developer mode off) |
| Vulkan: `VK_EXT_map_memory_placed` | not exposed |
| Vulkan: `VK_EXT_external_memory_host`, `VK_KHR_map_memory2`, `VK_EXT_pageable_device_local_memory`, `VK_EXT_memory_budget`, `VK_EXT_memory_priority`, `VK_EXT_device_address_binding_report`, `VK_EXT_descriptor_buffer`, `VK_NV_memory_decompression`, `VK_EXT_host_image_copy`, `VK_KHR_maintenance9` | exposed |
| Vulkan: `bufferDeviceAddressCaptureReplay` | 1 (but see 1.4) |

The PC's AMD integrated GPU (listed by WMI) is not enumerated by DXGI, so no APU result could be taken here.

### 1.2 Choosing the GPU address in D3D12 (`SetNextAllocationAddress`)

How it is used: `QueryInterface` the device for `ID3D12DeviceTools`, call `SetNextAllocationAddress(va)`, then create
the object. The address applies to the **next object created on the calling thread** and is consumed by it.

| Case (1 MiB DEFAULT buffer unless said) | Result |
|---|---|
| 0x10000000, 0x200000000, 0x7F0000000 (low, title-like; a CPU reservation also made there) | **at the address** |
| The address of a live CPU allocation (driver-chosen CPU address ~0x17x_xxxx_xxxx) | **at the address** |
| 1 GiB buffer at 0x500000000 | at the address |
| 0xFFF00000000 (just under 2^44) | at the address |
| 0x100000000000 (2^44) and 0x7FF000000000 (~2^47, high user CPU address) | **device removed** (`DXGI_ERROR_DRIVER_INTERNAL_ERROR`) |
| 0x300001000 (4 KiB aligned, not 64 KiB) | **device removed** (same reason) |
| UPLOAD, GPU_UPLOAD and READBACK committed buffers | at the address |
| CUSTOM L0 write-back buffer with `ALLOW_WRITE_WATCH` | at the address |
| Heap at 0x700000000, placed buffer at offset 3 MiB | buffer at 0x700300000 |
| Reserved (tiled) 1 GiB buffer at 0x3000000000 | at the address |
| 64 buffers of 64 MiB at consecutive addresses from 0x2000000000 (4 GiB) | 64 of 64 at their addresses |
| 2,000 buffers of 64 KiB at chosen addresses | 2,000 of 2,000; ~236 µs each against ~211 µs driver-chosen |
| Address set on thread A, buffer created on thread B | not applied (driver-chosen) |
| …then the next creation on thread A, with no new call | **gets the stale address** (the setting waits for the thread's next creation) |
| `OpenExistingHeapFromAddress` / `OpenExistingHeapFromFileMapping` heap, or a placed buffer in one | **not applied** (heap at a driver-chosen address) |
| Same address asked twice (two live buffers) | **both succeed and share the pages**: what one writes, the other reads; releasing the first leaves the second working |
| The exact address of a live driver-chosen buffer | **succeeds and aliases it** |
| Half overlapping a live buffer | device removed |

Where the driver puts its own allocations when not told: 0x62C0000, 0x63C0000, … (1 MiB apart), a 2 GiB buffer at
0x2E0000000. Those are low addresses, in the range a title's addresses could take, and nothing stops a chosen address
from landing on them (see the aliasing rows).

Microsoft's own statements, for comparison [C, spec and blog, see Appendix I]: the feature is "mostly intended to be used
by tooling developers, such as PIX"; "only available in developer mode" (the blog); the spec says heaps and buffers only,
the reserved ranges must be set before the device is made, and a creation at an address that cannot be honoured "must
return an error code and not fault or trigger a TDR". On this driver, the per-allocation call works without developer
mode, the reservation does not, and bad addresses do remove the device. With the debug layer on, a 4 KiB-aligned
address, one in [4 GiB, 8 GiB) and one at 2^44 produce no Recreate-At message (the header defines
`RECREATEAT_INVALID_TARGET` and `RECREATEAT_INSUFFICIENT_SUPPORT`), only the generic removal message (ID 233,
`DXGI_ERROR_DRIVER_INTERNAL_ERROR`): the debug layer does not check the address either.

### 1.3 Reserved buffers, tile aliasing and what may back them

| Case | Result |
|---|---|
| One VRAM (DEFAULT heap) tile mapped at tiles 5 and 900 of a reserved buffer at 0x3000000000; written at one, read at the other | **same page** (reads what was written) |
| Tiles from a heap opened on CPU memory (`OpenExistingHeapFromAddress`) | debug layer: "UpdateTileMappings does not work with cross-adapter shared heaps"; device removed (`DXGI_ERROR_INVALID_CALL`) |
| Tiles from UPLOAD, CUSTOM L0 write-combine, CUSTOM L0 write-back and GPU_UPLOAD heaps; reserved buffer driver-placed, or at 0x3000000000 or 0xFF00000000 | **all work**: the GPU reads, through the reserved buffer, the value the CPU wrote through the heap's mapping |
| The same, reserved buffer at 0x20000000000 (2 TiB), **including DEFAULT tiles** | mapping accepted, no validation message; **first GPU access hangs the GPU** (TDR, `DXGI_ERROR_DEVICE_HUNG`) |
| The same, reserved buffer at the CPU address of its own heap's mapping, or of another heap's (all at 1.5-2.7 TiB) | **TDR** (same cause: above 2^40) |
| Committed buffers at 0x40000000000, 0xC0000000000, 0xFFF00000000 (above 2^40) | fine (1.14) |
| `UpdateTileMappings`, 16,384 tiles (1 GiB) | one call a tile: 96.5 µs each (1.58 s); one call for all: **14.6 ms** |
| `UpdateTileMappings`, 8,192 one-tile ranges in one call (512 MiB), heap tiles in order / scrambled (a permutation, as physical pages are) | 1.6 ms / 32.5 ms |
| Claims (reserved buffers) for the title's 32-bit range [512 MiB, 4 GiB) and a 40-bit range [256 GiB, 768 GiB) | accepted in 0.05-0.14 ms and 2.8 ms; **no card memory** used before tiles are mapped |
| 16,384 tiles (1 GiB of one heap) mapped one per 64 KiB range, **spread over** the 3.5 GiB / 512 GiB claim, one call | **116 / 421-585 ms** the first time (7-36 µs a tile: the GPU's page tables are built as they go) |
| …the same tiles remapped to other heap tiles / unmapped (NULL) | 58-62 ms / 46-52 ms (~3-4 µs a tile) |
| …64 of them remapped in one call (a frame's worth of `CopyPageMappingsBatchX`) | 0.38-0.40 ms |
| Bandwidth through a 512 MiB reserved buffer at 0x3000000000, tiles in order or scrambled, against a committed buffer: shader read+write (16 B a thread, root views) and `CopyBufferRegion`, either direction | **368-378 GB/s in every case**: no cost for the reserved buffer, the chosen address or scrambled tiles |

The card reports 40 bits per resource and 44 per process; reserved buffers must lie entirely below 2^40 on this
driver, and it does not say so: it hangs. That also rules out the one "same address for the CPU and the GPU, one copy"
arrangement tried (a reserved buffer at the GPU address equal to a CPU-visible heap's own mapping), because D3D12 maps
heaps at CPU addresses above 2^40 (0x16C_xxxx_xxxx-0x2AA_xxxx_xxxx were seen) and the mapping address cannot be chosen.
Below 2^40, CPU-visible memory can back a reserved buffer at a title address: the GPU then reads the title's address
and the CPU writes through the heap's own mapping, a second address.

### 1.4 Choosing the GPU address in Vulkan on this driver

With `bufferDeviceAddressCaptureReplay` enabled, `VkBufferOpaqueCaptureAddressCreateInfo` +
`VkMemoryOpaqueCaptureAddressAllocateInfo`: address 0 (driver picks) gives 0xE0_0000_0000. Every chosen address failed
with `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`: a CPU allocation's address, 0x10000000, 0x3000000000 (device-local and
host-cached), and addresses inside the driver's window (0xE010000000, 0xE040000000, 0xF000000000, 0xE020010000). The
NVIDIA Windows driver accepts only addresses it handed out in an identical earlier allocation, as the specification
intends.

Other Vulkan facts on this driver (`vkprobe2.cpp`, `vkstore2.cpp`), for the C++ Vulkan device:

| | |
|---|---|
| Heaps | 0: 15,995 MiB device-local; 1: 15,945 MiB (the PC's memory) |
| Types | 0 (heap 1, no flags), 1 `DEVICE_LOCAL`, 2 `HOST_VISIBLE|HOST_COHERENT`, 3 `…|HOST_CACHED`, 4 `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT` (the BAR) |
| `sparseAddressSpaceSize` | 1,024 GiB; sparse buffers of 64, 256, 512 GiB created; 1,023 GiB and up refused (`VK_ERROR_OUT_OF_DEVICE_MEMORY`) — the "1 TiB sparse buffer refused" in docs/port_plan.md is this limit |
| `maxMemoryAllocationSize` / `maxMemoryAllocationCount` | reported as unlimited (but see the >4 GiB import truncation report, Appendix C §2.2) |
| Type 2 (host-visible, not device-local), 256 MiB allocations | in the PC's memory (CPU read 0.25-0.31 GB/s, write-combined): **no quiet VRAM placement in Vulkan**, unlike D3D12 UPLOAD heaps (1.7) |
| Type 4 (the BAR), 256 MiB | in VRAM (shader stores 315-374 GB/s) yet **CPU reads 0.30-0.31 GB/s**, seven times D3D12 GPU_UPLOAD's 0.044 GB/s on the same card and driver: the two APIs map VRAM to the CPU differently |

### 1.5 Shaders through chosen addresses (flat GPU address space)

Root UAVs and SRVs given raw GPU addresses, compute shader compiled with FXC `cs_5_1`:

| Case | Result |
|---|---|
| Root UAV at 0x10000100 inside a buffer created at 0x10000000 | writes land |
| One 32-byte store at 0x200FFFF0: buffers A at 0x20000000 (1 MiB) and B at 0x20100000 made separately | first 16 bytes in A's tail, last 16 in B's head |
| Shader copies from 0x10000100 (one buffer) to 0x20101000 (another) by address | correct |

### 1.6 Write watch: what can be watched, and what reports

| Case | Result |
|---|---|
| `VirtualAlloc(MEM_WRITE_WATCH)` (reference) | watched |
| Placeholder reserved with `MEM_RESERVE_PLACEHOLDER | MEM_WRITE_WATCH` | refused (`ERROR_INVALID_PARAMETER`) |
| Placeholder replaced by `VirtualAlloc2(MEM_RESERVE|MEM_COMMIT|MEM_REPLACE_PLACEHOLDER|MEM_WRITE_WATCH)` | **watched** (2 of 2 written pages reported) |
| Split placeholder: first half as above, second half a section view (`MapViewOfFile3`, `MEM_REPLACE_PLACEHOLDER`) | first half watched; on the view `ResetWriteWatch` fails |
| `MapViewOfFile3(..., MEM_WRITE_WATCH, ...)` | refused (`ERROR_INVALID_PARAMETER`) |
| `MEM_WRITE_WATCH` memory opened as a heap (`OpenExistingHeapFromAddress`); CPU writes 2 pages, a GPU copy writes 2 others | GPU reads the CPU's bytes in place; **2 pages reported, the CPU's** |
| D3D12 CUSTOM L0 write-back heap with `D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH` on a graphics device; CPU writes 1 page, GPU writes 1 | heap created; **1 page reported, the CPU's** |
| **Placeholder replaced by write-watched private memory, then opened as a heap** (`OpenExistingHeapFromAddress`, 16 MiB) | opens; shaders read and write it in place; after the GPU wrote **all** of it and the CPU one page, **1 page reported** |

### 1.7 Where the driver puts "upload" memory

Buffers made one after another; placement told by the budget counters (`QueryVideoMemoryInfo` LOCAL against
NON_LOCAL) and by the CPU's read speed of the mapping:

| Buffers | Placement |
|---|---|
| UPLOAD, 256 MiB each | the first **7 (1,792 MB) in VRAM** (LOCAL +256 MB each, CPU read 0.044 GB/s), the rest in the PC's memory (NON_LOCAL, 0.31 GB/s) |
| CUSTOM L0 write-combine, 256 MiB each | same: first 7 in VRAM, then the PC's memory |
| UPLOAD, 4 MiB each (16 of them) | all in VRAM |
| READBACK | the PC's memory |
| GPU_UPLOAD | VRAM (as specified) |

More placement observations (probes 20, 21):

- `D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH` does **not** keep a write-combine L0 heap out of VRAM (256 MiB: LOCAL +256 MB,
  CPU read 0.043 GB/s). Write-back L0 heaps, with or without the flag, stay in the PC's memory (CPU read 31 GB/s).
- `GetWriteWatch` on such a write-watched write-combine heap that sits in VRAM (CPU read 0.044 GB/s) **reports the
  pages the CPU wrote** (2 of 2). PIX's blog says Windows does not let write-watch resources live in discrete video
  memory; on this driver they do, and the tracking works.
- The allowance is **per process**: while one process held 7 × 256 MiB UPLOAD buffers in VRAM, a second process also
  got its first 7 in VRAM, then the PC's memory (probe 6b, both counted by their own budget queries).
- After ten 256 MiB write-combine L0 heaps (2.5 GB, past the ~1.75 GB seen in 1.7), a further **16 MiB** one still ran at
  VRAM speed for shader stores (275 GB/s), and sixteen 4 MiB UPLOAD buffers were all in VRAM. So small heaps are placed
  by another rule (perhaps a separate pool); the ~1.75 GB figure is for 256 MiB heaps.

So on this driver the D3D12 memory pool "L0" (which the spec says is system memory on a discrete adapter) is VRAM for
write-combined heaps until ~1.75 GB of them exist in the process (for 256 MiB heaps; smaller ones longer). GPU copies from such an "upload" buffer then run at
VRAM speed (372 GB/s measured in the first run, which is how this was noticed) and CPU reads of it are seven times
slower than reads of real write-combined PC memory.

### 1.8 Transfers

Wall time from submission to the fence, best of 5, true PC memory (CUSTOM L0 write-back or READBACK, or UPLOAD past the
VRAM allowance) and VRAM:

| Transfer | Time | Rate |
|---|---|---|
| 512 MiB PC memory → VRAM, direct or copy queue | 18.7-19.0 ms | 28.3-28.7 GB/s |
| 512 MiB VRAM → PC memory, direct or copy queue | 18.8-19.2 ms | 28.0-28.5 GB/s |
| 256 MiB up on one copy queue and 256 MiB down on another, at once | 18.9 ms | **28.4 GB/s combined: serialized** |
| 4,096 copies of 256 B, PC memory → VRAM | 0.11-0.13 ms | 0.03 µs a copy |
| 4,096 copies of 4 KiB | 0.65-0.68 ms | 0.16 µs a copy, 25 GB/s |
| 4,096 copies of 16 KiB | 2.4 ms | 0.59 µs a copy, 28 GB/s |
| 4,096 copies of 64 KiB | 9.4-9.6 ms | 2.3 µs a copy, 28 GB/s |
| 1 copy of 4 KiB (whole submission) | 41-62 µs | the submission round trip |
| 64 / 512 copies of 4 KiB | 0.05 / 0.12-0.14 ms | |

Per-copy overhead on the copy engine here is far below the ~0.5 µs per copy reported for an A40 with CUDA (Appendix H):
thousands of small `CopyBufferRegion`s are affordable on the GPU side; what they cost is the CPU recording them.

### 1.9 CPU access to each kind of memory (256 MiB, one thread)

| Access | Rate |
|---|---|
| memcpy PC memory → PC memory | 27.6-28.2 GB/s |
| memcpy or non-temporal stores → UPLOAD (real PC memory) | 27.3-28.1 GB/s |
| memcpy or non-temporal stores → GPU_UPLOAD (VRAM through the BAR) | 22.6 GB/s |
| **read** GPU_UPLOAD (VRAM) | **0.044 GB/s** |
| **read** UPLOAD / CUSTOM L0 write-combine (real PC memory) | 0.31 GB/s |
| read READBACK / CUSTOM L0 write-back | 27.7-36.5 GB/s |

### 1.10 Shader access to PC memory

16 MiB, compute shader, best of 3 (similar at 1 MiB, and with DXC/DXIL `cs_6_0` instead of FXC):

| Target | 4-byte `Store` | 8-byte `Store2` | 12-byte `Store3` | 16-byte `Store4` | copy engine |
|---|---|---|---|---|---|
| VRAM | 298-317 GB/s | 317 | 293 | 224-236 | 276-287 |
| CUSTOM L0 write-back (PC memory) | **23.9 GB/s** | **0.14 GB/s** | **0.10** | **0.10** | 22-25 |
| CUSTOM L0, no CPU access (PC memory) | 21-24 | **0.15** | **0.12** | **0.13** | 22-24 |
| CUSTOM L0 write-combine | ~219-301 (in VRAM, see 1.7) | | | | |

All rows above bind the target as a **root UAV** (a raw GPU address). The same buffer bound through a descriptor table
(probes 20 and 21, 16 MiB, best of 3):

| 16 MiB, PC memory (CUSTOM L0 write-back) | through a descriptor table | through a root UAV |
|---|---|---|
| raw `Store4` (16 B) | **23.8-24.0 GB/s** | **0.10 GB/s** |
| raw `Store` (4 B) | 24.1 GB/s | 23.8 GB/s |
| four raw `Store`s per thread (16 B as 4 × 4 B) | 23.9 GB/s | (not run) |
| `RWStructuredBuffer<uint4>` | 19.5 GB/s | (root views are raw only) |
| `RWBuffer<uint4>` (typed `R32G32B32A32_UINT`) | 24.8 GB/s | (root views are raw only) |
| **title memory opened in place** (`VirtualAlloc` + `OpenExistingHeapFromAddress`, cross-adapter placed buffer): raw `Store4` | **24.5 GB/s** | **0.10 GB/s** |
| same, raw `Store` (4 B) | 24.6 GB/s | 24.5 GB/s |
| same memory but placeholder-backed and write-watched: raw `Store4` / `InterlockedAdd` | 24.4 / 19.7 GB/s | **0.10** / 20.2 GB/s |

Vulkan on the same card and driver (`vkstore.cpp`, GLSL compiled with `glslc`, 16 MiB, best of 3) shows no cliff at
all, also through buffer device addresses, Vulkan's equivalent of a root view:

| Vulkan, 16 MiB | VRAM | PC memory (`HOST_CACHED`) | title memory imported (`VK_EXT_external_memory_host`) |
|---|---|---|---|
| storage-buffer descriptor, `uvec4` stores | 334 GB/s | 24.3 GB/s | 23.9 GB/s |
| storage-buffer descriptor, `uint` stores | 339 | 24.9 | 24.8 |
| buffer device address, `uvec4` stores | 279 | 24.5 | 24.8 |
| buffer device address, `uint` stores | 318 | 24.8 | 21.6 |

The root signature 1.1 descriptor flag does not change the D3D12 result: `NONE`, `DATA_VOLATILE`,
`DATA_STATIC_WHILE_SET_AT_EXECUTE` and `DATA_STATIC` on the root UAV all give 0.10 GB/s for `Store4` into write-back
PC memory (probe 26).

No public source describing this was found (one search, 2026-12-03). NVIDIA's binding guidance says only that root
views skip bounds checking ([Advanced API Performance: Descriptors](https://developer.nvidia.com/blog/advanced-api-performance-descriptors)),
which is consistent with, but does not explain, a different store path for raw root UAVs [S].

So the cliff belongs to wide stores through **D3D12 root UAVs** into the PC's memory on this driver, not to wide stores
or to the hardware; the C++ Vulkan device does not have it. Two ways around
it in the runtime: bind such targets through descriptor tables, or split the translator's `dwordx2/x3/x4` stores into
32-bit stores when the target may be in the PC's memory.

Shader **reads** of PC memory: 26.6 GB/s (16-byte loads through a root SRV, 256 MiB). The CPU reads a shader's output in write-back PC
memory directly after the fence, with correct values (no copy needed), so writing results straight into cached memory
works; it is the speed of wide stores that rules it out.

### 1.11 Fences and submissions

| | min / median / p90 / p99 |
|---|---|
| Empty list: submit, signal, `SetEventOnCompletion`, thread wakes | 2 / 3 / 3 / 9 µs |
| Same, spinning on `GetCompletedValue` | 0 / 0 / 0 µs |
| `ExecuteCommandLists` call of an empty list (CPU) | 0.0 / 0.1 / 0.1 µs |

### 1.12 CPU-side tracking costs

| Operation | Cost |
|---|---|
| `GetWriteWatch(RESET)` over 1 GiB, 0 / 256 / 4,096 / 65,536 pages written | 490 / 516 / 720 / 1,621 µs (≈0.48 ms a GiB + ≈0.017 µs a written page) |
| `GetWriteWatch(RESET)` per call, by the **output array's capacity** (64 KiB queries, nothing written) | capacity 64: 0.28 µs; 4,096: 0.74 µs; 262,144: **18.7 µs** (the kernel's work grows with the array offered, not only the range) |
| `GetWriteWatch(RESET)` per call, capacity 64, by query size (nothing written) | 64 KiB 0.28 µs; 256 KiB 0.37; 1 MiB 0.71; 4 MiB 2.1; 1 GiB ~480 |
| 1 GiB with 40,000 pages written: one call with an array for every page / calls of 8,192 / 1,024 / 64 (asked again from past the last page while the array comes back full) | 2,161 / **1,253** / 1,275 / 1,724 µs; every written page found and reset each way (checked by a second full ask) |
| `VirtualProtect` by pages per call, covering 256 MiB (private memory; section views the same within 5 %) | 1 page: 0.39 µs a page; 4: 0.14; 16: 0.078; 64: 0.036; ≥ 256: **0.027** (a call costs ~0.36 µs + 0.027 µs a page) |
| `VirtualProtect` of one 4 KiB page, one thread | 0.32-0.48 µs |
| `VirtualProtect` read-only over 256 MiB in one call | 3.2 ms |
| 16 MiB made read-only page by page / in one call | 1,568 µs / **68 µs** |
| Write fault + vectored handler + `VirtualProtect` back + resume | 1.9 µs (0-7 other busy threads), 2.85 µs (15) |
| `VirtualProtect` with N threads calling at once (each on its own pages): per-call time seen by each thread | 1: 0.39 µs; 2: 0.90; 4: 2.5; 7: 5.2; 12: 9.9; 16: 11.7 |
| …the same as throughput (wall time / all calls) | 0.45-0.85 µs whatever N: **one at a time per process** |

### 1.13 Windows Hypervisor Platform dirty tracking

| | |
|---|---|
| `WHvCapabilityCodeFeatures.DirtyPageTracking` | 1 |
| `WHvQueryGpaRangeDirtyBitmap` over 1 GiB / 4 GiB mapped with `WHvMapGpaRangeFlagTrackDirtyPages` | 2.9 ms / 11.5 ms |
| Pages written by the host (outside the VM) through the same memory | 0 of 4,096 reported |
| Pages written by a guest real-mode loop | 96 of 96 reported |
| Entering the guest and exiting on `HLT` | 2.8 µs |


### 1.14 Which chosen addresses the driver accepts (address map, fresh process per address)

1 MiB DEFAULT buffer at each address, a new device each time:

| Address | Result |
|---|---|
| 0x10000, 0x100000, 0x200000, 0x400000 | **device removed** |
| 0x600000 … 0xF00000, 0x1000000, 0x10000000 … 0xFFF00000 | at the address |
| 0xFFFF0000 + 128 KiB (crossing 4 GiB) | **device removed** |
| 0x100000000, 0x140000000, 0x180000000, 0x1C0000000, 0x1F0000000 (the band [4 GiB, 8 GiB)) | **device removed** |
| 0x200000000, 0x300000000, 0x800000000, 0x1000000000, 0x4000000000, 0x10000000000, 0x40000000000, 0x80000000000, 0xC0000000000, 0xFFF00000000 | at the address |
| ≥ 0x100000000000 (2^44) | **device removed** |
| The title's 32-bit graphics heap, 0x34310000 + 176 MiB (its address in every run, per `port.rs`) | at the address |

Larger ranges depend on what the driver placed when the device was created, which moves from process to process: its
first own allocations were seen at 0x45D0000 in one run and 0x62C0000 in others, and a 64 MiB range at 0x1000000 was
accepted in one process and removed the device in another. A range that **partly** overlaps something the driver
placed removes the device; one that starts **exactly** on it aliases it (1.2). The driver's own allocator, the other
way round, does avoid what we placed: 3,000 driver-chosen buffers and 200 descriptor heaps made afterwards, spread over
0x45D0000-0x44E000000, never overlapped three ranges placed first (1 MiB at 0x6400000, 64 MiB at 0x6800000, 1 GiB at
0x400000000).

Reserved buffers at size-aligned addresses clear of those bands were all accepted: 1 GiB at 1 GiB, 2 GiB at 2 GiB,
16 GiB at 16 GiB, 32 GiB at 32 GiB, 64 GiB at 64 GiB and at 192 GiB, 256 GiB at 256 GiB, **512 GiB at 512 GiB** (3 ms to
create). 1 TiB was refused everywhere tried (2^40 is the per-resource limit the card reports), and 64 GiB at 8 GiB, 1 GiB
at 16 MiB and 256 MiB at 0x211000000 were refused (device removed), consistent with overlapping driver allocations.
Committed (VRAM-backed) buffers of 64 GiB fail with `E_OUTOFMEMORY`, as they must on a 16 GB card.

**Claiming a title range up front works** (probe 30): one reserved buffer made right after the device at a chosen
address (256 GiB at 256 GiB; 3 GiB at [1 GiB, 4 GiB)), then 457 and 622 allocations of the driver's own choosing
(committed DEFAULT and UPLOAD buffers from 64 KiB to 256 MiB, placed buffers in heaps, and 64 GiB reserved buffers
every 40th time): **none landed inside the claim**. The same claim of 8 GiB at 8 GiB was refused (device removed).

**The space below 2^40 is shared and finite** (probe 31): driver-placed 64 GiB reserved buffers went at 0x2E0000000,
0x12E0000000, … 64 GiB apart; the 16th (past ~960 GiB) **removed the device** (`DXGI_ERROR_DRIVER_INTERNAL_ERROR`)
instead of failing. Probe 30's runs ended the same way when their 64 GiB reserved buffers filled it. A title claim below
2^40 is taken from the same space the runtime's own reserved resources (reserved textures, `tiles.rs`) use.

1 GiB reserved buffers in [8 GiB, 16 GiB), one process each: refused at 8 GiB and 11 GiB, accepted at 9, 10 and 12-15
GiB, while a 1 MiB committed buffer at 8 GiB was accepted: the low and middle gigabytes hold things of the driver's
own from device creation, in a pattern not visible from outside.

Rule that follows for this driver: **keep chosen ranges out of [0, ~128 MiB), [4 GiB, 12 GiB) and ≥ 2^44 (≥ 2^40 for
reserved buffers), claim them with one reserved buffer right after creating the device, and never ask for an address
something else may hold.** The reservation interface
(developer mode) is the supported way to make this safe.


---

## Part 2. What the console does, in the terms a translation needs

Condensed from Appendices A (hardware) and B (GDK APIs); sources are there.

### 2.1 One memory, two speeds that only the GPU sees

- Series X: 16 GB GDDR6, 20 x16 channels at 14 Gbps; "10GB high memory interleave + 6GB low memory interleave" (Hot
  Chips 32 slides) [C]. 560 GB/s over the 10 GB, 336 GB/s over the 6 GB [C]. Titles get 13.5 GB (all of the 10 plus
  3.5 of the 6) [R]. Series S: 8 GB at 224 GB/s + 2 GB at 56 GB/s [C]; titles ~8 GB, plus "hundreds of megabytes"
  freed by the June 2022 GDK [R].
- Andrew Goossen: the two regions "offer identical performance for CPU audio and file IO. The only hardware component
  that sees a difference is the GPU" [C]. For a PC, which region a block came from is placement metadata only.
- Not public: the interleave stripe size, the address boundary, how a title picks a region (the flag pages are gated).

### 2.2 Coherence is one way

- Hot Chips 32 Q&A (live-blogged): "GPU can snoop CPU, reverse requires software"; the GPU has "streaming modes, bypass
  modes, coherence modes" [R]. So GPU reads of CPU write-back memory see the CPU's caches; the CPU sees GPU writes only
  after the title's command stream flushes or bypasses the GPU caches [I].
- Public GDK samples: after the CPU writes textures, `FlushPipelineX(D3D12XBOX_FLUSH_IDLE, 0, 0)` is required; finer
  flags exist (`D3D12XBOX_FLUSH_BOP_TEXTURE_L2_INVALIDATE`, `…_COLOR_BLOCK_DATA`, `…_RANGE_ALL`) [C]. The title, not
  the driver, keeps the GPU's caches coherent [I].
- Three CPU cache types per mapping: write-back ("CPU coherent", the default), write-combine, uncached; one physical page
  may not be mapped twice with different cache types [C, docs.xbox.com]. This is the console's own split that
  `crate::memclass` keeps.
- Xbox One precedent (IEEE Micro 2014): coherent, snooped traffic was a 30-32 GB/s side path; bulk GPU traffic (68 GB/s)
  was not coherent [C]. The Series equivalent figure is not public.

### 2.3 Same addresses for CPU and GPU, memory always resident

- Public Microsoft code (DirectXTex `DirectXTexXboxD3D12X.cpp`) calls `CreatePlacedResourceX` with the CPU pointer from
  `XMemAlloc` cast to `D3D12_GPU_VIRTUAL_ADDRESS` [C]: a title's GPU address **is** its CPU address. Stated outright for
  Xbox One by Goossen ("our virtual addressing for the CPU and GPU are actually the same", no demand paging) [C]; for
  Series X|S only by that code and gated page titles ("unified CPU/GPU address space") [I].
- No `MakeResident`/`Evict` anywhere in the ~940 public GDK sample files; textures are used in place with no upload [C].
- Physical memory: 64 KiB pages (`XMemAllocatePhysicalPages`), mapped into `MEM_64K_PAGES` or `MEM_2MB_PAGES` reservations
  made `XMEM_MAPPABLE`; one page may be mapped at several addresses with different protections but one cache type [C].
  Win32 heaps use 2 MiB pages; XMem heaps fall back to 64 KiB [C]. Tiled resources and sampler feedback use 64 KiB
  tiles [C].
- The GPU's page tables are filled from CPU page-table entries on the GPU timeline: `RegisterPagePoolX`,
  `CopyPageMappingsX`, `CopyPageMappingsBatchX` ("copy CPU page table entries to the GPU TLB on the GPU timeline") [C,
  AdvancedESRAM sample readme].

### 2.4 What that means for a PC, in one table

| Console property | Discrete-GPU PC today | Closest PC tool, after tonight |
|---|---|---|
| One copy of each byte | two memories, PCIe between | host copies + tracking (the runtime's design); one copy only for GPU read-only data read across the bus |
| GPU VA == CPU VA | driver-chosen GPU VA, translated by the runtime | **`SetNextAllocationAddress`: host GPU copies at the title's addresses** (Part 1.2) |
| One physical page at several addresses | sections and views on the CPU side; copies per view on the GPU side | reserved buffers at the title's addresses mapping one VRAM tile per console page (Part 1.3) |
| GPU reads see CPU caches | must upload what the CPU wrote | unchanged: track and upload |
| CPU sees GPU writes after the title's flush | must read back | unchanged: compare/track and fetch, at the title's flush points |
| Always resident | budgets, demotion | keep under budget (`docs/unified_memory.md`) |
| 64 KiB physical granule | 64 KiB allocation granularity, 64 KiB tiles | same unit everywhere: placeholders, tiles, chosen GPU addresses (which must be 64 KiB aligned) |

---

## Part 3. What others do (summary of Appendix D)

| Project | Host mapping of guest memory | CPU → GPU | GPU → CPU | Lesson for Vexport |
|---|---|---|---|---|
| Xenia (Xbox 360) | memory-mapped file at a fixed base, physical memory aliased in several views; GPU: one 512 MB tiled/sparse buffer | one-shot write protection, 4 KiB pages, invalidation widened to 256 KiB | none by default; optional read-back (reported to halve fps in Forza) | 4 KiB faults: 4 fps in one title; 64 KiB windows 3 ms/frame, 256 KiB 0.7 ms |
| UnleashedRecomp (Xbox 360 static recompilation) | `VirtualAlloc` at 0x100000000, base + address | hooks the title's lock/unlock calls: no dirty tracking at all | none | where the title tells you when it is done writing, use that |
| shadPS4 (PS4) | host VA reservation; sparse 4 GiB Vulkan arenas; buffer device address page table | refcounted 4 KiB page watchers, batched protection, userfaultfd on Linux | optional (Disabled/Relaxed/Precise): ~68 µs per GPU wait, ~7 ms/frame in Bloodborne, required by DriveClub | read-back is needed for correctness in some titles; batch it |
| yuzu (Switch) | 39-bit "fastmem" arena on Windows placeholders | cached pages lose write access; per-core dirty collectors; per-page bitmaps | async downloads with fences; "reactive flushing" on CPU access | buffer cache rewrites were the biggest wins (+50 % average 2023, up to +223 % 2021) |
| Ryujinx (Switch) | protected view + unprotected mirror | region handles, host exceptions | lazy flush on CPU access; GPU wins races; flush into persistently mapped buffers | mirror view for the emulator's own writes |
| Cemu (Wii U) | host VA | 64-bit hash per 1 KiB page + hooks on the title's `DCFlushRange` | stream-out kept on GPU, signature bytes in RAM | hook the title's own cache-maintenance calls |
| RPCS3 (PS3) | base + protection-bypass "sudo" view | protection or hashing per section | no-access on GPU-dirty sections, flush on touch, confidence-counter predictor | expose read-back as a per-title setting |
| Dolphin | fastmem | sampled texture hashing | deferred, batched copies to RAM (Xenoblade 62 → 156 fps) | batch read-backs to sync points |
| vkd3d-proton | VkBuffer per heap, GPU VA = buffer device address, radix-tree VA map | `ALLOW_WRITE_WATCH` heaps = `VirtualAlloc(MEM_WRITE_WATCH)` imported as host memory | READBACK = cached system memory | a shipping "write-watched memory the GPU reads in place" design |
| Nixxes PC ports (PS4/PS5) | native D3D12 | engine budgets | explicit copies | fix CPU reads of write-combined UPLOAD memory; rank demotion by distance |

Common to nearly all: a **protected view plus an unprotected alias** for the emulator's own writes; **4 KiB tracking
with widened invalidation**; **read-back off by default or lazy**, because it is the expensive direction. No public
project has a design note on Xbox One/Series or PS5 unified memory (Appendix D, A6).


---

## Part 4. Translating unified memory to the PC: what to do next, ranked

Ranked by what the measurements say each buys against its effort and risk, for this runtime on Windows with a discrete
card (the C++ Vulkan device and other hosts after). Each item names where in the code it would go (Appendix J has the
full map) and how to measure it. Savings are estimates [S] unless marked measured.

### 4.1 Give host GPU copies the title's own addresses (`SetNextAllocationAddress`) — new, biggest structural change

**What.** When a host copy of title memory gets a card side, create it with `SetNextAllocationAddress(title_address)`
so that its GPU address *is* the title's address. Then a title GPU address needs no translation: root CBV/SRV/UAV
arguments, vertex/index views, buffer descriptors and ExecuteIndirect argument buffers can be used as they are,
because the GPU's page tables already map them; and **addresses a shader loads from memory** (the `SLOT_MEMORY` page
directory, BVH node pointers, V#s read by console code) need only a fixed split into window and offset (below).

**Where it fits.** Every copy goes through `Shadow::new(buffer, data, gpu, start, len)` (shadow.rs:4808) and its creators
(`card_for`, `uav_buffer` host.rs:15873, `mapped_card_buffer` 15818, `shared_buffer` 15709, `pool/small.rs` 326/386,
`placement.rs` 148/180). The identity needs one copy per title range on the GPU side, so it suits the card sides of
title buffers and windows, not pooled sub-allocations (which share a heap) or overlapping copies of the same range.

**Two ways to build it:**

1. *Committed or placed buffers at the title's address*, one per title buffer or window. Works for any heap type
   (DEFAULT, GPU_UPLOAD, UPLOAD, READBACK, CUSTOM L0) [measured]. Overlapping copies of one title range (a buffer copy
   plus a window, exact copies) cannot all sit at their title address: one owner per range is needed, as in shadPS4.
2. *A reserved buffer per title reservation at the title's address, with 64 KiB VRAM tiles mapped as the title maps its
   physical pages.* This mirrors the console exactly: one VRAM tile per console physical page, aliases for free (the same
   tile at several addresses, measured), `CopyPageMappingsBatchX` and `XMemMapPhysicalPages` become `UpdateTileMappings`
   (measured: contiguous runs ~0.1-0.9 µs a tile; tiles scattered over a large claim 7-36 µs a tile the first time,
   ~3-4 µs after, and 0.4 ms for a 64-tile change in one call; so mirror mappings as runs, batch them per submission,
   and keep per-frame remaps to tens of tiles). Reserved
   buffers up to 512 GiB at size-aligned addresses were accepted, and must lie wholly **below 2^40** (above it the
   GPU hangs on first access) [measured]. Tiles may come from DEFAULT, UPLOAD, GPU_UPLOAD or CUSTOM L0 heaps, not from
   imported heaps [measured]. The CPU side stays a separate copy at the title's address kept in sync, exactly as today:
   what changes is the GPU address, not the coherence work. (A GPU_UPLOAD tile pool lets the refresh write the GPU side
   directly through the heap's mapping, as `VEXPORT_WC_IN_BAR` does, now at the title's GPU address.) The reserved
   buffer itself costs nothing at run time: 368-378 GB/s through it against a committed buffer's, even with tiles
   mapped in scrambled order [measured].

**What it does for shaders, precisely.** D3D12 HLSL has no raw pointers: a shader reaches memory through a view and a
32-bit byte offset. So a 64-bit title address loaded from memory still needs arithmetic, but no table: with the title's
range claimed by reserved buffers at their own addresses (way 2), one raw SRV/UAV per 4 GiB window of the claim in a
descriptor heap, and the address split as `window = (addr - claim_base) >> 32`, `offset = (uint)addr`, the access is one
dynamically indexed descriptor and a load, against today's directory load per access (8 bytes), copy-number decode and
indexed heap handle, its 128 GiB limit and its page faults noted one frame late. Pages not mapped in the claim read
zeros (tiled resources tier 2 and up), as the directory's missing pages do now. Root views and descriptors given title
addresses need no arithmetic at all. (Bind such windows as descriptors, not root views, if they may point at memory in
the PC's memory: 1.10.)

**What it removes.** The translation layers listed in Appendix J: the per-call lookups (7 % of recording threads before
the per-thread cache; 540,000 window asks a frame in a fork), the shader-side directory look per memory access (one
8-byte load and an indexed heap handle each), the 128 GiB directory limit, the "lost access" one frame late for pages
not yet in the directory, the root-view size guesses that exist because a root view must be turned into a resource +
offset, the 256-byte host alignment refusals for CBVs (a CBV at the title's address is aligned as the title aligned it),
and the reason indirect signatures that change root arguments are dropped (addresses in them would be valid). The
lookups that decide what to *refresh* stay: they are about data, not addresses.

**Risks and requirements, all measured on this driver:**

- No collision check: asking for an address something holds silently aliases it. Title memory gets its CPU address
  first and its GPU copy later, by which time the driver may have used that GPU address. So **claim the title's ranges
  at start-up** with one reserved buffer per range (measured: the driver then keeps out of them, 1.14), have xmem's
  `address_range` hand out CPU addresses only inside the claimed ranges, and make each copy as tiles of the claim
  (way 2 above) rather than as a separate buffer, which would overlap the claim. Keep claims out of [0, ~128 MiB),
  [4 GiB, 12 GiB) and below 2^40, and leave room below 2^40 for the runtime's own reserved textures (the whole space
  is ~960 GiB here, and running it out removes the device).
- A wrong address removes the device instead of failing (4 KiB-aligned, ≥ 2^44, partial overlap). The runtime cannot
  probe safely; it has to know the bands. Copies must be 64 KiB aligned: title buffers inside a reservation "need not
  start on 64 KiB" (shadow.rs:420-424), so copies are made per 64 KiB-aligned range (the window grid already is).
- The address setting is per thread and is consumed by the *next* creation on that thread: a creation in between (a
  driver-internal one, or another copy) would take it. Wrap set-and-create in one function per thread.
- `XMemAllocDefault` and host-heap blocks lie above 2^40, unaligned, and are not guaranteed below 2^44: they cannot keep
  their address on the GPU. Either allocate them from a 64 KiB-aligned arena below 2^44 (the title only needs some
  address), or keep translating those.
- The [4 GiB, 8 GiB) band is refused on this driver. `address_range` (xmem.rs:74-87) hands out [4 GiB, 2^40) for 40-bit
  memory: start it at 8 GiB (or wherever the vendor's band ends) when this mode is on. 32-bit memory must stay under
  4 GiB; the title's 32-bit graphics heap at 0x34310000 was accepted.
- Microsoft calls the feature a tools feature, and the reservation interface needs developer mode. Vendor coverage
  outside NVIDIA is unknown: Intel names driver 32.0.101.6557, AMD only a developer preview driver (Appendix I). So it
  can only be an opt-in mode with the present translation as the fallback; the runtime already has the pattern for
  that (`crate::policy`).
- The C++ Vulkan device cannot do it on NVIDIA Windows (capture/replay refuses chosen addresses, measured). On Linux the
  open Mesa drivers choose device addresses in user space, so a patched RADV/NVK could (Appendix G).

**First step:** a policy switch that places only the card sides of title buffer copies at their title address (no
windows, no pools), with the translation still done but checked against the identity (an assertion that
`Shadow::gpu(addr) == addr`), and the `GetDeviceRemovedReason` path logging the last placement. Then root views and
descriptors without lookups, then the shader directory.

### 4.2 Stop paying for `VirtualProtect` concurrency — measured cause, cheap fix

**What.** `VirtualProtect` runs one at a time per process (throughput ~0.45-0.85 µs a call regardless of threads;
each call takes ~5 µs with 7 callers). The game spends 7.3 ms a frame in protection changes across threads plus 4.4 ms
waiting for the guards' lock (play-1201-210317). Spreading the work over helpers only adds waiting.

**Do:** make every guard change from one thread, sorted and joined into runs (one call over a 16 MiB run: 68 µs against
1,568 µs page by page, measured); keep blocks the title writes every frame open (the existing stay rules); the
`VEXPORT_REGUARD_RUNS` and `VEXPORT_GUARD_ALIAS_RUNS` strategies are this idea, and these numbers say why they should win
in the game. Expected: most of the 7.3 + 4.4 ms (Appendix E's estimate: 15-17 ms of tracking down to 4.5-6).

### 4.3 Move what does not need aliasing from guards to write watch — measured possible

Placeholders can be replaced by write-watched private memory (`VirtualAlloc2` with `MEM_REPLACE_PLACEHOLDER |
MEM_WRITE_WATCH`), and it is watched (measured). Such memory can also be opened in place as a D3D12 heap, and the
GPU's writes to it do not show up in its write watch (measured): the vkd3d-proton arrangement ("write-watched memory the
GPU reads in place") works with the runtime's placeholder-based xmem, which is what `VEXPORT_TITLE_ONE_COPY` and the
in-place paths need for memory that is mapped once. Only memory mapped at more than one address (physical-page sections,
the whole-section views, `map_alias`) must stay a section view and so behind guards. For 64 KiB physical pages mapped
once, a placeholder replaced by watched private memory is enough; the second, whole-section view (`Section::window`)
would then have to go or be made by copy. Expected: guard faults (1.9-2.9 µs each, ~440 a frame) and reprotects replaced
by `GetWriteWatch` at ~0.48 ms a GiB + ~0.017 µs a written page (measured here; the game's fitted 0.94 µs a MB includes
the runtime's own work around the call).

Also shrink what is asked: `GetWriteWatch` costs by the bytes asked, not the bytes written (measured: 490 µs a GiB with
nothing written). Ask only the ranges that copies used in the frame refresh (Appendix E option 2). And cap the answer
array: `kernel_written` (watch.rs:1004) offers an entry for every page of the range, which is right for small ranges
but, for a 1 GiB range with 40,000 pages written, costs 2.2 ms against 1.25 ms when asked with an 8,192-entry array in
a loop (measured, all pages still found and reset). The kernel's work also grows with the array offered (18.7 µs for a
64 KiB query given a 262,144-entry array, 0.28 µs given 64).

### 4.4 Read-back: wait less, fetch less, never write the PC's memory with wide stores

- **Fences are not the cost:** a fence wakes a thread ~3 µs after the GPU signals (measured), not 50-100 µs. So the
  relay's 9 ms a frame is the work: hashing, fetching, merging, and waiting for the GPU to finish the frame's work. Split
  it with timestamps before changing it (Appendix H checklist).
- **Fetch later and less:** take read-backs one frame late where the title allows it, and fetch on the CPU's first touch
  (protect GPU-written pages, fetch on fault) as Ryujinx, yuzu, shadPS4 Precise and RPCS3 do; most GPU-written bytes are
  never read by the CPU (Appendix D, H).
- **Never bind PC memory as a root UAV for shaders that use wide stores.** Through a root UAV, 8-16 byte stores into a
  write-back L0 buffer run at 0.10-0.15 GB/s; through a descriptor table, or as 4-byte stores, 24 GB/s (measured). Root
  views of title memory are root UAVs today (`draw.rs:3170-3173`) and `dwordx2/x4` stores are multi-component
  `rawBufferStore`s (`lower.rs:4598-4603`). Where a root view may point at a copy in the PC's memory (in place, shared
  buffers the card reads), bind it through a descriptor instead or split the stores. With that, shaders writing
  read-back results straight into cached PC memory (no copy pass) becomes possible at PCIe speed. Check whether this is
  part of the in-place ports' 6.4 fps before deciding they cannot pay (Part 6).
- **Uploads and read-backs serialize on this card** (two copy queues, opposite directions: 28.4 GB/s combined,
  measured), so overlapping them buys nothing here; overlapping copies with rendering still does.
- **Small copies are cheap on the GPU** (0.03 µs for 256 B, 0.16 µs for 4 KiB, measured): the upload side's cost is
  recording them on the CPU. `VEXPORT_SEND_GATHER` addresses that.

### 4.5 Count NVIDIA's upload placement in the memory budget

UPLOAD and CUSTOM L0 write-combine heaps take card memory for their first ~1.75 GB in the process (measured). The census
line "the PC's shared with the card" and `VEXPORT_CARD_FIRST`'s accounting assume upload memory is the PC's; on this
driver the first 1.75 GB of it is card memory and shows in `QueryVideoMemoryInfo(LOCAL)`. Consequences: card pressure
appears earlier than the census predicts; CPU reads of the runtime's upload buffers (if any path reads them) cost 0.044
GB/s for the first 1.75 GB. `D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH` does not keep a write-combine heap out of VRAM
(measured, 1.7); a write-back L0 heap stays in the PC's memory. One side effect is useful: a write-combine heap with
`ALLOW_WRITE_WATCH` that the driver put in VRAM still reports the CPU's writes through `GetWriteWatch` (measured), so
memory the CPU only writes and the GPU reads could live in VRAM with OS write tracking and no guards, where the runtime
chooses its CPU address (the mapping's address is the driver's).

### 4.6 What not to do (measured or well-sourced dead ends)

- **WHP for dirty tracking:** 2.9 ms a GiB to query, blind to writes outside the VM (measured).
- **Hashing all title memory each frame:** DRAM-bound, 24-76 ms a frame for 1.9 GB (Appendix E).
- **Reserved buffers at or above 2^40:** hang the GPU on first access (measured); keep every reserved range below 1 TiB.
- **One copy with the same CPU and GPU address from D3D12 memory:** D3D12 maps heaps at CPU addresses it chooses (above
  2^40 here), and reserved buffers up there hang, so the identity holds only for GPU addresses (measured).
- **Vulkan capture/replay addresses on NVIDIA Windows:** refused (measured).
- **Compressing transfers:** costs far more CPU than the PCIe time it saves at these sizes (Appendix H).
- **Whole-title dynamic binary translation for write barriers:** +40-100 % CPU (Appendix F).

### 4.7 Further options worth a prototype (from the appendices)

- **Hook the title's own copy routines.** Track ranges in the CRT `memcpy`/`memset` shims (imports already go through
  shims) and mark them written, through an unguarded alias so they never fault (Appendix F option 1, days of work).
- **Fault-guided store-site patching.** The guard's fault handler knows the faulting instruction: patch that site once
  to set a dirty bit and store through the unguarded alias, as Dolphin does with its fastmem backpatching. That leaves no
  per-frame reprotect at all (Appendix F option 2; 1.5-3 months; 0.5-7 ms a frame estimated).
- **Linux host:** `userfaultfd` write-protect + `PAGEMAP_SCAN` tracks shared mappings without faults; Mesa drivers take
  device addresses from user space, so GPU VA == CPU VA is a small driver patch away (Appendices E, G).
- **APUs (Strix Halo):** coherent fabric, GPU reads host memory with no extra latency (Chips and Cheese, Appendix G); the
  runtime's `VEXPORT_UMA_COHERENT` paths are where it starts. No APU was available here (DXGI does not list this PC's
  iGPU).

---

## Part 5. Corrections to earlier sources (this repository's docs and the appendices)

| Claim | Where | What was measured tonight |
|---|---|---|
| "D3D12 cannot place a heap at an address of the title's choosing" | docs/unified_memory.md:50-53; `inplace/one_copy.rs:7`; runtime/shims/d3d12_xs_device.cpp:5871-5874 | Buffers, heaps and reserved buffers can be placed at a chosen GPU address with `SetNextAllocationAddress` (1.2). Heaps *opened on CPU memory* still cannot. |
| "No public API lets you choose the GPU VA"; rank 6 "not viable on Windows" | Appendix C §1.6, §7 | Same as above. |
| GPU writes may show up in write watch on `IsolatedMMU` GPUs | Appendix C §1.2 (from Microsoft's docs) | `IsolatedMMU = 1` here, and GPU writes were not reported, both for imported `MEM_WRITE_WATCH` memory and for a D3D12 write-watch heap (1.6). |
| Fence wake latency ~50-100 µs; submissions cost 50-80 µs of OS gaps | Appendix H §2.5, §5 | 3 µs median, 9 µs p99 wake; 0.1 µs CPU per empty `ExecuteCommandLists`; ~40-60 µs GPU round trip for a submission (1.8, 1.11). |
| Shaders could write read-back results straight into write-back L0 memory to skip a copy | Appendix H rank 7 | Works at 24 GB/s through a descriptor-table UAV; through a root UAV, 8-16 byte stores run at 0.10-0.15 GB/s (1.10). |
| Write-watch resources cannot live in discrete video memory; `GetWriteWatch` cannot track VRAM | PIX blog via Appendix C §1.3 and Appendix I | A write-combine L0 heap with `ALLOW_WRITE_WATCH` was placed in VRAM by NVIDIA and `GetWriteWatch` reported the CPU's writes to it (1.7). |
| (This document's own first draft) wide stores to PC memory are slow | Part 0 first version | Only through root UAVs (1.10). |
| Copy engine ~0.5 µs to start each copy | Appendix H §1.1 (A40, CUDA) | ~0.16 µs per 4 KiB copy, 0.03 µs per 256 B, on this card with D3D12 (1.8). |
| PCIe 5.0 rates | Appendix H §0 (assumed 63 GB/s) | This PC's link is 4.0 x16: 28-29 GB/s each way, not overlapping (1.8). |
| WHP dirty query "a guess is about 0.2-1 ms per frame for 1.9 GB" | Appendix E §6 option 4 | 2.9 ms a GiB; host writes invisible (1.13). |
| Recreate At GPUVA "only available in developer mode" | Appendix I, the 1.716 blog | The per-allocation call works without developer mode; the reservation interface does not (1.1, 1.2). |
| UPLOAD heaps are system memory (L0) on discrete adapters | Appendix C §1.1; NVIDIA, MJP, D3D12MA docs | NVIDIA 621.24 puts the first ~1.75 GB of them in VRAM (1.7). |
| Cross-adapter heaps may back reserved resources (two Microsoft pages conflict) | Appendix C §1.7 | Refused by the debug layer ("UpdateTileMappings does not work with cross-adapter shared heaps") and device removed (1.3). |
| "All heaps are required to be used as tile pools" | ResourceHeaps spec (Appendix I) | True below 2^40: UPLOAD, GPU_UPLOAD and CUSTOM L0 heaps back tiles fine. Any reserved buffer at or above 2^40 hangs, whatever backs it (1.3). |
| (This document's own first draft) CPU-visible heaps cannot back tiles | Part 1.3 first version | The hangs came from the reserved buffers' addresses (above 2^40), not the heap type (1.3). |

---

## Part 6. Open questions, in the order they would pay

1. **Does the in-place port's 6.4 fps come from wide stores through root UAVs into the PC's memory?** Count the
   translated shaders' multi-component `rawBufferStore`s whose root UAV lands in a copy in the PC's memory, or rerun
   renderer ports 1 and 5 with those views bound through descriptors. If yes, reading title memory in place is worth
   measuring again. The same applies today to any root UAV that lands in a shared buffer in the PC's memory.
2. **Recreate At GPUVA on AMD and Intel**, and with developer mode on (does `ReserveGPUVARangesAtCreate` keep the
   driver out of the title's ranges, and do bad addresses then fail cleanly?). The probe in Part 7 runs as is.
3. **Where each vendor's driver allocates at device creation** (the refused bands): on NVIDIA [0, ~6 MiB), a moving
   block around 64-100 MiB, [4 GiB, 8 GiB). Repeat the address sweep per vendor; check whether it moves with the amount
   of VRAM or with other processes.
4. **What decides NVIDIA's BAR placement of upload-type heaps.** Answered tonight: `ALLOW_WRITE_WATCH` does not keep
   them out, and the ~1.75 GB is per process (1.7). Open: why small heaps stay in VRAM past it, and whether a
   per-heap choice exists (a CUSTOM heap with `WRITE_BACK` stays in the PC's memory; that is the only lever found).
5. **Whether the NVIDIA driver's placement of UPLOAD heaps follows the application profile** (Resizable BAR is
   whitelisted per game on NVIDIA): the probes ran as unknown executables.
6. Strix Halo / Lunar Lake: what `ARCHITECTURE1` reports, and the cost of the GPU reading cached host memory there.
7. Wine/Proton: vkd3d-proton reports `RecreateAtTier = 0` and has no `ID3D12DeviceTools`; under Proton the identity
   mode would need it implemented (on Linux Mesa drivers it is implementable, Appendix G).

---

## Part 7. Reproducing the measurements

Each probe is a single C++ file with no dependency beyond the Windows SDK, the D3D12 Agility SDK (NuGet
`Microsoft.Direct3D.D3D12` 1.621.0, its `bin\x64` DLLs in a `D3D12` folder beside the executable) and, for the Vulkan
probe, the Vulkan SDK. Build: `cl /O2 /EHsc /std:c++17 /I<agility>\build\native\include probeN.cpp /link d3d12.lib
dxgi.lib dxguid.lib` (+ `d3dcompiler.lib` for the shader probes, `vulkan-1.lib` for the Vulkan one, `onecore.lib` for the
placeholder probe). Each exports `D3D12SDKVersion = 621` and `D3D12SDKPath = ".\\D3D12\\"`. The probe sources were kept
in this session's scratch folder; they can be added to `tools/` or `scripts/` if wanted (they contain no game data).

The core of the address identity, for reference:

```cpp
ComPtr<ID3D12DeviceTools> tools;
device->QueryInterface(IID_PPV_ARGS(&tools));        // works without developer mode (driver 621.24)

D3D12_FEATURE_DATA_D3D12_OPTIONS20 o20{};
device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS20, &o20, sizeof o20);
if (o20.RecreateAtTier >= D3D12_RECREATE_AT_TIER_1) {
    tools->SetNextAllocationAddress(titleAddress);   // 64 KiB aligned, < 2^44, outside the driver's bands
    device->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &bufferDesc,
                                    D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&copy));
    // copy->GetGPUVirtualAddress() == titleAddress; same for CreateHeap and CreateReservedResource
}
```


---

## Appendices: the research passes' full notes

Each appendix is one research pass's notes, as written, with headings moved down one level. They were written before or alongside the measurements in Part 1; where they disagree, Part 1 holds and Part 5 lists the corrections. Each keeps its own labels ([C]/[R]/[I]/[S] or similar) and source URLs.

## Appendix A. Console hardware (research pass 1)

*Original title: Xbox Series X|S memory: hardware facts relevant to PC emulation (R1)*

**Scope.** This is a rescoped version of the notes, per the coordinator's change of scope. It covers:
- CPU/GPU coherency and cache behaviour, including which accesses snoop
- the CPU access paths: cached, uncached and write-combined
- the GPU L2 and its flush semantics
- page sizes
- how GPU virtual addresses relate to CPU virtual addresses
- the 10 GB / 6 GB placement rules
- bandwidth and latency numbers

History (Xbox 360, Xbox One, PS4/PS5) and Velocity Architecture marketing have been dropped. The only exception is Xbox One, where it is the sole primary source for a Series-family behaviour; those spots are marked "precedent".

**Sources.** Public only. No leaked SDKs or confidential documents were used. GDK doc pages that required sign-in were deliberately not read, including "XBOX One vs XBOX Series X|S", `XMemVirtualAlloc` and `XALLOC_ATTRIBUTES`.

**Labels**
- **[PRIMARY]**: Microsoft or AMD first-party material. This means Hot Chips slides, Xbox.com or Xbox Wire, public GDK docs, LLVM/AMD docs for the GPU family, and on-record architect quotes.
- **[PRESS]**: reporting by outlets.
- **[COMMUNITY]**: forums and wikis.
- **[INFERENCE]**: my own reasoning or arithmetic.

---

### 1. Physical memory layout and the 10 GB / 6 GB rule (Series X)

| Fact | Status / source |
|---|---|
| 16 GB GDDR6 on a "320 bit-wide bus"; "10GB @ 560 GB/s, 6GB @ 336 GB/s" | [PRIMARY] https://www.xbox.com/en-US/consoles/xbox-series-x |
| "16 GB GDDR6, **10GB high memory interleave + 6GB low memory interleave**"; "**20 channels of x16 GDDR6 @ 14Gbps -> 560 GB/s**"; "320 total DRAM banks" | [PRIMARY] Hot Chips 32 slides (Andrews and Grossman, Microsoft), https://hc32.hotchips.org/assets/program/conference/day1/HotChips2020_GPU_Microsoft_Jeff_Andrews_v2.pdf |
| "10 GDDR6 controllers" | [PRESS, live-blogged from the HC32 talk] AnandTech, http://web.archive.org/web/2021id_/https://www.anandtech.com/show/15994/hot-chips-2020-live-blog-microsoft-xbox-series-x-system-architecture-600pm-pt |
| Ten chips: six 2 GB and four 1 GB, at 14 Gbps | [PRESS] Digital Foundry, https://www.eurogamer.net/digitalfoundry-2020-inside-xbox-series-x-full-specs |
| Goossen: "10 gigabytes of physical memory [runs at] 560GB/s. We call this GPU optimal memory. Six gigabytes [runs at] 336GB/s. We call this standard memory. **GPU optimal and standard offer identical performance for CPU audio and file IO. The only hardware component that sees a difference in the GPU.**" | [PRIMARY quote] DF, same URL |
| Titles get **13.5 GB**: all 10 GB GPU-optimal plus 3.5 GB standard. The OS and shell get 2.5 GB, taken from the standard region. | [PRESS, from the Microsoft briefing] DF, same URL |
| Goossen on what goes in standard memory: "it's typically easy for games to more than fill up their standard memory quota with CPU, audio data, stack data, and executable data, script data" | [PRIMARY quote] DF |
| The 6 GB region is used "for games or circumstances where memory is not the limiting factor. This also enables a lower power state." | [PRESS, summarising the ISSCC 2021 talk] AnandTech, http://web.archive.org/web/2021id_/https://www.anandtech.com/show/16489/xbox-series-x-soc-power-thermal-and-yield-tradeoffs |
| Dev kits use 20 x 2 GB on the same 320-bit, 560 GB/s interface, with no segmentation | [PRESS] https://wccftech.com/xbox-series-x-developer-kit-teardown-unveils-40-gb-gddr6-memory-features-20-samsung-dies-running-at-14-gbps/ |

**[INFERENCE] Mechanism.** All the numbers above are consistent with a single physical address map. Interleaving is by address range; there are not two separate buses.
- The first 1 GB of each of the ten chips is striped across all 20 x16 channels. That gives 320 bit x 14 Gbps / 8 = 560 GB/s.
- The second 1 GB of each of the six 2 GB chips is striped across only 12 channels. That gives 192 bit x 14 Gbps / 8 = 336 GB/s.
- Wccftech states the same 320-bit vs 192-bit split (URL above).

**Implications for emulation**
- The split is purely a GPU-bandwidth property. CPU, audio and I/O see no difference (Goossen).
- On a PC the "pool" is placement metadata. Correctness never depends on it.
- To model performance, the 6 GB region could be modelled as 60% of peak GPU bandwidth. The title's 3.5 GB of standard memory is where its CPU-side data is expected to live.

**Not public**
- The interleave stripe granularity.
- The physical address boundary between the two regions.
- How titles request one region or the other. The allocation-flag docs are behind sign-in.

**Wikipedia error.** Its comparison table lists "10 GB with 192-bit bus (560 GB/s)", which is self-contradictory. Do not use it. https://en.wikipedia.org/wiki/Xbox_Series_X_and_Series_S [COMMUNITY]

#### Series S

| Fact | Status / source |
|---|---|
| "10GB GDDR6 128 bit-wide bus"; "8GB @ 224 GB/s, 2GB @ 56 GB/s" | [PRIMARY] https://www.xbox.com/en-US/consoles/xbox-series-s |
| Teardown: four 2 GB chips around the SoC, plus "the remaining 2GB ... set aside for system memory, resides on the reverse of the PCB" | [PRESS] https://www.tomshardware.com/news/xbox-series-s-teardown-reveals-a-well-designed-interior |
| Titles get about 8 GB. The **June 2022 GDK** (announced Aug 2022) freed "hundreds of megabytes" more; the exact figure is unpublished. | [PRESS] https://www.windowscentral.com/gaming/xbox/microsoft-game-development-kit-update-can-improve-performance-on-xbox-series-s ; https://www.engadget.com/xbox-series-s-game-developer-memory-increase-184932629.html |

[INFERENCE] 224 GB/s = 128 bit x 14 Gbps, and 56 GB/s = 32 bit x 14 Gbps. How the fifth chip is wired is not public. The 2 GB slow region is mostly or entirely OS memory.

---

### 2. CPU/GPU coherency: who snoops whom

**Series X [PRESS, AnandTech live blog of the HC32 talk, including Microsoft's Q&A answers]**
- Talk bullet, GPU section: "**DIrectly snoop CPU caches**".
- "Q: Coherency CPU and GPU? A: **GPU can snoop CPU, reverse requires software**".
- "Q: Can you stream into the GPU cache? A: Lots of programmable cache modes. **Streaming modes, bypass modes, coherence modes.**"

**SoC structure [PRIMARY, HC32 slides]**
- One "Scalable Data Fabric" connects:
  - both CPU clusters
  - the GPU ("Gfx L2 cache")
  - the media, system and I/O hubs
  - the "GDDR6 I/F 20 channels"
- The floorplan places "SOC Fabric / Coherency / G6 MCs" beside the PHYs.

**[INFERENCE] Resulting model for an emulator.** Coherence is one-directional, I/O-style:
- GPU reads of CPU-writeback memory can be coherent: the GPU probes the CPU L2/L3.
- CPU visibility of GPU writes requires the GPU's own caches to be written back or invalidated under software or command-processor control. In practice this means a release, end-of-pipe or cache flush event in the command stream.
- This matches the AMD APU pattern of a coherent probe path (Onion/Onion+) plus a non-coherent high-bandwidth path (Garlic), which is precedent from Llano and Kaveri:
  - https://www.realworldtech.com/fusion-llano/3/ [PRESS]
  - https://pc.watch.impress.co.jp/docs/column/kaigai/632794.html [PRESS]
- In Kaveri, the coherent "Onion+" accesses **bypass the GPU L2**, and the CPU cannot snoop GPU caches (PC Watch).

**Xbox One precedent, the only primary text that describes the policy explicitly.** J. Sell and P. O'Connor, IEEE Micro 34(2), 2014, DOI 10.1109/MM.2014.9; text at https://www.readkong.com/page/the-xbox-one-system-on-a-chip-and-kinect-sensor-7658243 [PRIMARY]
- "32 GB/second peak DRAM access with **hardware-maintained CPU cache coherency** for data shared by the CPU, GPU, and other processors."
- "The implementation restricts shared CPU-cache-coherent data ... to DRAM ... **GPU SRAM access and non-CPU-cache-coherent DRAM access bypass CPU cache coherency checking.**"
- SemiAccurate's reading of the Hot Chips 25 slides: a 30 GB/s coherent link through the CPU northbridge, plus a separate "non-coherent 68GBps link to the same DRAM controller [that] doesn't route through the CPU MMU/NB". https://www.semiaccurate.com/2013/08/30/a-deep-dive-in-to-microsofts-xbox-one-gpu-and-on-die-memory/ [PRESS]
- Takeaway: coherent snooped traffic was a bandwidth-limited side path. Bulk GPU traffic was non-coherent.

**CPU-to-CPU coherence [PRIMARY, public GDK doc]** https://docs.xbox.com/build/console-features/memory/Cross-Core-Memory-Costs.md
- "the XBOX Series consoles uses a **Hercules** processor ... use the **MOESI** protocol ... to maintain a strong memory model and cache coherency."
- L1 line is 64 B.
- Raw reads and atomic loads cost the same (x86 TSO).
- The doc measures same-cluster vs cross-cluster sharing penalties. Benchmark: 40,000 ops, single core.

| Operation | Series X @3.8 GHz | Series X\|S @3.6 GHz | Series S @3.4 GHz |
|---|---|---|---|
| Raw read | 10.56 µs | 11.16 µs | 11.81 µs |
| Raw write | 10.56 µs | 11.16 µs | 11.81 µs |
| Atomic store | 185.31 µs | 195.61 µs | 207.11 µs |
| Atomic CAS | 182.03 µs | 192.13 µs | 203.43 µs |

---

### 3. CPU access paths: cached, write-combined, uncached

**[PRIMARY, public GDK docs]** https://docs.xbox.com/reference/system/xmem/functions/xmemmapphysicalpages.md
- When mapping the same physical pages more than once, "the multiple mappings must specify identical caching attributes (**CPU coherent is implied if no cache attribute is provided**, otherwise the list is **PAGE_NOCACHE** or **PAGE_WRITECOMBINE**)."

https://docs.xbox.com/build/console-features/memory/system-memory-working.md
- "you can't map a page multiple times with differing cache attributes (`WRITEBACK`, `WRITECOMBINE`, or `UNCACHED`). Attempting to do so returns an error. This wasn't possible in XBOX One ERA either, although any attempt to do so would silently fail".

**So the console exposes exactly three CPU cache types** per mapping: writeback ("CPU coherent", the default), write-combine, and uncached. Any physical page has a single cache type.

**[INFERENCE, from the AMD APU precedent at RealWorldTech]**
- Writeback pages are the ones whose GPU reads must snoop.
- WC and UC pages are seen by the GPU without probes, so they suit the non-coherent full-bandwidth path. The CPU must fence (sfence) WC writes before signalling the GPU.
- CPU reads of WC or UC memory are slow.
- Llano reference numbers: WC streaming CPU-to-GPU about 8 GB/s; GPU reads of pinned uncached system memory 12 GB/s vs 17 GB/s for interleaved framebuffer memory. These are only historical orders of magnitude.

**Legacy flags.** Xbox One-era `VirtualAlloc` flags `MEM_TITLE`, `MEM_GRAPHICS` and `MEM_TOOL` were replaced by `XMemVirtualAlloc` plus `XMemFlags`. An `XMEM_CPU` flag appears in public examples. The full flag list is behind sign-in. (system-memory-working page)

**What this means for a PC emulator [INFERENCE]**
- A writeback page that the GPU reads must be visible to the PC GPU without explicit flushes. Options are a host-coherent mapping (Vulkan HOST_COHERENT, or a D3D12 custom heap with CPU_PAGE_PROPERTY_WRITE_BACK on UMA/ReBAR) or a tracked upload.
- WC and UC pages can be backed by PC write-combined upload heaps.

---

### 4. GPU cache hierarchy and flush semantics

**Series X GPU [PRIMARY, HC32]**
- 26 dual CUs (52 CUs).
- **5 MB L2**, an L1 per shader array, an L0 per dual CU.
- "Three-level Cache, TLB".
- ComputerBase compares Navi 10's 4 MB L2 for 40 CUs. https://www.computerbase.de/2020-08/xbox-series-x-hot-chips/ [PRESS]
- The Series X slides show no Infinity Cache / MALL. The diagram shows only "5MB L2 Cache".

**RDNA2 (GFX10.3) cache rules, from AMD's public LLVM documentation** [PRIMARY for the GPU family; Microsoft's custom GPU may differ]. https://llvm.org/docs/AMDGPUUsage.html, section "Memory Model GFX10-GFX11":

*Per-CU L0*
- "a single L0 cache per CU"
- "a buffer_gl0_inv is required for coherence between wavefronts executing in the same work-group [in WGP mode] ... [and] in different work-groups".

*Per-shader-array L1*
- "The vector and scalar memory L0 caches use an L1 cache shared by all WGPs on the same SA ... a buffer_gl1_inv is required for coherence between wavefronts executing in different work-groups".
- "The L1 caches have independent quadrants to service disjoint ranges of virtual addresses."

*L2*
- "The L1 caches use an L2 cache shared by all SAs on the same agent. **The L2 cache has independent channels to service disjoint ranges of virtual addresses.**"
- "**The L2 cache can be kept coherent with other agents on some targets, or ranges of virtual addresses can be set up to bypass it to ensure system coherence.**"

*MTYPE*
- "On APU the kernarg backing memory is accessed as **MTYPE CC (cache coherent)** and so the L2 cache will be coherent with the CPU". On dGPU it uses **MTYPE UC** "to avoid needing to invalidate the L2 cache". Scratch uses **MTYPE NC**.

*Scalar cache*
- The scalar L0 is not coherent with the vector L0.
- CP invalidates the scalar and vector caches between dispatches.

*Cache-policy bits*
- On gfx10 the instruction cache-policy bits are glc (bit 0), slc (bit 1) and dlc (bit 2).
- Per Mesa, GLC maps to L0 and DLC to L1. Stores and atomics bypass L1. https://android.googlesource.com/platform/external/mesa3d/+/7cf1dcf22db/src/amd/compiler/README [PRIMARY-ish, driver source]

**Combined picture [INFERENCE]**
- Series X "coherence modes" and "bypass modes" (HC32 Q&A) most plausibly correspond to per-page or per-access MTYPE (CC, NC or UC) and GLC/SLC/DLC policies.
- GPU writes reach DRAM and become CPU-visible only after an L2 writeback, or if they were done uncached or bypassed.
- Write-after-write between GPU stages within the GPU needs L0/L1 invalidates, not L2.
- An emulator translating console command streams must honour the explicit cache-flush and invalidate packets (L0, L1, L2 and scalar cache) at least where CPU readback or cross-engine (DMA/copy) visibility is involved.

**Linux amdgpu GPUVM PTE fields [PRIMARY-ish, kernel source]**
- SYSTEM is bit 1.
- SNOOPED is bit 2. It is set for system pages on Navi10 and later; a reviewer notes it must not be set when PCIe routing forbids it.
- The gfx10 MTYPE field is at bits 48-50.
- PDEs have a fragment field that encodes contiguous-block size.
- Sources: https://gbmc.googlesource.com/linux/+/de6dff2090ddfa74ae53e3e52243a9b9f3ff8526/drivers/gpu/drm/amd/amdgpu/amdgpu_vm.h ; https://lore.kernel.org/all/20190823213249.10749-1-Felix.Kuehling@amd.com/
- This shows the hardware supports per-page snoop and coherence selection. That is precedent for how the console likely expresses "coherent" vs "non-coherent" pages. [INFERENCE]

---

### 5. GPU virtual addresses vs CPU virtual addresses; page tables; isolation

**Xbox One precedent [PRIMARY]**

Goossen, DF 2013, https://www.eurogamer.net/digitalfoundry-the-complete-xbox-one-interview:
- "Our memory manager on game title side is completely rewritten. We did that to ensure that **our virtual addressing for the CPU and GPU are actually the same** ... allows the GPU and CPU to share pointers ... a shared virtual address space along with coherent memory along with **eliminating demand paging** means the GPU can directly traverse CPU data structures such as linked lists."
- "the GPU does have **two layers of page tables for virtualisation**".

IEEE Micro 2014:
- "MMU hardware maps guest virtual addresses to guest physical addresses to physical addresses ... caching of fully translated page addresses and uses **large pages** where appropriate to avoid significant performance impact from the two-dimensional translation."
- "System software and hardware **keep page tables synchronized** so that CPU, GPU, and other processors can share memory, pass pointers".
- "The GPU ... share[s] the GPU MMU, which supports **16 virtual spaces**."
- A separate IO MMU serves PCIe and audio.

**Series X|S**
- [PRIMARY, HC32] "Two independent virtualized command streams – Different DX API levels – **Separate virtual machines for main title OS, system OS**". The GPU also has its own TLB ("Three-level Cache, TLB").
- [PRIMARY, public GDK docs] The DirectStorage hardware decompressor can write straight into physical pages via the `DestinationIsPhysicalPages` request option. https://docs.xbox.com/build/console-features/storage/directstorage/directstorage-overview.md
- **No public primary source restates "GPU VA == CPU VA" for Series X|S.**
  - [INFERENCE] It is very likely carried over. The GDK Game OS uses the same allocation model (one `XMemVirtualAlloc` address used by both CPU code and GPU resources), and Microsoft says the Game OS memory APIs are "very similar" to the Xbox One ERA ones. https://docs.xbox.com/build/console-features/memory/system-memory-working.md
- [INFERENCE] **"No demand paging" for title memory** (Xbox One precedent) means the title's committed memory is always resident. GPU page faults on title memory should not be expected; SFS works with tiles instead (§7).

**Emulation consequence [INFERENCE]**
- The emulator should give the PC GPU the same virtual-address view as the emulated CPU, for example through sparse or reserved VA ranges mapped at identical offsets, or a single linear "guest physical" buffer with VA translation.
- GPU-side pointers embedded in data (descriptors, linked lists, indirect args) are CPU virtual addresses.

---

### 6. Page sizes [PRIMARY, public GDK docs]

- **2 MB large pages by default:** "All standard Win32 heaps use large (2 MB) pages for back-end storage to provide optimum performance." (system-memory-working)
- **64 KB physical granule:** "each physical page number that's returned represents **64 KB** of RAM. ... mapped into ... reservations ... created with `MEM_64K_PAGES`. Mapping into 2 MB reservations is also possible by providing 2-MB-aligned groups of 32 consecutive pages." (same)
- Physical-page mapping requires reservations with `MEM_64K_PAGES` or `MEM_2MB_PAGES` plus `XMEM_MAPPABLE`. 2 MB mappings need pages allocated with `XMEM_2MB_CLUSTERS`. The same physical page can be aliased at several VAs with different protections but the same cache type. (xmemmapphysicalpages page, URL above)
- **XMem heaps** "are initially created using 2MB pages but are configured to fallback to demote to 64KB pages". The 64 KB option gives "commit/decommit granularity of 512KB instead of 2MB". https://docs.xbox.com/reference/system/xmem/functions/xmemsetoption.md ; https://docs.xbox.com/reference/system/xmem/enums/xmem_options.md
- **Page-size query:** `XMemVirtualQuery` reports page size and ownership (system or game).
- **Tiled textures:** tiled-resource and SFS tiles are **64 KB**. https://docs.xbox.com/build/core-features/graphics/newfeatures/sfs/why-sf.md
- **4 KB pages:** only mentioned as a comparison ("a Win32 heap over 4 KB pages"). Whether titles can get 4 KB-granular console mappings is not stated publicly.

**Emulation consequence [INFERENCE]**
- Guest physical memory can be managed in 64 KB granules. That matches Windows `VirtualAlloc2`/`MapViewOfFile3` placeholder granularity of 64 KB, so 64 KB aliasing can be reproduced exactly on Windows hosts.
- 2 MB mappings are runs of 32 granules.
- Mirror PC GPU sparse bindings at 64 KB, which is also the D3D12 tiled-resource tile size.

---

### 7. Other engines that write title memory (so coherence must be tracked)

- **[PRIMARY, HC32]** MSP: "crypto/hash/decomp @ NVMe SSD BW"; "2 general + texture decompression engines, total >6 GB/s output"; "4 high-BW HW crypto, total >5GB/s".
- **[PRIMARY, GDK]** The decompressor supports BCPACK, DEFLATE and swizzle, and does "in-place decompression". It has memory-to-memory queues and a GPU-visible fence: "the GPU can use the fence for direct notification". (directstorage-overview)
- **[PRIMARY, HC32] SFS hardware:**
  - "LOD Tile Residency Map (Sampler instruction fetches clamped LOD)" and "LOD Tile Request Map (Accumulates min LOD that was needed)".
  - The live blog adds "Tilemaps should stay on die for best latency".
  - [INFERENCE] Residency is managed by the title in software. No GPU page-fault path is required.
- **[PRIMARY, HC32] DRAM security:** "full BW crypto, integrity check regions". This is transparent to software, so there is nothing to emulate beyond bandwidth.
- **[PRESS, DF] ECC:** custom GDDR6 ECC "with no performance penalty", described in the xCloud-server context. Retail enablement is not stated.

---

### 8. Bandwidth and latency numbers

| Metric | Value | Status / source |
|---|---|---|
| Series X GPU peak, 10 GB region | 560 GB/s | [PRIMARY] |
| Series X GPU peak, 6 GB region | 336 GB/s | [PRIMARY] |
| Series X CPU/audio/IO | "identical performance" in either region | [PRIMARY quote, Goossen] |
| Series S | 224 GB/s (8 GB), 56 GB/s (2 GB) | [PRIMARY] |
| CPU caches | 32 KB L1I + 32 KB L1D, 512 KB L2 per core; 4 MB L3 per 4-core cluster; "L2+L3 LLC eff size ~12MB" | [PRIMARY, HC32] |
| CPU clocks | 3.8 GHz (3.6 GHz with SMT); Series S 3.6/3.4 GHz. "Continual" (not turbo): "Hardware is independent" of GPU clock | [PRIMARY + PRESS Q&A] |
| CPU vector peak | 2x 256-bit FMA/ADD pipes: "32x SPFP ops/clk" per core | [PRIMARY, HC32] |
| CPU memory latency on GDDR6 (proxy) | The AMD 4800S desktop kit (salvaged Series X SoC, GPU disabled) shows "vastly inferior latency" to DDR4; DF found it beaten by a Ryzen 5 3600 in games. The CPU "doesn't get access to the entire GDDR6 data rate". | [PRESS] https://www.tomshardware.com/news/4800s-xbox-chip-shows-us-why-cpus-do-not-come-with-gddr6 ; https://www.pcgameshardware.de/CPU-CPU-154106/News/AMD-4800S-Xbox-Series-X-Eurogamer-Test-1425662/ |
| CPU latency, closest numeric proxy (PS5-derived 4700S, same Zen 2 + 14 Gbps GDDR6 class) | ~246 ns peak (Chips and Cheese tool, 1 GB depth) vs 123 ns for a 4750G on DDR4-3200; AIDA64 145 ns vs 74 ns | [PRESS] https://www.tomshardware.com/reviews/amd-4700s-desktop-kit-review-ps5-cpu/4 (not Series X silicon, so treat as an order-of-magnitude figure) |
| GPU L2 | 5 MB | [PRIMARY] |
| Xbox One coherent path (precedent) | 30-32 GB/s coherent vs 68 GB/s non-coherent | [PRIMARY/PRESS] §2 |
| Decompression output | >6 GB/s; SSD 2.4 GB/s raw | [PRIMARY] |

---

### 9. Open items (not found publicly)

1. The interleave stripe size and the 10 GB / 6 GB physical address boundary on Series X.
2. How titles choose GPU-optimal vs standard placement. The flag documentation is gated.
3. A primary Series X|S statement that GPU VA equals CPU VA. It is confirmed only for Xbox One.
4. Series X coherent-path bandwidth (the Series equivalent of Xbox One's 30-32 GB/s).
5. A measured Series X CPU/GPU memory latency on the console itself.
6. The exact mapping of the HC32 "streaming / bypass / coherence modes" to MTYPE and cache-policy bits, and the console GPU's L2 flush packet semantics. Only the RDNA2 generic model above is public.
7. The full texts of the IEEE Micro 2021 Series X paper (DOI 10.1109/MM.2021.3058629) and the ISSCC 2021 paper. Both are paywalled or unreachable and may contain more fabric and coherency detail.

---

## Appendix B. Console memory APIs, GDK and D3D12.X (research pass 2)

*Original title: Xbox (One / Series X|S) unified memory: the GDK / GDKX software and API side, from public sources*

Research date: 2026-12-02. Public sources only. No leaked SDKs or NDA-gated pages were used.

### 0. Read this first: what is public and what is not

- **Most console GDK reference pages are NDA-gated.** When fetched, learn.microsoft.com/gaming/gdk/docs/... URLs (for example `.../xmem/functions/xmemvirtualalloc`) return "Access restricted ... Access to this topic requires membership in a non-disclosure agreement (NDA) Xbox developer program." Source: https://learn.microsoft.com/gaming/gdk/docs/reference/system/xmem/functions/xmemvirtualalloc
- **Microsoft has moved the docs to docs.xbox.com.** A *subset* of the console pages is served there publicly without sign-in, and docs.xbox.com publishes an `llms.txt` index (https://docs.xbox.com/llms.txt). docs.xbox.com handles a URL in one of two ways:
  - It serves the page directly. I treat those pages as public.
  - It answers with a 307 redirect to the gated learn.microsoft.com page. I treat those as NDA and did not read them.
- **The public "NDA topic directory" lists gated pages by title.** At https://docs.xbox.com/nda/nda-topic-directory.md Microsoft publicly lists every NDA-gated page by title, with a one-line description. I use those titles and descriptions only to confirm that an API name or topic exists. Each such use is marked **[NDA-title-only]**.
- **The main public code evidence is Microsoft's MIT-licensed GitHub samples:**
  - microsoft/Xbox-GDK-Samples (GDK and GDKX)
  - microsoft/Xbox-ATG-Samples (older XDK samples)
  - microsoft/DirectXTK12 and microsoft/DirectXTex, which carry `_GAMING_XBOX` code paths
  
  These show real API names in real code. They compile only against the NDA headers, but the source itself is public.
- **Labels used throughout:**
  - **[Official doc]**: a public Microsoft documentation page.
  - **[Official code]**: a public Microsoft sample or library source.
  - **[Official other]**: Microsoft blog, Xbox Wire or Hot Chips slides.
  - **[Secondhand]**: press, forums or third parties.
  - **[Inferred]**: my own reasoning.

**Names I could NOT confirm in any public source. Do not use them as if real:**
- `XMemSetAllocationHooks` *is* real, but deprecated.
- `PAGE_GPU_READONLY` and `PAGE_GPU_COHERENT` appear only in old XDK (Xbox One ERA) sample code, not in GDK code.
- No public evidence for: `MEM_TITLE` as a GDK flag (it is ERA-only, see 1.1), `TitleMemoryStatus`, `XMemGetTitleMemory`, "toolsmemory", `D3D12XBOX_HEAP_*` flags, or an `ID3D12Device::CreatePlacedResource` overload that takes no heap. The console method is `CreatePlacedResourceX`.
- `XALLOC_MEMTYPE` appears only as a prefix of constants (e.g. `XALLOC_MEMTYPE_GRAPHICS_WRITECOMBINE_GPU_READONLY`). I found no public page for an enum named `XALLOC_MEMTYPE`; `docs.xbox.com/reference/system/xmem/enums/xalloc_memtype.md` returns 404.

---

### 1. GDK memory APIs (Game OS, XMem)

#### 1.1 Overview: "Working with the Microsoft GDK Game OS memory manager" [Official doc, public]

Source for this whole subsection: https://docs.xbox.com/build/console-features/memory/system-memory-working.md

- **Same API shape as ERA, different internals.** "Although the internals of the memory manager are very different in the Microsoft GDK Game OS, the APIs that are available to allocate and manage memory are very similar (though not identical) to the APIs that are available in the XBOX One ERA OS."
- **VirtualAlloc/VirtualFree now match Windows.** "`VirtualAlloc` and `VirtualFree` are now identical to the standard implementations of these APIs on Windows PC environments ... In the XBOX One ERA OS, `VirtualAlloc` was modified to allocate XBOX-specific memory types through the `MEM_TITLE`, `MEM_GRAPHICS`, and `MEM_TOOL` flags. These flags are no longer supported. Instead, use XMemVirtualAlloc."
  - So `MEM_GRAPHICS` (and `MEM_TITLE`/`MEM_TOOL`) are **Xbox One ERA (XDK) flags**, removed in the GDK.
- **Win32 heaps match Windows, but use 2 MB pages.** "The Win32 heap-related APIs are also identical to the standard implementation ... `HeapAlloc` and `HeapFree` are the APIs that are used by the C runtime ... to implement `malloc`/`new`/`free`/`delete`."
  - "All standard Win32 heaps use large (2 MB) pages for back-end storage ... results in almost no increase in memory footprint compared to a Win32 heap over 4 KB pages."
- **`HEAP_TOOL` is deprecated.** "In the XBOX One ERA OS, `HeapAlloc` was modified to accept the `HEAP_TOOL` flag to obtain debug/extended memory through a Win32 heap. This flag has been deprecated and, in a future update to the GDK, a new API will be available to replace this functionality."
  - This is the public trace of the devkit "extended/tools memory" concept. I found no public name for the replacement API.
- **XMemVirtualAlloc** "is a new API that was created for the GDK. This API replaces the use of `VirtualAlloc` calls that were made with the `MEM_TITLE`, `MEM_GRAPHICS`, and `MEM_TOOL` flags ... parameters and calling convention are closely matched to `VirtualAlloc` with the addition of a new `XMemFlags` field."
- **Physical pages: XMemAllocatePhysicalPages / XMemMapPhysicalPages / XMemFreePhysicalPages.**
  - "Allocating pages in this way gives the game complete control over the ownership of RAM."
  - "each physical page number that's returned represents 64 KB of RAM. Individual pages ... can be mapped into ... reservations that are created with `MEM_64K_PAGES`. Mapping into 2 MB reservations is also possible by providing 2-MB-aligned groups of 32 consecutive pages."
- **Aliasing rules.**
  - "Pages can be mapped multiple times with different page protections (`PAGE_READWRITE` / `PAGE_READONLY`)."
  - "However, you can't map a page multiple times with differing cache attributes (`WRITEBACK`, `WRITECOMBINE`, or `UNCACHED`). Attempting to do so returns an error. This wasn't possible in XBOX One ERA either, although any attempt ... would silently fail."
- **Adjacent reservations are separate allocations.** "GDK Game OS virtual memory works like the Windows memory system. If you allocate two addresses using XMemVirtualAlloc that are adjacent ... and then try mapping those pages with one call to XMemMapPhysicalPages the behavior is undefined."
- **Diagnostics.** XMemVirtualQuery is like `VirtualQuery`, but it also returns "page size and ownership (system or game)." XMemGetWorkingSetStatistics "returns information about the current in-use memory footprint."

#### 1.2 Individual XMem reference pages that are public on docs.xbox.com [Official doc]

All of these list "Header: xmem.h, Library: xmem.lib, Supported platforms: XBOX One family consoles and XBOX Series consoles." In other words, **XMem is a console-only API.** It is not in the PC GDK platform list.

- **XMemMapPhysicalPages:** `PVOID XMemMapPhysicalPages(PVOID VirtualAddress, ULONG_PTR NumberOfPages, PULONG_PTR PageArray)`. Source: https://docs.xbox.com/reference/system/xmem/functions/xmemmapphysicalpages
  - The target range must first be reserved with XMemVirtualAlloc using `MEM_RESERVE`, either `MEM_64K_PAGES` or `MEM_2MB_PAGES`, and the `XMEM_MAPPABLE` flag. "Reservations made with VirtualAlloc using MEM_PHYSICAL can't be used."
  - Passing NULL for PageArray decommits the range.
  - Multiple mappings must share cache attributes. "The default is CPU coherent. Otherwise, use PAGE_NOCACHE or PAGE_WRITECOMBINE."
  - For a 2 MB reservation, the pages must have been allocated with `XMEM_2MB_CLUSTERS`.
- **XMemMapPhysicalPagesScatter:** `BOOL XMemMapPhysicalPagesScatter(PVOID *VirtualAddressArray, ULONG_PTR NumberOfPages, PULONG_PTR PageArray)`. It takes parallel arrays of virtual addresses and PFNs, works only on 64 KB-page reservations, and treats a NULL entry as an unmap. "For best performance, virtual addresses within the same 2 MB window ... should be provided consecutively and in ascending order." Source: https://docs.xbox.com/reference/system/xmem/functions/xmemmapphysicalpagesscatter.md
- **XMemFreePhysicalPages:** `BOOL XMemFreePhysicalPages(ULONG_PTR NumberOfPages, PULONG_PTR PageArray)`. It may free fewer pages than requested. Source: https://docs.xbox.com/reference/system/xmem/functions/xmemfreephysicalpages.md
- **XMemAllocatePhysicalPages:** the reference page is **NDA**; the docs.xbox.com URL redirects to gated learn. The NDA-directory description reads: "allocates contiguous physical pages for a subject process on XBOX GDK, with flags for page-size and cacheability" **[NDA-title-only]**. Public sample usage is in 1.4.
- **XMemVirtualQuery:** `BOOL XMemVirtualQuery(HANDLE Process, PVOID Address, PXMEM_BASIC_INFORMATION Buffer)`. Tools may pass a remote process handle. A region's optional four-character tag comes back in `TagFourCC`/`TagCode`. Source: https://docs.xbox.com/reference/system/xmem/functions/xmemvirtualquery.md
- **XMemGetWorkingSetStatistics** `(DWORD WorkingSetFlags, PXMEM_WORKING_SET_STATISTICS)`. Source: https://docs.xbox.com/reference/system/xmem/functions/xmemgetworkingsetstatistics.md
  - Flags:
    - `XMEM_WORKING_SET_TITLE` (Title partition)
    - `XMEM_WORKING_SET_TOOLS` (Tools partition)
    - `XMEM_WORKING_SET_STACK`
    - `XMEM_WORKING_SET_KERNEL_POOL`
    - `XMEM_WORKING_SET_CPU_PTE`
    - `XMEM_WORKING_SET_ALL`
  - "intended as a diagnostics function ... The only exception ... is for XMEM_WORKING_SET_TITLE which is specifically designed to be usable in performance sensitive scenarios."
  - This is the closest public "title memory budget/usage" API.
  - AMD's FidelityFX GDK backend in the public samples reads `memStats.GameUsed` after `XMemGetWorkingSetStatistics(XMEM_WORKING_SET_TITLE, &memStats)` **[Official code]**. Source: https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Kits/AMDTK/fidelityfx/src/backends/gdk/ffx_gdk.cpp
  - The existence of a separate "Tools partition" flag is the public evidence for devkit tools/extended memory being accounted separately from title memory.
- **XMemMakeTag:** `ULONGLONG XMemMakeTag(UINT32 Tag)` builds a 24-bit tag "into the `XMemFlags` parameter for the XMemAllocatePhysicalPages and XMemVirtualAlloc functions." Source: https://docs.xbox.com/reference/system/xmem/functions/xmemmaketag.md
- **XMEMALLOC_ROUTINE:** `PVOID XMEMALLOC_ROUTINE(SIZE_T Size, ULONGLONG Attributes)`, where Attributes is an `XALLOC_ATTRIBUTES` value. It is the signature of `XMemAlloc` / `XMemAllocDefault`. "The GDK installs the source for the default `XMemAlloc` implementation. It is in the `XMemAllocDefault` function in `\GXDK\gameKit\Source\amd64\heap.c`." Source: https://docs.xbox.com/reference/system/xmem/functions/xmemalloc_routine
- **XMEM_SET_ALLOCATION_HOOKS (current) and XMemSetAllocationHooks (deprecated).**
  - Macro: `#define XMEM_SET_ALLOCATION_HOOKS(AllocRoutine, FreeRoutine) __declspec(dllexport) XMEM_ALLOCATION_HOOKS __XMemAllocationHooks__ = {...}`. The hooks "are exported from the game executable and are bound at load time of xmem.dll"; with them a title "can track every allocation made from the title code as well as the platform code."
  - Hooking only one of alloc/free "will be considered an error."
  - Sources: https://docs.xbox.com/reference/system/xmem/macros/xmem_set_allocation_hooks.md and https://docs.xbox.com/reference/system/xmem/functions/xmemsetallocationhooks.md ("This API has been deprecated.")
- **XMEM_ALLOCATION_HOOKS** `{ PXMEMALLOC_ROUTINE AllocRoutine; PXMEMFREE_ROUTINE FreeRoutine; }`. Its remarks point to a page titled "Graphics memory overview for the GDK" (NDA). Source: https://docs.xbox.com/reference/system/xmem/structs/xmem_allocation_hooks.md
- **XMemSetWin32HeapTrackingHooks(alloc, realloc, free):** tracking callbacks for Win32 heaps. Source: https://docs.xbox.com/reference/system/xmem/functions/xmemsetwin32heaptrackinghooks.md
- **XMemSetOption(XMEM_OPTION).** Source: https://docs.xbox.com/reference/system/xmem/functions/xmemsetoption. Options:
  - `eXMEMOPT_VALIDATE_XMEMALLOC`: validates that custom XMemAlloc results meet "the alignment, page size, page protections, and cache attributes of the requested memory type."
  - `eXMEMOPT_XMEMALLOCDEFAULT_TAG_VIRTUALALLOC`: tags with 'XmVA'.
  - `eXMEMOPT_SET_XMEM_TAG_TREE_SIZE`
  - `eXMEMOPT_XMEMALLOCDEFAULT_DISABLEPAGESIZEDEMOTION`: "The internal XMem heaps used by XMemAllocDefault are initially created using 2MB pages but ... demote to 64KB pages if they encounter a failure."
  - `eXMEMOPT_XMEMALLOCDEFAULT_TRAPUSEAFTERFREE`
  - `eXMEMOPT_XMEMALLOCDEFAULT_USE64KPAGES`: 64 KB pages with a 512 KB commit granularity.
  - `eXMEMOPT_ALLOW_WRITEABLE_FILEMAPPINGS`: "allows calls to `CreateFileMappingA/W` to succeed when called with writable flags." This implies writable file mappings are blocked by default on console **[Inferred]**.
- **XMemPreallocateFreeSpace(DWORD MemType, BOOL LargeHeap).** Source: https://docs.xbox.com/reference/system/xmem/functions/xmempreallocatefreespace
  - MemType is "the graphics memory type constant that identifies the heap. See XALLOC_ATTRIBUTES."
  - Large heaps serve 4 KB–128 KB allocations; small heaps serve allocations under 4 KB.
  - It is related to `XMemGetAllocationHysteresis` / `XMemSetAllocationHysteresis` (those pages are NDA).
- **XALLOC_ALLOCATOR_IDS.** Source: https://docs.xbox.com/reference/system/xmem/enums/xalloc_allocator_ids
  - Game range: `eXALLOCAllocatorId_GameMin`=0 to `GameMax`=127.
  - Platform reserved: 128–191. This includes:
    - `eXALLOCAllocatorId_D3D`=128
    - `_Audio`=129
    - `_Video`=130
    - `_ApplicationClip`=131
    - `_SmartGlass`=132
    - `_Networking`=133
    - `_AppPlatform`=134
    - `_Input`=135
    - `_ShellAPI`=136
    - `_MultimediaControl`=137
    - `_COM`=138
    - `_CpuProfilers`=139
    - `_WinRT`=140
    - `_RPC`=141
    - `_PIX`=142
    - `_XMem`=143
  - Middleware reserved: 192–255 ("contact its developer account manager to reserve an ID").
  - This confirms that platform components (D3D, audio, networking and others) allocate *through* the title's XMemAlloc hook, i.e. out of title memory **[Inferred from the hook description plus the IDs]**.
- **NDA-only XMem names, confirmed by title** **[NDA-title-only]**:
  - XMemVirtualAlloc, XALLOC_ATTRIBUTES, XMemAlloc, XMemFree, XMemAllocDefault
  - XMemGetAllocationHysteresis / XMemSetAllocationHysteresis
  - XMemGetAllocationStatistics, XMemGetPhysicalMemoryLayout
  - XMemGetWriteWatch / XMemResetWriteWatch / XMemResumeWriteWatch
  - XMemTransferMemory and XMEM_TRANSFER_TYPE ("source and destination of a memory transfer between title, tools, and system")
  - XMEM_BASIC_INFORMATION, XMEM_HEAP_STATISTICS, XMEM_PHYSICAL_MEMORY_LAYOUT, XMEM_WORKING_SET_STATISTICS
  - NDA memory conceptual pages:
    - "Memory" ("deterministic, high-performance physical memory access with predictable resource guarantees")
    - "GDK memory manager technical details"
    - "Diagnostics and memory tracking"
    - "Port a title to the GDK memory manager"
    - "Configuring memory for your title and dev kit"
    - "Virtual Memory Allocator"
    - "Kernel memory usage"
  - Source: https://docs.xbox.com/nda/nda-topic-directory.md

#### 1.3 Attribute macros, memtypes and page protections seen in public Microsoft code [Official code]

- **DirectXTex / DirectXTK12 texture loaders** (Xbox paths). Sources: https://github.com/microsoft/DirectXTex/blob/main/Auxiliary/DirectXTexXboxD3D12X.cpp and https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Kits/DirectXTK12/Src/XboxDDSTextureLoader.cpp
  ```cpp
  MAKE_XALLOC_ATTRIBUTES(eXALLOCAllocatorId_MiddlewareReservedMin, 0,
      XALLOC_MEMTYPE_GRAPHICS_WRITECOMBINE_GPU_READONLY,
      XALLOC_PAGESIZE_64KB, XALLOC_ALIGNMENT_64K, 0 /*GDK only*/);
  *grfxMemory = XMemAlloc(size, attrs);
  ```
- **Other memtypes in the GDK samples:**
  - `XALLOC_MEMTYPE_GRAPHICS_WRITECOMBINE` (Samples/Graphics/FastBlockCompress/FBC_GPU.cpp)
  - `XALLOC_MEMTYPE_GRAPHICS_SHADER_CACHEABLE_NONCOHERENT` (Samples/Graphics/HlslCompile/AcoPipelineState.cpp)
  - `XALLOC_ALIGNMENT_ANY`
  - Repo: https://github.com/microsoft/Xbox-GDK-Samples
- **GDK XMemVirtualAlloc calls** (5 arguments: address, size, allocation type, XMemFlags, protection).
  - Kits/ATGTK/PerformanceTimersXbox.cpp:
    ```cpp
    XMemVirtualAlloc(nullptr, size, MEM_RESERVE|MEM_COMMIT|MEM_64K_PAGES,
                     XMEM_CPU|XMEM_GRAPHICS,
                     PAGE_READWRITE|PAGE_WRITECOMBINE|PAGE_GRAPHICS_READWRITE)
    ```
  - Samples/Graphics/AdvancedESRAM/TransientAllocator.cpp:
    ```cpp
    XMemVirtualAlloc(nullptr, maxSizeBytes, MEM_64K_PAGES|MEM_RESERVE,
                     XMEM_GRAPHICS|XMEM_MAPPABLE,
                     PAGE_READWRITE|PAGE_WRITECOMBINE|PAGE_GRAPHICS_READWRITE)
    ```
  - The FSR3 sample uses `MEM_2MB_PAGES` reservations and `XMemAllocatePhysicalPages(XMEM_2MB_CLUSTERS or MEM_64K_PAGES, &count, pages)`.
  - **Confirmed GDK tokens:** `XMEM_CPU`, `XMEM_GRAPHICS`, `XMEM_MAPPABLE`, `XMEM_2MB_CLUSTERS`, `MEM_64K_PAGES`, `MEM_2MB_PAGES`, `PAGE_WRITECOMBINE`, `PAGE_GRAPHICS_READWRITE`, plus `PAGE_NOCACHE` (from the docs above).
  - **Not seen in GDK code:** `PAGE_GPU_READONLY`, `PAGE_GPU_COHERENT`, `MEM_LARGE_PAGES` (for graphics), `MEM_4MB_PAGES`.
- **Older XDK (Xbox One ERA) code**, for contrast. Sources: microsoft/Xbox-ATG-Samples, XDKSamples, https://github.com/microsoft/Xbox-ATG-Samples
  - `VirtualAlloc(..., MEM_GRAPHICS|MEM_LARGE_PAGES|MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE|PAGE_GPU_COHERENT)` for CPU-written constant buffers and timestamps (IntroGraphics/SimpleCompute).
  - `PAGE_GPU_READONLY` in StreamingDmaDecompression.
  - `AllocateTitlePhysicalPages(GetCurrentProcess(), MEM_LARGE_PAGES|MEM_GRAPHICS, ...)` and `MapTitlePhysicalPages(addr, count, MEM_LARGE_PAGES|MEM_GRAPHICS, PAGE_READWRITE|PAGE_WRITECOMBINE, pages)` (AdvancedESRAM12).
  - `MEM_4MB_PAGES`, plus the comment "mapping physical pages to virtual pages requires either 64k or 4MB pages" (System/MemoryBanks/MemoryBank.h).
  - So: **ERA had 64 KB "large" pages and 4 MB pages via VirtualAlloc flags. The GDK has 64 KB and 2 MB pages via XMemVirtualAlloc** **[Official code, plus Inferred comparison]**.
- **MemoryBanks XDK sample readme** (public .docx in the repo). It demonstrates fixed-address allocations (no pointer fixup), bank switching by remapping physical pages, shared physical pages for ring buffers, and read-only aliases. It warns: "Care must be taken though in mixing certain types of permissions that adjust cache usage, for example write-combine and cacheable." Source: https://github.com/microsoft/Xbox-ATG-Samples/blob/main/XDKSamples/System/MemoryBanks/Readme.docx

#### 1.4 GlobalMemoryStatusEx and title budgets

- **GlobalMemoryStatusEx runs on console.** The GDK SystemInfo sample calls it and shows the results on an "Info page" on console. Source: https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Samples/System/SystemInfo/SystemInfo.cpp **[Official code]**. I found no public statement of exactly what it reports on Game OS (title partition versus whole console) **[Unconfirmed]**.
- **Devkits can emulate a lower-memory console.** A devkit can run in "Anaconda Profiling Mode" or "Lockhart Profiling Mode" (Series X / Series S). `XSystemGetDeviceType` "will return the console mode, as opposed to the actual hardware type." Source: https://docs.xbox.com/reference/system/xsystem/functions/xsystemgetdevicetype.md **[Official doc]**. Whether the profiling modes also enforce the target's memory budget is not stated publicly. The NDA page "Configuring memory for your title and dev kit" probably covers it **[Inferred / NDA-title-only]**.

---

### 2. Direct3D 12.X on console versus PC D3D12

#### 2.1 Resource creation at CPU virtual addresses (placed resources without heaps) [Official code]

- **CreatePlacedResourceX takes a GPU VA instead of a heap.** `ID3D12Device::CreatePlacedResourceX(D3D12_GPU_VIRTUAL_ADDRESS, const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID, void**)` is called with the **CPU pointer returned by XMemAlloc, cast to `D3D12_GPU_VIRTUAL_ADDRESS`**:
  ```cpp
  d3dDevice->CreatePlacedResourceX(reinterpret_cast<D3D12_GPU_VIRTUAL_ADDRESS>(*grfxMemory), &desc,
      D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr, IID_GRAPHICS_PPV_ARGS(ppResource));
  ```
  Source: https://github.com/microsoft/DirectXTex/blob/main/Auxiliary/DirectXTexXboxD3D12X.cpp
  - **CPU VA = GPU VA** for title graphics memory **[Inferred from code; consistent with the NDA-directory description of "XBOX Series X|S graphics memory overview": "unified CPU/GPU address space, 64 KB and 2 MB pages, XMemAlloc heap, and tiled-resource extensions" — NDA-title-only]**.
  - **Pre-tiled data goes in through the resource layout.** The data is memcpy'd into the XMemAlloc block and the resource's `Layout` is set to `0x100 | tileMode`. That is how pre-tiled ("swizzled") texture data is handed to the console driver.
- **The ESRAM samples follow the same pattern.** SimpleESRAM12 creates render targets "by either ID3D12Device::CreatePlacedResourceX(...), if a virtual address is supplied, or ... CreateCommittedResource." Source: https://github.com/microsoft/Xbox-ATG-Samples/blob/main/XDKSamples/Graphics/SimpleESRAM12/SimpleESRAM12.cpp
- **D3D11.X had the same idea.** The XDK D3D11.X API had `ID3D11DeviceX::CreatePlacedResourceX` and `CreatePlacementBuffer(&desc, cpuPtr, ...)`, which wraps a VirtualAlloc'd `MEM_GRAPHICS` pointer as a constant buffer. Source: https://github.com/microsoft/Xbox-ATG-Samples/blob/main/XDKSamples/IntroGraphics/SimpleCompute/SimpleCompute.cpp
- **Other X-suffixed creation and mapping APIs in public samples:**
  - `CreateCommittedResourceX` (FSR3 sample, ffx_gdk.cpp)
  - `RegisterPagePoolX` / `UnregisterPagePoolX`
  - `CopyPageMappingsX` / `CopyPageMappingsBatchX`
  - `ClearPageMappingsX`
  - `D3D12XBOX_PAGE_MAPPING_BATCH`, `D3D12XBOX_PAGE_MAPPING_RANGE`, `D3D12XBOX_PAGE_MAPPING_RANGE_TYPE_INCREMENTING_PAGE_INDICES`
  - `D3D12XBOX_RESOURCE_FLAG_DENY_COMPRESSION_DATA`, `D3D12XBOX_RESOURCE_FLAG_FORCE_TEXTURE_COMPATIBILITY`
  - `D3D12XBOX_CREATE_DEVICE_PARAMETERS`, `GetGpuHardwareConfigurationX`
  - Sources: Xbox-GDK-Samples AdvancedESRAM; Xbox-ATG-Samples AdvancedESRAM12
- **The AdvancedESRAM readme on page pools and GPU page tables** [Official doc in repo]:
  - "The APIs at the core of this sample are ID3D12CommandQueue::CopyPageMappingsX and ID3D12CommandQueue::CopyPageMappingsBatchX. These functions provide the ability to copy CPU page table entries to the GPU TLB on the GPU timeline allowing virtual D3D resources to be mapped to memory pages on the fly."
  - "Page pools are registered with DirectX12 using ID3D12Device::RegisterPagePoolX ... This mapping serves to stage CPU page table entries for directly copying to GPU page tables."
  - Source: https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Samples/Graphics/AdvancedESRAM/readme.md
- **NDA-only names, confirmed by title** **[NDA-title-only]**, from https://docs.xbox.com/nda/nda-topic-directory.md:
  - `CreatePlacedResourceX1` and `CreatePlacedResource1` (Series)
  - `CreateComponentPlacedResourceX` / `X1` / `X2`, `D3D12XBOX_COMPONENT_PLACED_ADDRESSES`
  - `D3D12ConfigureVirtualMemoryX` ("Reserves memory for and initializes the page tables for tracking graphics memory"), `D3D12XBOX_VIRTUAL_MEMORY_CONFIGURATION(_FLAGS)`, and Xbox One `D3DConfigureVirtualMemory`
  - `ID3D12Heap1::GetGpuAddressX`, `GetResourceAllocationInfo2`
  - `QueryResourceResidency` (Series), `IDXGIDevice2::OfferResources` (Series)
  - `SetGpuMemoryPriorityX` ("priority of non-coherent GPU memory traffic against other traffic, such as CPU, audio, and IO")
  - `D3D12ZeroMemoryX`, `D3D12XboxEnableMemoryProfiling`
  - "Direct3D 12 XMemAlloc object types"
  - "Direct3D 12 differences: Windows PC vs GDK Game OS" (the official PC-versus-console D3D12 page; NDA)

#### 2.2 Residency and heap types on console

- **No MakeResident or Evict in the console samples.** None of the ~940 .cpp files in Xbox-GDK-Samples calls `MakeResident`/`Evict` on a console path; a grep for `MakeResident` gives 0 hits. Graphics memory is ordinary committed process memory, so there is nothing to page in or out **[Official code, plus Inferred]**.
- **Residency APIs may still exist on Series.** The NDA directory lists `QueryResourceResidency` and `OfferResources` for Series consoles, so do not claim "no residency API at all" **[NDA-title-only]**.
- **The standard heap types still compile and work on console.** DirectXTK12's `LinearAllocator` uses `CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_UPLOAD)` and `CreateCommittedResource` identically on all platforms, including `_GAMING_XBOX`. Source: https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Kits/DirectXTK12/Src/LinearAllocator.cpp
  - On console, though, toolkit textures loaded through `XboxDDSTextureLoader` are used **in place**, with no upload copy. The DirectXTK12 wiki: data is used "in place" through Xbox One's Unified Memory Architecture (UMA). Source: https://github.com/microsoft/DirectXTK12/wiki/XboxDDSTextureLoader
- **Initial resource states differ.** DirectXTK12 uses different initial states on Xbox: `c_initialCopyTargetState = D3D12_RESOURCE_STATE_COPY_DEST` and `c_initialReadTargetState = GENERIC_READ`, against `COMMON` on PC. Source: https://github.com/microsoft/DirectXTK12/blob/main/Inc/DirectXHelpers.h
- **GraphicsMemory is a single global singleton on Xbox** but per-device on PC. Source: https://github.com/microsoft/DirectXTK12/blob/main/Src/GraphicsMemory.cpp

#### 2.3 Cache flushing and CPU/GPU coherency

- **FlushPipelineX is required before using CPU-written textures.** "NOTE: Flush the GPU caches before using textures created with these functions ... `ID3D12CommandList::FlushPipelineX(D3D12XBOX_FLUSH_IDLE, 0, 0);` ... You may wish to consider more fine-grained flushes." Source: https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Kits/DirectXTK12/Inc/XboxDDSTextureLoader.h
  - This is the clearest public statement that on console the app, not the driver, is responsible for GPU cache coherency after CPU writes into graphics memory **[Official code; interpretation Inferred]**.
- **Fine-grained flush flags in the samples:**
  - `D3D12XBOX_FLUSH_NONE`
  - `D3D12XBOX_FLUSH_BOP_PS_PARTIAL`, `D3D12XBOX_FLUSH_BOP_CS_PARTIAL`
  - `D3D12XBOX_FLUSH_BOP_COLOR_BLOCK_DATA` / `_META`
  - `D3D12XBOX_FLUSH_BOP_DEPTH_BLOCK_DATA` / `_META`
  - `D3D12XBOX_FLUSH_BOP_TEXTURE_L2_INVALIDATE`
  - `D3D12XBOX_FLUSH_RANGE_ALL`
  - These appear when aliasing transient ESRAM/DRAM resources, as in `list->FlushPipelineX(m_flushState, 0, D3D12XBOX_FLUSH_RANGE_ALL)`. Source: https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Samples/Graphics/AdvancedESRAM/TransientAllocator.cpp
- **NDA titles on flushing and coherency** **[NDA-title-only]**:
  - "D3D12XBOX_FLUSH ... flags that control ID3D12GraphicsCommandList::FlushPipelineX and ID3D12CommandQueue::SignalX"
  - "D3D12XBOX_FLUSHPIPELINEX_ARGUMENTS ... Execute Indirect extension that flushes GPU caches"
  - Whitepapers: "Caches and Coherency on the XBOX One GPU", "XBOX One GPU Memory Access: ONION, GARLIC, and more" (the two AMD APU bus paths: coherent and non-coherent)
- **CPU cache attributes on mappings:**
  - Default: CPU-coherent / write-back.
  - `PAGE_WRITECOMBINE` for CPU-write-once GPU data. This is the attribute used for texture loads and transient GPU memory in every public sample.
  - `PAGE_NOCACHE`
  - Source: https://docs.xbox.com/reference/system/xmem/functions/xmemmapphysicalpages
- **Write-combine pitfall when porting** [Inferred, standard x86 behaviour]: reading back from WC memory on the CPU is very slow. Code that relies on reading console WC buffers must change on PC, where upload heaps are also WC.

#### 2.4 ESRAM on Xbox One (D3D11.X / D3D12.X), XG and XGMemory

- **ESRAM size and absence on later consoles.** Xbox One / One S ESRAM is 32 MiB (`c_esramSizeBytes = Mebibytes(32u)`). Source: https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Samples/Graphics/AdvancedESRAM/SharedDefinitions.h
  - "Xbox One X & Xbox Series X|S don't have ESRAM." Source: AdvancedESRAM readme (link above).
  - Hot Chips 2013 also showed 32 MB of ESRAM [Secondhand report]: https://pcper.com/2013/08/microsoft-shows-off-xbox-one-soc-at-hot-chips-25/
- **Low-level ESRAM mapping:** `D3DMapEsramMemory(D3D11_MAP_ESRAM_LARGE_PAGES, address, pageCount, pages)` and `D3DUnmapEsramMemory(...)`. Source: https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Samples/Graphics/AdvancedESRAM/PageAllocator.cpp
- **XG and XGMemory, from the SimpleESRAM12 readme** (public .docx). Source: https://github.com/microsoft/Xbox-ATG-Samples/blob/main/XDKSamples/Graphics/SimpleESRAM12/ReadMe.docx
  - "The XG library provides a simple interface for calculating the number of pages for the different resource types ... Since the actual size, layout, alignment, and metadata structures of DirectX resources are calculated internally this is a required step."
  - "The XGMemory library is the recommended method for mapping resource pages to ESRAM memory ... hides the lower level details of allocating a virtual address space and committing its pages to physical memory while still giving the developer full control over whether each page ... is mapped to DRAM or ESRAM."
  - Mapping schemes shown:
    - Simple
    - Split (a skybox region in DRAM)
    - Metadata-only (color/depth metadata in ESRAM)
    - Random
- **XG/XGMemory API names, confirmed in public code:**
  - `XGMemoryLayoutEngine`, `XGMemoryLayout`, `XGMemoryLayoutMapping`, `XGEsramToken`, `XGSystemToken`
  - `XGComputeOptimalDepthStencilTileModes`, `XGComputeOptimalTileMode` (One), `XGComputeOptimalSwizzleMode` (Scarlett)
  - `XGCreateTexture1D/2D/3DComputer`, `XGCreateTextureComputer`
  - `XGTextureAddressComputer`, `XG_RESOURCE_LAYOUT`, `XG_TILE_MODE`
  - The XG texture descriptor has fields `ESRAMOffsetBytes`, `ESRAMUsageBytes`, `TileMode`, `Pitch`
  - Sources: XDKSamples/Graphics/SimpleESRAM/SimpleESRAM.cpp and https://github.com/microsoft/DirectXTex/blob/main/Auxiliary/DirectXTexXboxTile.cpp
- **More XG names** **[NDA-title-only]**:
  - XGMemoryLayout methods `MapSimple`, `CopyMapping`, `RelinquishMapping`, `GetEsramPageRanges`, `GetFreeEsramPageCount`, `InitializeWithPageCounts` / `InitializeWithPageArrays`
  - XGTextureAddressComputer methods `GetResourceSizeBytes`, `GetResourceSizePages`, `GetMipLevelOffsetBytes`, `CopyIntoSubresource`, `GetSwizzlePatternInfo`
  - "XG Memory is the GDK's auxiliary runtime library for specialized memory mappings, including ESRAM access, for Direct3D 12.x titles on XBOX One."
- **D3D11.X naming** [Official other, 2013]: Microsoft named the Xbox One API "Direct3D 11.x", a superset of D3D 11.2 with "close to metal" runtime performance. Secondhand via AnandTech: https://www.anandtech.com/show/7420
- **Offline tiling and the PC/console boundary.** DirectXTex's Xbox extensions (Tile/Detile, `xtexconv`) "are only usable by Xbox registered developers via the NDA SDKs since it uses a private library [XG]." A `DirectXTex_GXDK_PC_2022` project exists "for PC-hosted content tools for Microsoft GDKX development." Source: https://github.com/microsoft/DirectXTex/wiki/DirectXTexXbox
  - Porting implication **[Inferred]**: console-tiled asset pipelines (XBOX-FourCC DDS) must be replaced with standard DDS/BCn for PC.

#### 2.5 PC GDK versus console platforms, and Microsoft's guidance on moving to discrete GPUs

- **Platform and macro names** (counted across the public samples' build docs and code):
  - Visual Studio platforms: `Gaming.Desktop.x64` (PC), `Gaming.Xbox.XboxOne.x64`, `Gaming.Xbox.Scarlett.x64`
  - Preprocessor macros: `_GAMING_DESKTOP`, `_GAMING_XBOX`, `_GAMING_XBOX_XBOXONE`, `_GAMING_XBOX_SCARLETT`
  - Repo: https://github.com/microsoft/Xbox-GDK-Samples **[Official code]**
  - "Microsoft.Xbox.Pc" is **not** a name I found.
- **The PC GDK is public**: https://github.com/microsoft/GDK. Console extensions ("GDKX", "Microsoft GDK with Xbox Extensions") are NDA. XMem is console-only, per every XMem page's supported-platforms line (above).
- **Docs.xbox.com's PC D3D12 guide redirects to standard Windows docs.** The "Direct3D 12 programming guide" on docs.xbox.com just points to the standard Windows D3D12 docs, including "Memory management in Direct3D 12": "Moving to D3D12 involves doing proper synchronization and management of memory residency." Source: https://docs.xbox.com/build/gdk-and-engines/guides/directx-12-programming-guide.md. That means PC GDK titles use stock D3D12 residency and budgets.
- **No public console-to-dGPU memory page.** I found **no public official Microsoft page** dedicated to moving from console unified memory to discrete GPU memory. The relevant official page, "Direct3D 12 differences: Windows PC vs GDK Game OS", is NDA **[NDA-title-only]**. The ERA porting guide ("memory model changes (ERA memory manager to `XMemAlloc`)") is also NDA-redirected. Sources: https://docs.xbox.com/home/build-first-title/porting-guides.md and the NDA directory.
- **Public PC-side guidance that applies** [Official doc]:
  - **Residency and budgets:**
    - "UMA adapters have one pool, while discrete adapters have two pools."
    - "If an application doesn't stay within its budget, the process will be intermittently frozen ... and/or the creation APIs will return failure."
    - Use `IDXGIAdapter3::QueryVideoMemoryInfo`, `RegisterVideoMemoryBudgetChangeNotificationEvent`, `SetVideoMemoryReservation`, `ID3D12Device1::SetResidencyPriority`, `MakeResident` / `Evict`.
    - Placed resources: 64 KB alignment (4 MB for MSAA).
    - Source: https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency
  - **UMA versus CacheCoherentUMA:**
    - "If the size of upload heaps rivals the size of default textures, a near doubling of memory utilization is available [on discrete]."
    - "Do not assume UMA means all GPU-accessible memory can be freely made CPU-accessible."
    - "upload heaps are actually write-back on CacheCoherentUMA."
    - Source: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_architecture
  - **GPU upload heaps:** `D3D12_HEAP_TYPE_GPU_UPLOAD` uses Resizable BAR to give CPU-writable VRAM ("both the CPU and GPU to directly access the memory simultaneously"). It needs ReBAR on dGPUs; iGPUs use L0. Check support with `D3D12_OPTIONS16::GPUUploadHeapSupported`. This is the nearest PC analogue to writing WC graphics memory directly on console. Source: https://devblogs.microsoft.com/directx/preview-agility-sdk-1-710-0/
  - **Handheld PCs (ROG Xbox Ally, shared memory):** Ally has 16 GB total with 6 GB "dedicated VRAM (shared)"; Ally X has 24 GB total with 8 GB. "For DirectX games, the existing recommendation is to use QueryVideoMemoryInfo to dynamically determine the game budget for video memory." GlobalMemoryStatusEx is a supplement. Source: https://docs.xbox.com/build/gdk-and-engines/handheld/handheld-performance.md and the snippet https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Samples/Handheld/Snippets/GetMemoryInfo.cpp

---

### 3. Xbox OS architecture, title memory, Quick Resume

- **Xbox One ran three OSes on a hypervisor.**
  - At the 2013 reveal, Marc Whitten described an "Xbox OS" (deep hardware access for games), a Windows kernel (apps), and a layer tying them together [Secondhand]: https://www.engadget.com/2013/05/21/xbox-one-runs-three-operating-systems/ and https://news.xbox.com/en-us/?p=11109 [Official other, title only].
  - At Build 2014 (secondhand reports), Frank Savage named a **Host OS** ("the one that boots the console ... owns where everything and how everything works"), a **Shared partition** (shell, apps, networking) and an **Exclusive partition** for games ("Windows 8 that has gone on a massive massive diet"), and said D3D calls go from the Exclusive OS to the Host OS. Sources: https://gamingbolt.com/xbox-one-os-architecture-explained-is-essentially-windows-8 and https://wccftech.com/xbox-one-architecture-explained-runs-windows-8-virtually-indistinguishable/ [Secondhand].
  - "ERA" (Exclusive Resource Allocation) is the Microsoft name that survives in GDK docs ("XBOX One ERA OS") [Official doc]: system-memory-working (above). "SRA" for the shared side is secondhand.
  - The GDK title OS is "Microsoft GDK Game OS" [Official doc]. Its counterpart in public sample text is "SystemOS" ("launching into a fullscreen SystemOS experience (Settings)"). Source: https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Samples/System/SimplePLM/readme.md [Official doc in repo].
  - The Series X IEEE Micro paper abstract describes "a tiered operating system" (Grossman & Andrews 2021, DOI 10.1109/MM.2021.3058629) [Official other, abstract only].
- **Partition accounting** [Official doc]. `XMemGetWorkingSetStatistics` exposes separate Title partition, Tools partition, stack, kernel pool and CPU PTE accounting. `XMemVirtualQuery` reports system- versus game-owned pages. `XALLOC_ALLOCATOR_IDS` reserves 128–191 for platform components that allocate in title memory.
- **Published memory splits:**
  - **UWP on Xbox (official):** games 5 GB, apps 1 GB foreground and 128 MB background. Games get "4 exclusive and 2 shared CPU cores" and "full access to available GPU cycles." Source: https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/system-resource-allocation [Official doc, archived]
  - **Xbox One launch:** 8 GB DDR3, ~5 GB game / 3 GB OS [Secondhand, consistently reported]. Hot Chips 2013: 8 GB DDR3, 256-bit, ~68 GB/s, plus 32 MB ESRAM [Secondhand]: https://pc.watch.impress.co.jp/docs/column/kaigai/612762.html
  - **Xbox One X:** 12 GB GDDR5, 326 GB/s, 9 GB for games / 3 GB system [Secondhand]: https://www.anandtech.com/show/11992/the-xbox-one-x-review/3
  - **Series X:** "16 GB GDDR6 w/ 320b bus ... 10GB @ 560 GB/s, 6GB @ 336 GB/s" [Official other]: https://news.xbox.com/en-us/2020/03/16/xbox-series-x-tech/. Hot Chips: "10GB high memory interleave + 6GB low memory interleave; 20 channels of x16 GDDR6 @14Gbps; DRAM security: full BW crypto, integrity check regions" [Official other]: https://hc32.hotchips.org/assets/program/conference/day1/HotChips2020_GPU_Microsoft_Jeff_Andrews_v2.pdf. Games get 13.5 GB (10 GB "GPU optimal" + 3.5 GB "standard") and the OS 2.5 GB [Secondhand, Digital Foundry via TechRadar]: https://www.techradar.com/news/xbox-series-x-full-specs-revealed-just-how-powerful-is-microsofts-next-gen-console
  - **Series S:** 10 GB GDDR6, 128-bit; 8 GB @ 224 GB/s + 2 GB @ 56 GB/s [Official]: https://www.xbox.com/en-us/consoles/xbox-series-s. Devs were reported to get ~8 GB [Secondhand].
- **Series S memory increase (June 2022 GDK, not 2023).** Microsoft's blog (Aug 4, 2022) said "hundreds of additional megabytes of memory" were made available to Series S developers, giving "more control over memory," which can "improve graphics performance in memory constrained conditions." No exact figure was given. Source: https://developer.microsoft.com/en-us/games/blog/the-june-game-development-kit-gdk-is-available-now/ [Official other]
  - This shows title budgets are OS-policy values that Microsoft can move with OS/GDK updates **[Inferred]**.
  - Release notes also show smaller budget levers, e.g. "Reducing the size of the `StagingBuffer` can now be done when initializing `DirectStorage` on XBOX, freeing up title memory." Source: https://docs.xbox.com/announcements/gdk/release-notes.md [Official doc]
- **Quick Resume and suspend.**
  - Official consumer description: "you can resume multiple games ... game states will be stored directly in the system's SSD," surviving power-off. Source: https://news.xbox.com/en-us/2020/03/16/xbox-series-x-tech/ [Official other]
  - Developer side (public): titles receive PLM suspend/resume through `RegisterAppStateChangeNotification(callback(quiesced))`; "To defer suspend, you must wait to exit this callback". D3D work stops with `ID3D12CommandQueue::SuspendX(0)` and restarts with `ResumeX()`, followed by re-registering frame events. Sources: https://github.com/microsoft/Xbox-GDK-Samples/blob/main/Samples/System/SimplePLM/Main.cpp and Samples/Audio/InGameChat/DeviceResources.cpp [Official code]
  - NDA title: "Direct3D support for suspend and resume" **[NDA-title-only]**.
  - The mechanism (serialising the whole title partition's RAM image to SSD) is **[Inferred / secondhand]**. I found no public Microsoft technical description.
- **Velocity Architecture / SFS as a memory multiplier.**
  - "approximately 2.5x the effective I/O throughput and memory usage" and the GPU "often accesses less than 1/3 of the texture data." Source: https://news.xbox.com/en-us/2020/07/14/a-closer-look-at-xbox-velocity-architecture/ [Official other]
  - Hot Chips: "DRAM benefit: avg 2.5x game art capacity" (HC32 deck above).
  - Porting note **[Inferred]**: on PC, SFS/DirectStorage behave differently and VRAM/RAM pools are separate, so streaming budgets must be re-tuned.

---

### 4. Public talks and posts on console memory

- **"Cross Core Memory Costs"** (public docs.xbox.com article) [Official doc]. Source: https://docs.xbox.com/build/console-features/memory/Cross-Core-Memory-Costs.md
  - Jaguar (Xbox One) versus Hercules (Series) false-sharing costs.
  - Cache-line ping-pong costs 17 cycles on Jaguar and 90 on Hercules.
  - Recommendations: SoA over AoS, 64-byte padding, per-thread queues.
- **XDK/GDK sample readmes:** SimpleESRAM, SimpleESRAM12, AdvancedESRAM, MemoryBanks (cited above).
- **Developer reports on Series S memory** [Secondhand]:
  - Larian cut Series S memory and VRAM use by 10% and 34%: https://www.techspot.com/news/100825-baldur-gate-3-exhibits-impressive-memory-usage-optimizations.html
  - Battlefield 6 devs called the 10 GB "challenging": https://www.tweaktown.com/news/107706/xbox-series-s-limited-10gb-ram-was-challenging-to-deal-with-battlefield-6-devs-say/index.html
- **ESRAM technique talks** (Ubisoft GDC 2016 and others) exist publicly on GDC Vault/archive.org [Secondhand pointers]: https://archive.org/download/GDC2016Mansouri/GDC2016-Mansouri.pdf. Not read in depth.
- **Not found:** a public Microsoft GDC/XFest talk titled "Xbox Series X memory best practices" or "Memory management in the GDK". The GDK memory conceptual pages are NDA.

---

### 5. PIX memory features relevant to porting

- **Custom allocator events** (PIX on Windows 2303.02+, WinPIXEventRuntime 1.0.230302001+). `PIXRecordMemoryAllocationEvent(allocatorId, address, size, metadata)` and `PIXRecordMemoryFreeEvent(...)` show custom-allocator traffic next to VirtualAlloc/HeapAlloc data, under "Title Allocators by Id". Source: https://devblogs.microsoft.com/pix/memory-profiling-support-for-allocations-made-from-a-titles-custom-allocator/ [Official other]
  - The allocator ID scheme mirrors XALLOC allocator IDs, and `eXALLOCAllocatorId_PIX`=142 exists **[Inferred link]**.
  - DirectXTK12 GraphicsMemory has an optional `USING_PIX_CUSTOM_MEMORY_EVENTS` path [Official code].
- **Timing-capture allocation tracking (2020):** VirtualAlloc/HeapAlloc tracking, allocation callstacks, "Unfreed allocations". Source: https://devblogs.microsoft.com/pix/?p=5068
- **GPU memory usage in timing captures:**
  - Local and non-local Budget/Commitment/Usage lanes
  - Demoted memory by residency priority
  - Evict/MakeResident events
  - Paging between local and non-local
  - Note: "PIX only tracks D3D12 resource heaps."
  - This is the main tool for finding where a console-tuned title overflows dGPU VRAM on PC. Source: https://devblogs.microsoft.com/pix/gpu-memory-usage/ (the page notes it describes an older UI). Current docs: https://learn.microsoft.com/en-us/windows/win32/direct3dtools/pix/articles/timing-captures/pix-timing-captures
- **PIX 2505.09 (May 2025):**
  - Memory Usage timeline lane: per allocator plus working set
  - Memory Analysis layout with memory-access sampling, memory map, leak (lifetime) filter, page-size filter and allocation-callstack pivots
  - Working set, page faults and commit metrics
  - Source: https://devblogs.microsoft.com/pix/new-memory-profiling-features-in-timing-captures/
- **GPU upload heap writes:** call `TrackWrite` so PIX sees CPU writes into GPU_UPLOAD heaps (Agility SDK post above).
- **Console PIX memory docs are NDA** **[NDA-title-only]**: "Memory Viewer", "Analyzing memory usage and performance", "PIX custom memory allocators", "Memory Pies", "Analyzing memory usage and performance in Timing Captures".

---

### 6. Porting checklist: console unified memory to PC discrete GPU [Inferred from the above]

1. **Replace every XMem call** with a PC path:
   - `XMemAlloc`/hooks become your own allocator, plus PIX custom-allocator events.
   - Graphics `XMemAlloc` / `XMemVirtualAlloc(XMEM_GRAPHICS)` and `CreatePlacedResourceX` become `ID3D12Heap` + `CreatePlacedResource` (or committed resources).
   - Physical page mapping (`XMemAllocatePhysicalPages` / `CopyPageMappingsX`) becomes reserved resources + `UpdateTileMappings`, or heap aliasing with aliasing barriers.
2. **Drop the CPU-pointer-is-GPU-address assumption.** Any code that writes GPU data through a raw CPU pointer must go through an UPLOAD (or GPU_UPLOAD/ReBAR) heap and a copy, or a Map'd upload buffer.
3. **Budget two pools.** Use `QueryVideoMemoryInfo` for LOCAL and NON_LOCAL, budget-change notifications, `SetResidencyPriority`, and residency management. Console titles have one fixed title budget and no OS demotion.
4. **Rebuild assets.** Console-tiled textures (XG tile/swizzle modes, XBOX DDS FourCC) need standard DDS; the XG library is console-only.
5. **Replace FlushPipelineX / D3D12XBOX_FLUSH** with standard barriers. The PC driver handles cache flushes.
6. **Remove ESRAM, page-pool and aliasing tricks,** or remap them to placed-resource aliasing.
7. **Profile with PIX on Windows** GPU memory lanes (demotion and paging) and the allocation tracking above.

---

#### Source index (main)

- docs.xbox.com public pages:
  - https://docs.xbox.com/build/console-features/memory/system-memory-working.md
  - https://docs.xbox.com/build/console-features/memory/Cross-Core-Memory-Costs.md
  - https://docs.xbox.com/reference/system/xmem/... (pages listed in 1.2)
  - https://docs.xbox.com/nda/nda-topic-directory.md
  - https://docs.xbox.com/llms.txt
- GitHub:
  - https://github.com/microsoft/Xbox-GDK-Samples
  - https://github.com/microsoft/Xbox-ATG-Samples
  - https://github.com/microsoft/DirectXTK12
  - https://github.com/microsoft/DirectXTex
  - https://github.com/microsoft/GDK
- Windows D3D12 docs:
  - https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency
  - https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_architecture
- PIX blogs: https://devblogs.microsoft.com/pix/
- Xbox Wire, Hot Chips 2020 and the GDK blog (URLs inline above).

---

## Appendix C. PC memory APIs and translation options (research pass 3)

*Original title: R3: Mapping a unified-memory console's memory model onto Windows PCs*

Research date: 2026-12-02. Scope: an Xbox Series title runs on PC through D3D12 shims and a D3D12-to-Vulkan layer. The console model is one physical pool that the CPU and GPU share. GPU VA equals CPU VA, there is no residency, and no explicit uploads are needed. The project currently keeps host copies of title memory and finds CPU writes with page protection and `GetWriteWatch`.

Labels: **[C]** means confirmed by the cited source. **[I]** means my inference from confirmed facts. **[S]** means speculative or untested and needs a prototype.

---

### 0. Executive framing

The console contract has three parts. Each one maps differently onto a PC.

1. **Same bytes for CPU and GPU, with no copies.** A PC can do this with zero-copy host-memory import, or with CPU-visible VRAM (ReBAR). Both work, but each has a large performance asymmetry: either the GPU reads system RAM over PCIe, or the CPU reads uncached VRAM.
2. **Same address for CPU and GPU (GPU VA == CPU VA).** No public PC graphics API lets an application choose the GPU VA. You can make the mapping affine instead (GPU VA = CPU VA + constant) by importing or reserving one large contiguous range. Section 1.6 and Section 2.3 cover this.
3. **No residency and no uploads.** WDDM always manages residency. Section 1.5 shows how to make it close to invisible by staying within budget.

Only a cache-coherent UMA machine with enough RAM really behaves like a console. Examples are Strix Halo, Lunar/Panther Lake, Apple M-series (not Windows), and NVIDIA RTX Spark/N1X (Windows on Arm, x86 under emulation). On those machines, approach (1) is close to free. On a discrete GPU, every option is a trade-off.

---

### 1. Direct3D 12

#### 1.1 Heap types, memory pools, CPU page properties

- **[C]** On discrete (NUMA) GPUs, L0 is system RAM and L1 is VRAM. On UMA GPUs only L0 exists, and creating an L1 heap fails. Standard heaps cannot give the CPU VRAM access: L1 requires `CPU_PAGE_PROPERTY_NOT_AVAILABLE`. https://therealmjp.github.io/posts/gpu-memory-pool
- **[C]** Built-in heaps on discrete GPUs: DEFAULT = L1 with no CPU access; UPLOAD = L0 with WRITE_COMBINE; READBACK = L0 with WRITE_BACK. On UMA, UPLOAD is WRITE_BACK if `CacheCoherentUMA` is true and WRITE_COMBINE otherwise. https://therealmjp.github.io/posts/gpu-memory-pool
- **[C]** The spec requires that "`_L0` is required to be in system memory segments" and "`_L1` is required to be in video memory segments for discrete GPUs". It also says "The runtime will never request `WRITE_BACK` with `_L1`." https://microsoft.github.io/DirectX-Specs/d3d/ResourceHeaps.html
- **[C]** The spec says "Persistent Map should not be used on `L1` heaps due to Win7 behavior that keeps such heaps in system memory." https://microsoft.github.io/DirectX-Specs/d3d/ResourceHeaps.html
- **[C]** In `QueryVideoMemoryInfo`, `DXGI_MEMORY_SEGMENT_GROUP_LOCAL` maps to L1 and `NON_LOCAL` maps to L0. https://therealmjp.github.io/posts/gpu-memory-pool

**Implication [I]:** Title memory that the CPU reads (most of it) must be WRITE_BACK to be fast on the CPU. On discrete GPUs, WRITE_BACK exists only in L0, which is system RAM. So "fast for both processors" is not available on discrete hardware.

#### 1.2 `D3D12_FEATURE_ARCHITECTURE1`: UMA, CacheCoherentUMA, IsolatedMMU

- **[C]** `D3D12_FEATURE_DATA_ARCHITECTURE1` has the fields `TileBasedRenderer`, `UMA`, `CacheCoherentUMA`, and `IsolatedMMU`. https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_architecture1
- **[C]** Microsoft's guidance on UMA: "Do not assume UMA means all GPU-accessible memory can be freely made CPU-accessible". When `CacheCoherentUMA` is true, "applications can more strongly entertain abandoning the attribution of heaps and using the custom heap equivalent of upload heaps everywhere", and "upload heaps are actually write-back on CacheCoherentUMA". https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_architecture1
- **[C]** `IsolatedMMU` is TRUE "if the GPU honors CPU page table properties like MEM_WRITE_WATCH … and PAGE_READONLY". In that case GPU writes can make write-watch pages look dirty, including false positives, because GPU writes may be coarser than expected. https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_architecture1
- **[I]** This matters for dirty tracking. On IsolatedMMU hardware, a write-watched title arena that the GPU also writes reports GPU writes as dirty. You must then filter out pages the GPU wrote, or you will re-upload or invalidate needlessly.
- **[C]** UMA texture options: with `D3D12_TEXTURE_LAYOUT_UNKNOWN` plus CPU access, you can use `WriteToSubresource`/`ReadFromSubresource`. `D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE` gives a real CPU pointer if `StandardSwizzle64KBSupported` is reported. https://learn.microsoft.com/en-us/windows/win32/direct3d12/default-texture-mapping
- **[NOT FOUND]** I found no public table of which vendors report `CacheCoherentUMA=TRUE`. Query it at runtime.

#### 1.3 `D3D12_HEAP_TYPE_GPU_UPLOAD` (CPU-visible VRAM)

- **[C]** Introduced in Agility SDK 1.710.0-preview (March 2023). The preview needed Developer Mode. The NVIDIA driver 531.41 supported it on Ampere and newer, AMD supported it on RX 7000 with a preview driver, and Intel supported it in driver 31.0.101.4255. https://devblogs.microsoft.com/directx/preview-agility-sdk-1-710-0/
- **[C]** Retail release came in Agility SDK 1.613.0. It needs "Windows 11 Insider Preview Build 26080 or later". https://devblogs.microsoft.com/directx/agility-sdk-1-613-0/ ([I] 26080 belongs to the 24H2 (26100) branch, so in practice it means Windows 11 24H2 or later.)
- **[C]** Query `D3D12_FEATURE_D3D12_OPTIONS16::GPUUploadHeapSupported`; creating the heap fails if it is false. On discrete GPUs the heap maps to WRITE_COMBINE/L1. On non-coherent UMA it maps to WRITE_COMBINE/L0, and on cache-coherent UMA to WRITE_BACK/L0. The shared flags (`SHARED`, `SHARED_CROSS_ADAPTER`, `ALLOW_DISPLAY`) are not allowed. https://microsoft.github.io/DirectX-Specs/d3d/D3D12GPUUploadHeaps.html
- **[C]** The UMD cap `L1MemoryFullyCpuAccessible` is true on discrete GPUs only when the whole frame buffer is CPU-visible. The spec adds, "We usually do not want to read any of this memory back from GPU, because such reads are inefficient." https://microsoft.github.io/DirectX-Specs/d3d/D3D12GPUUploadHeaps.html
- **[C]** On discrete GPUs this requires Resizable BAR enabled in the BIOS; iGPUs don't need it. https://devblogs.microsoft.com/directx/preview-agility-sdk-1-710-0/
- **[C]** NVIDIA says GPU upload heaps are "supported only if the entire VRAM is CPU-visible". CPU reads go through "PCIe, GPU L2, and VRAM". A `ReadFromSubresource` that read this memory took 2.6 ms in one capture. https://developer.nvidia.com/blog/optimizing-dx12-resource-uploads-to-the-gpu-using-cpu-visible-vram
- **[C]** AMD's guidance:
  - Sequential writes and memcpy perform well. Strides above 32 DWORDs can be about 2x slower than writes to UPLOAD.
  - Reads such as `p[i] += v` are "extremely slow".
  - The heap counts against the LOCAL budget and can be silently migrated to system RAM when over budget.
  - No cache flush or barrier is needed for CPU writes to become visible to the GPU.
  
  https://gpuopen.com/learn/using-d3d12-heap-type-gpu-upload/
- **[C]** Under PIX, WRITE_WATCH forces GPU_UPLOAD resources into system memory, because "WRITE_WATCH resources can't live in discrete video memory" on current Windows. `D3D12_HEAP_FLAG_TOOLS_USE_MANUAL_WRITE_TRACKING` with `ID3D12ManualWriteTrackingResource::TrackWrite` avoids this, and `OPTIONS17::ManualWriteTrackingResourceSupported` reports support. https://devblogs.microsoft.com/pix/pix-and-id3d12manualwritetrackingresource/
- **[I] Key consequence:** `GetWriteWatch` cannot track VRAM-backed (GPU_UPLOAD) memory. If title memory lives in VRAM, you lose the OS write-watch tracker.
- **Driver status 2025–2026:** Support exists on NVIDIA Ampere+ (from 531.41), AMD RX 7000+, and Intel Arc/Xe [C, link above]. I found no newer per-vendor matrix [NOT FOUND]. Always check `GPUUploadHeapSupported` at runtime.

#### 1.4 Opening existing system memory as a heap: `OpenExistingHeapFromAddress`, `…Address1`, `…FromFileMapping`

- **[C]** `ID3D12Device3::OpenExistingHeapFromAddress(const void* pAddress, REFIID, void**)` "Creates a special-purpose diagnostic heap in system memory from an address." The created heap "can persist even in the event of a GPU-fault or device-removed scenario". "It wraps the entire VirtualAlloc region." "Heaps can be used for placed and reserved resources." https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device3-openexistingheapfromaddress
- **[C]** `ID3D12Device13::OpenExistingHeapFromAddress1(address, size, riid, ppv)` adds an explicit size. https://microsoft.github.io/windows-docs-rs/doc/windows/Win32/Graphics/Direct3D12/struct.ID3D12Device13.html
- **[C]** Support is reported by `D3D12_FEATURE_DATA_EXISTING_HEAPS::Supported`. Microsoft says apps "should not make use of this feature except for diagnostic purposes". https://learn.microsoft.com/en-us/windows/desktop/api/d3d12/ns-d3d12-d3d12_feature_data_existing_heaps
- **[C]** Cross-adapter heaps are system memory only. The driver "may need to exclude the heap data from residing in GPU caches". L0 "is not efficient for discrete/NUMA adapter architectures". Cross-adapter sharing "does not work with CreateReservedResource". https://learn.microsoft.com/en-us/windows/win32/direct3d12/shared-heaps
- **[C] How vkd3d-proton implements it** (source read 2026-12-02, `libs/vkd3d/device.c`, `memory.c`, `heap.c`):
  - `OpenExistingHeapFromAddress` calls `VirtualQuery`. It requires `AllocationBase == address`, all pages `MEM_COMMIT`, and a single protection region. It then forwards to `…Address1` with `RegionSize`.
  - `…Address1` builds a CUSTOM heap with WRITE_BACK, L0, `ALLOW_ONLY_BUFFERS`, `SHARED|SHARED_CROSS_ADAPTER`, and 64 KB alignment.
  - The heap is backed by `VkImportMemoryHostPointerInfoEXT` (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT`). If the import fails, it falls back to an ordinary host-visible allocation.
  - `OpenExistingHeapFromFileMapping` = `MapViewOfFile` + `OpenExistingHeapFromAddress` + `UnmapViewOfFile`.
  - `EXISTING_HEAPS` is reported only on Win32 builds and only if `VK_EXT_external_memory_host` exists.
  
  https://github.com/HansKristian-Work/vkd3d-proton/blob/master/libs/vkd3d/device.c
- **[I]** Alignment is effectively the `VirtualAlloc` granularity (64 KB) for the base, plus the Vulkan `minImportedHostPointerAlignment` for base and size (Section 2.2). Only buffers are supported in vkd3d-proton's version.
- **[I]** Through the D3D12-to-Vulkan layer this is the most direct public way to make GPU-addressable memory sit at a CPU VA you chose. The GPU VA is still chosen by the driver (Section 1.6).

#### 1.5 Residency

- **[C]** "GPUs do not yet support page-faulting, so applications must commit data into physical memory while the GPU could access it." API objects become resident when created and are evicted when destroyed. Over budget, "the process will be intermittently frozen … and/or the creation APIs will return failure". Use `IDXGIAdapter3::QueryVideoMemoryInfo` and `RegisterVideoMemoryBudgetChangeNotificationEvent` to track the budget. https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency
- **[C]** Heaps cannot be partially resident (reserved resources are the workaround). `ID3D12Device1::SetResidencyPriority` sets priorities. RT, DS, and UAV heaps default to the HIGH bucket. https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency
- **[C]** `D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT` combined with `MakeResident`/`EnqueueMakeResident` defers residency. `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED` skips zeroing (not guaranteed). https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_flags
- **[I]** To present "no residency" to the title, stay under budget so VidMm never demotes anything. Size the VRAM tier to `Budget - margin` and keep everything else in L0.

#### 1.6 GPU virtual addresses in D3D12: driver-chosen, no app control

- **[C]** In WDDM 2.0 each process has a GPU VA space, and "an allocation … gets assigned a unique GPUVA … constant … for the lifetime of the allocation". https://learn.microsoft.com/en-us/windows-hardware/drivers/display/gpu-virtual-memory-in-wddm-2-0
- **[C]** At the WDDM DDI level, `D3DKMTReserveGpuVirtualAddress`/`pfnReserveGpuVirtualAddressCb` take `D3DDDI_RESERVEGPUVIRTUALADDRESS::BaseAddress`. A non-NULL base asks for exactly that range: it must be 64 KB aligned with a size that is a multiple of 64 KB, and the call fails if the range isn't free. https://msdn.microsoft.com/en-us/library/dn906327(v=vs.85).aspx
- **[I/S]** The D3D12 app API has no way to pass this through. `GetGPUVirtualAddress()` only returns the driver's choice. Calling D3DKMT directly from the app would conflict with the UMD's own VA management. The only realistic way to use it is to own the user-mode driver layer, which you cannot do over closed NVIDIA/AMD UMDs. Not recommended.
- **[C]** `D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT` reports `MaxGPUVirtualAddressBitsPerResource` and `…PerProcess`. When per-resource exceeds per-process, the extra range "can only be leveraged by reserved resources or NULL mapped pages". https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_gpu_virtual_address_support
- I found no public D3D12 proposal (through Agility SDK 1.620/1.722, Oct 2026) that lets apps choose GPU VAs [NOT FOUND]. The October 2026 SDK post lists no VA or residency features. https://devblogs.microsoft.com/directx/?p=14319

#### 1.7 Reserved (tiled) resources as a software GPU address space

- **[C]** `ID3D12CommandQueue::UpdateTileMappings` maps 64 KB tiles of a reserved resource to heap tiles, possibly from several heaps. It supports NULL, SKIP, and `REUSE_SINGLE_TILE` ranges, and runs on the queue timeline. https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-updatetilemappings
- **[C]** Reserved resources require tiled resources tier 1 or higher, and "a fully general page-based residency manager isn't yet feasible" because not every resource type is supported. https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency
- **[I] Technique:** Create one huge reserved buffer R whose size covers the title's GPU-visible address range. Map title page P (64 KB granular) to whichever heap tile holds its data. GPU address = `R.GetGPUVirtualAddress() + (title_va - title_base)`, which is affine, so a 64-bit title pointer in a constant buffer or descriptor can be fixed with one add. Migrating a page between a host-import heap and a VRAM heap is then a remap with no pointer rewriting.
- **Limits [C/I]:**
  - 64 KB granularity, against 4 KB title pages.
  - Remaps cost queue time. AMD Linux sparse updates stalled render queues until a 2025 kernel series. https://hwbusters.com/?p=124346 (secondary source)
  - Cross-adapter heaps (the kind `OpenExistingHeapFromAddress` produces) cannot back reserved resources according to the shared-heaps page, while the `OpenExistingHeapFromAddress` page says they can. Test this on each vendor. [conflict between two Microsoft pages]
- **[C]** Tight-alignment placed buffers can use 8–256 B alignment (`D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`, `D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT` tier 1). Reserved resources are not supported with that flag. https://microsoft.github.io/DirectX-Specs/d3d/D3D12TightPlacedResourceAlignment.html Retail since Agility SDK 1.618. https://devblogs.microsoft.com/directx/agility-sdk-1-716-0-preview-tight-alignment/
- **[I]** Tight alignment lets you place many small buffers that mirror title allocations densely inside one heap without 64 KB padding. That helps an affine "one big heap" layout built from placed buffers.

#### 1.8 Placed resources, aliasing, Enhanced Barriers

- **[C]** In Enhanced Barriers, buffers have no layout. Buffers and simultaneous-access textures can be read and written concurrently in one queue as long as the regions don't overlap. `D3D12_BARRIER_LAYOUT_UNDEFINED` and `D3D12_TEXTURE_BARRIER_FLAG_DISCARD` support aliasing and discard. Support is reported by `OPTIONS12::EnhancedBarriersSupported`. https://microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html
- **[I]** This is the closest D3D12 match to console-style "it's all just memory" synchronization. It removes legacy state tracking for buffers that alias title memory.

#### 1.9 Other 2025–2026 DirectX items (marginal relevance)

- **[C]** GDC 2026: DirectStorage gains Zstandard compression and a Game Asset Conditioning Library, alongside dump files, HLSL `DebugBreak()`, and a PIX tile-mappings viewer. No new memory-model APIs were announced. https://blogs.windows.com/windowsdeveloper/2026/03/11/gdc-2026-announcing-new-tools-and-platform-updates-for-windows-pc-game-developers/
- **[C]** Agility SDK 1.620 (retail, Oct 2026) adds Fence Barriers Tier 1, batched async copies and fills, and GUID texture layouts. 1.722 preview adds GPU-timeline `CopyDescriptors`. https://devblogs.microsoft.com/directx/?p=14319

---

### 2. Vulkan, the layer the D3D12 shims sit on

#### 2.1 Memory types

- **[C]** Without ReBAR, AMD exposes a fixed 256 MB DEVICE_LOCAL|HOST_VISIBLE heap. With SAM/ReBAR, "entire main DEVICE_LOCAL heap is also accessible via a HOST_VISIBLE memory type." https://asawicki.info/news_1740_vulkan_memory_types_on_pc_and_how_to_use_them
- **[C]** Windows firmware typically exposes a 256 MB BAR. WDDM v2+ renegotiates it to full VRAM on ReBAR-capable GPUs, and the KMD then exposes a single `CPUVisible` segment. https://learn.microsoft.com/en-us/windows-hardware/drivers/display/resizable-bar-support

#### 2.2 `VK_EXT_external_memory_host`: import a host pointer

- **[C]** `VkImportMemoryHostPointerInfoEXT` with `HOST_ALLOCATION_BIT_EXT` imports host allocations into `VkDeviceMemory`. https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_external_memory_host.html
- **[C]** `minImportedHostPointerAlignment` applies to both base and size and must be a power of two. https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceExternalMemoryHostPropertiesEXT.html SwiftShader adopted 4096, "the value reported by practically all other implementations". https://swiftshader.googlesource.com/SwiftShader/+/39787acc39ae7468e4f6e699ab0ecd611f85406b%5E%21
- **[C]** Windows coverage on gpuinfo.org is 87.9% of devices (queried 2026-12-02). https://vulkan.gpuinfo.org/listextensions.php?platform=windows
- **[C] NVIDIA Windows bug report (April 2025, driver 576.02):** Imports of 5 GB or more were truncated, apparently to the low 32 bits of the size (7 GB imported → 3 GB accessible). `maxMemoryAllocationSize` was about 4 GB. No NVIDIA reply. https://forums.developer.nvidia.com/t/vulkan-memory-import-size-truncated-on-windows/331810
- **[I]** For a 10–13 GB title arena, import it in 64 KB-aligned chunks of at most 2–4 GB each. A chunked import is still affine per chunk. If you bind chunk-sized `VkBuffer`s, their device addresses are not contiguous across chunks unless you add a reserved/sparse layer (Section 1.7) on top.
- **[C]** Some drivers expose only HOST_VISIBLE/COHERENT or HOST_CACHED types for imports, never DEVICE_LOCAL. Rounding the size up to the alignment fixed an `ERROR_OUT_OF_DEVICE_MEMORY`. https://forums.developer.nvidia.com/t/allocating-memory-in-vulkan-api-with-vk-ext-external-memory-host-extension-outputs-erroroutofdevicememory/181605
- **Performance [C]:** In MJP's test, GPU reads from system RAM ran about 32x slower than VRAM for contiguous access and plateaued near 12.5 GB/s on PCIe 3.0 once data exceeded L2. Small, L2-resident data (64 KB) was nearly free. https://therealmjp.github.io/posts/gpu-memory-pool

#### 2.3 Choosing addresses in Vulkan

- **`VK_EXT_map_memory_placed` (choose the CPU VA of a VkDeviceMemory map):**
  - **[C]** `VkMemoryMapPlacedInfoEXT::pPlacedAddress` with `VK_MEMORY_MAP_PLACED_BIT_EXT` maps memory at an address you choose and replaces existing mappings there. `VK_MEMORY_UNMAP_RESERVE_BIT_EXT` keeps the range reserved after unmap. It was motivated by Wine WoW64, and the spec notes the alternative (mmap + external_memory_host) "restricts usable memory types and heaps and may cost performance". https://docs.vulkan.org/features/latest/features/proposals/VK_EXT_map_memory_placed.html
  - **[C]** Coverage on gpuinfo.org (2026-12-02) is 1.13% on Windows and 77.75% on Linux. https://vulkan.gpuinfo.org/listextensions.php?platform=windows
  - **[I]** It is effectively unavailable on Windows drivers and broadly available on Linux Mesa (RADV/ANV/NVK). On Linux you could map VRAM through the BAR at the title's own CPU address. That makes the CPU VA equal to the title VA for VRAM-backed pages, which is impossible on Windows.
- **Buffer device address capture/replay (choose the GPU VA):**
  - **[C]** `VkMemoryOpaqueCaptureAddressAllocateInfo::opaqueCaptureAddress` (with `VkBufferOpaqueCaptureAddressCreateInfo`). A non-zero value "should be an address retrieved from vkGetDeviceMemoryOpaqueCaptureAddress on an identically created memory allocation". Otherwise "it is likely that VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS errors will occur". https://docs.vulkan.org/refpages/latest/refpages/source/VkMemoryOpaqueCaptureAddressAllocateInfo.html
  - **[C]** Windows support for `bufferDeviceAddressCaptureReplay` is 79.26%. https://vulkan.gpuinfo.org/listfeaturescore12.php?platform=windows vkd3d-proton explicitly disables this feature. https://github.com/HansKristian-Work/vkd3d-proton/blob/master/libs/vkd3d/device.c
  - **[S]** Using arbitrary, invented addresses is outside the spec's intent and fails on implementations that encode metadata in opaque addresses. A probe that tries title-equal addresses and falls back on error is a possible experiment, but don't design around it.
- **[C]** `VK_EXT_device_address_binding_report` is a debug-utils callback that reports GPU VA binds and unbinds (useful for building a reverse map). Windows coverage is 64.65%. https://vulkan.gpuinfo.org/listextensions.php?platform=windows

#### 2.4 Budget, priority, pageable device-local memory, AMD coherent memory

- **[C]** `VK_EXT_pageable_device_local_memory` provides `vkSetDeviceMemoryPriorityEXT`. With `pageableDeviceLocalMemory` enabled, the implementation "may not return VK_ERROR_OUT_OF_DEVICE_MEMORY even if device-local memory appears to be full" and may page out instead. Host-local allocations are never promoted. https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_pageable_device_local_memory.html
- **[C]** Windows coverage: `VK_EXT_memory_budget` 90.93%, `VK_EXT_memory_priority` 78.26%, `VK_EXT_pageable_device_local_memory` 48.39%. https://vulkan.gpuinfo.org/listextensions.php?platform=windows
- **[C]** `VK_AMD_device_coherent_memory` adds DEVICE_COHERENT/DEVICE_UNCACHED types, which are "expected to have lower performance" and are mainly for debugging. https://docs.vulkan.org/refpages/latest/refpages/source/VK_AMD_device_coherent_memory.html

#### 2.5 How vkd3d-proton handles D3D12 GPU VAs

- **[C]** A D3D12 GPU VA is the Vulkan buffer device address (`vkGetBufferDeviceAddress`) of the allocation's backing `VkBuffer`. vkd3d-proton keeps a lock-free radix tree `va_map` for VA → resource lookups. https://github.com/HansKristian-Work/vkd3d-proton/blob/master/libs/vkd3d/va_map.c
- **[C]** For `D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH`, vkd3d-proton allocates the CPU side with `VirtualAlloc(MEM_COMMIT|MEM_RESERVE|MEM_WRITE_WATCH)`, then imports that pointer through `VK_EXT_external_memory_host`. READBACK and DEFAULT heaps return NULL, matching native D3D12. https://github.com/HansKristian-Work/vkd3d-proton/blob/master/libs/vkd3d/memory.c
- **[I] Directly reusable pattern:** "write-watched VirtualAlloc region + host import" is a shipping, working design. One page set gives zero-copy GPU access and OS write tracking together, at the cost of GPU reads over PCIe.

---

### 3. Operating-system level

#### 3.1 Windows virtual memory primitives

- **[C]** `VirtualAlloc2` with `MEM_RESERVE|MEM_RESERVE_PLACEHOLDER` creates a placeholder. You can split it with `VirtualFree(MEM_RELEASE|MEM_PRESERVE_PLACEHOLDER)` and fill it with `MapViewOfFile3(..., MEM_REPLACE_PLACEHOLDER)` or with `VirtualAlloc2(MEM_REPLACE_PLACEHOLDER)`. Only data/pagefile-backed section views can replace placeholders. A non-NULL base must be allocation-granularity aligned. `MEM_ADDRESS_REQUIREMENTS` sets an alignment or range. Requires Windows 10+. https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualalloc2
- **[C]** `MEM_WRITE_WATCH` requires `MEM_RESERVE`, stays on until the region is freed, and is a `VirtualAlloc` flag. https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualalloc
- **[C]** `GetWriteWatch`'s base "must be in a memory region that is allocated by the VirtualAlloc function using MEM_WRITE_WATCH". With `ResetWriteWatch`, a write racing between Get and Reset can be missed; `WRITE_WATCH_FLAG_RESET` makes the operation atomic. https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-getwritewatch
- **[I]** The documented allocators for write watch are `VirtualAlloc`/`VirtualAlloc2`. `MapViewOfFile` and section views can't use it. That conflicts with section-based tricks such as mirrored aliases or placing the same pages at two VAs. You must pick one: aliasable pages or OS write watch.
- **[C]** `MEM_LARGE_PAGES` needs size and alignment that are multiples of `GetLargePageMinimum` and must be used with `MEM_RESERVE|MEM_COMMIT` (and SeLockMemoryPrivilege). `MEM_64K_PAGES` is a hint. `MEM_PHYSICAL` reserves AWE windows. https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualalloc2
- **[S]** Large pages would cut TLB misses for a 10+ GB arena, but dirty tracking then sees only 2 MB granularity. I could not confirm whether `MEM_WRITE_WATCH` combines with large pages; assume it does not.

#### 3.2 Page-protection faults vs write watch vs Linux equivalents

- **[C]** A patent on Windows write watch says write-protect "is significantly slower" than write-watch because write-watch takes no user-visible faults. That is a claim, not a measurement. https://patents.google.com/patent/US7065617
- **[C]** Page-fault cost data points:
  - Bruce Dawson measured about 175 µs/MB of page faults (≈680 ns per 4 KB page), quoted second-hand. https://zeux.io/2014/12/21/page-fault-queue/
  - Linux minimum is about 1050 cycles per fault. https://groups.google.com/g/mechanical-sympathy/c/1Fy9iDavk2c
  - **[I]** A user-mode VEH round trip (fault, then `VirtualProtect` to unprotect, then resume) costs more than a plain minor fault: a few µs per first write per page per tracking epoch. I found no direct Windows VEH measurement [NOT FOUND].
- **[C]** Linux: `UFFD_FEATURE_WP_ASYNC` plus the `PAGEMAP_SCAN` ioctl (`PM_SCAN_WP_MATCHING`) were built specifically to emulate `GetWriteWatch`. Soft-dirty was rejected because VMA merging and `mprotect` cause false positives. https://lwn.net/Articles/940704/ Kernel docs: https://www.kernel.org/doc/html/v6.13/admin-guide/mm/pagemap.html (LWN files it under 6.7.)

#### 3.3 WDDM GPU virtual memory models: where "GPU VA == CPU VA" exists on PC

- **[C]** WDDM 2.0 offers the GpuMmu model (VidMm manages GPU page tables that can point to system or local memory) and the IoMmu model. In IoMmu, "both the CPU and GPU share a common address space and CPU page tables. Only system memory can be accessed … suitable for integrated GPUs", and "both the GPU and CPU can use the same pointer". It "can result in degraded performance due to the overhead of address translation". https://learn.microsoft.com/en-us/windows-hardware/drivers/display/gpu-virtual-memory-in-wddm-2-0
- **[C]** In IoMmu, GPU requests carry a PASID. The IOMMU translates them with the shared page table. The UMD still allocates through VidMm `Allocate` for residency and sharing, and "entirely manages the first level of translation (tile resource address to shared CPU/GPU address)". https://learn.microsoft.com/en-us/windows-hardware/drivers/display/iommu-model
- **[I]** So the console-like address model exists inside some Windows iGPU drivers, but neither D3D12 nor Vulkan exposes it as "use any CPU pointer on the GPU". `IsolatedMMU` (Section 1.2) is the only API-visible sign of it.
- **[C]** D3D12's residency page still says GPUs "do not yet support page-faulting". https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency (PCIe ATS/PRI demand paging is not exposed to graphics apps on Windows [I].)

#### 3.4 Compute-API unified memory (not reachable from the graphics path)

- **[C]** CUDA on Windows has "limited unified memory support" (`concurrentManagedAccess = 0`): system-allocated memory is not GPU-accessible and only `cudaMallocManaged` is unified. HMM, where malloc'd memory is GPU-accessible, is Linux-only and needs kernel 6.1.24+, compute capability 7.5+, and driver 535+ open kernel modules. https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html
- **[C]** The HMM blog says that with HMM, malloc/new/mmap memory "may be accessed from GPU threads, without having to call any CUDA APIs". https://developer.nvidia.com/blog/simplifying-gpu-application-development-with-heterogeneous-memory-management
- **[C]** HIP managed-memory APIs are "implemented on Linux and are under development on Microsoft Windows". Without HMM, `hipMallocManaged` "will act like pinned host memory". XNACK (`HSA_XNACK=1`) is the Linux mechanism. https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/group___memory_m.html
- **[C]** OpenCL 2.0 SVM: fine-grained *system* SVM is optional and queried via `CL_DEVICE_SVM_CAPABILITIES`. NVIDIA Windows 378.66 offered only coarse-grained SVM (2016 data, may be stale). https://streamhpc.com/?p=11495
- **[C]** Intel USM shared allocations migrate between host and device but "doesn't necessarily imply page faults and demand paging". https://community.intel.com/t5/GPU-Compute-Software/USM-Allocations-with-more-than-4G/m-p/1753028
- **[I]** None of these give D3D12 or Vulkan graphics shaders demand-paged access to arbitrary CPU memory on Windows. Interop through external memory shares allocations but adds no coherence or migration. Ignore them for this project unless the target is Linux plus HMM, and even then only compute kernels benefit.

---

### 4. Hardware

#### 4.1 Resizable BAR / Smart Access Memory

- **[C]** Firmware exposes 256 MB by default. Windows WDDM v2+ resizes the BAR to full VRAM after firmware init. https://learn.microsoft.com/en-us/windows-hardware/drivers/display/resizable-bar-support
- **[C]** ReBAR must be enabled in the motherboard UEFI and supported by the BIOS and graphics driver. https://gpuopen.com/learn/using-d3d12-heap-type-gpu-upload/
- **[C]** Game gains from ReBAR: RTX 3090 averaged 3.2% (range 1.2–4.8%). NVIDIA applies it only through per-game whitelist profiles. https://www.techspot.com/review/2234-nvidia-resizable-bar/
- **[C]** Turing (RTX 20/GTX 16) has no official ReBAR; only a community UEFI mod adds it. https://www.tomshardware.com/pc-components/gpus/nvidia-turing-graphics-cards-get-resizable-bar-support-if-youre-willing-to-flash-a-modified-uefi
- **[I]** NVIDIA's whitelist applies to the driver's own promotion heuristics. Explicit `GPU_UPLOAD` and Vulkan BAR memory types only need ReBAR active.

#### 4.2 Bandwidth and latency asymmetry on discrete GPUs (measured)

MJP's test system: RTX 2080, PCIe 3.0, Ryzen 9 5900X, DDR4-3600. https://therealmjp.github.io/posts/gpu-memory-pool

| Path | Measured |
|---|---|
| CPU write, 16 MB to system RAM (1 core) | ~15.5 GB/s |
| CPU write, 16 MB to CPU-visible VRAM | ~11.6 GB/s |
| CPU read, 16 MB uncached system RAM | ~4 ms |
| CPU read, 16 MB CPU-visible VRAM | **26.66 ms (~0.6 GB/s)** |
| GPU read of system RAM, buffer larger than L2 | ~12.5 GB/s effective; ~32x slower than VRAM |
| GPU read of system RAM, 64 KB (L2-resident) | ≈ same as VRAM |

- **[C]** GPU latency to host memory reaches "nearly a microsecond on RX 9070" but stays unchanged on Strix Halo. https://old.chipsandcheese.com/?p=37437
- **[C]** Xbox Series X: 16 GB GDDR6 on a 320-bit bus, 10 GB at 560 GB/s and 6 GB at 336 GB/s. https://xbox.com/consoles/xbox-series-x
- **[I]** A title that touches 5–10 GB/frame-second of GPU data cannot run from host memory over PCIe 4.0 (~32 GB/s theoretical, from MJP above). Hot GPU data must live in VRAM. Conversely, title CPU code that reads VRAM pointers is about 25x slower than DRAM. **Some bytes must therefore exist in two places on a dGPU.** The design choice is only how to decide which bytes, and how to keep the copies coherent.

#### 4.3 PCs with console-like memory

| Platform | Memory | Coherence / OS notes |
|---|---|---|
| **AMD Strix Halo** (Ryzen AI Max+ 395) | Up to 128 GB LPDDR5X (256-bit); VGM can carve up to 96 GB as "dedicated" | [C] VGM is presented "as VRAM", "virtually identical to VRAM from the perspective of the operating system", and the iGPU can reach 112 GB total on a 128 GB system. https://www.amd.com/en/blogs/2025/faqs-amd-variable-graphics-memory-vram-ai-model-sizes-quantization-mcp-more.html [C] Die-to-die link "part of the coherent fabric". The 32 MB MALL serves the GPU, and CPU accesses look it up "likely to keep the CPU and GPU coherent". Zero-copy (`CL_MEM_ALLOC_HOST_PTR`) bypasses MALL. https://old.chipsandcheese.com/?p=37437 |
| **AMD Strix Point / Phoenix** | Shared DDR5/LPDDR5; VGM on Ryzen AI 300+ | [C] VGM introduced with Ryzen AI 300. Same AMD FAQ as above. |
| **Intel Lunar Lake** | Up to 32 GB LPDDR5X on-package, 128-bit | [C] https://www.anandtech.com/show/21425/intel-lunar-lake-architecture-deep-dive-lion-cove-xe2-and-npu4 (CacheCoherentUMA value not found publicly; query it.) |
| **NVIDIA RTX Spark (N1X)** | Up to 128 GB unified; 20-core Arm CPU + Blackwell 6,144 CUDA cores | [C] Unveiled May 31 2026; laptops and desktops ship from fall 2026; runs Windows on Arm, so x86 apps go through Prism emulation. https://www.tomshardware.com/laptops/nvidia-enters-the-windows-pc-market-with-rtx-spark [C] On Windows, DXGI reported ~96 GiB "dedicated", and each GPU allocation is charged against system commit, so a larger page file is needed. NVIDIA said the cause is not in its driver. https://forums.developer.nvidia.com/t/rtx-spark-on-windows-cuda-allocations-consume-system-commit-even-with-96-gib-dedicated-gpu-memory/386453 |
| **DGX Spark (GB10)** | 128 GB LPDDR5X, 273 GB/s, coherent | [C] CPU and GPU are joined by NVLink-C2C with AMBA CHI coherency. https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/nvidia-gb10-superchip-whitepaper.pdf (Ships with Linux/DGX OS.) |
| **Apple M-series** | True UMA | [C] `MTLStorageModeShared` is the default on Apple silicon, and "the CPU and the GPU share system memory". https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus.md Not a Windows target. |

**[I] Fit for an Xbox Series executable:**
- Strix Halo is the best existing Windows fit: x86-64, coherent, enough capacity, and 256 GB/s versus the Series X's 336–560 GB/s.
- Lunar/Panther Lake are architecturally right but capped at 32 GB and slower.
- RTX Spark has the ideal memory model but needs x64 emulation on Arm, which is a large confound.
- DGX Spark is Linux-only.

On every UMA system, the VGM/"dedicated" carve-out means host-imported memory (L0) and "dedicated" VRAM are still separate WDDM segments, even though it is all the same DRAM. Budget the system-RAM side for the imported arena.

---

### 5. Dirty-tracking strategies (technique and costs)

| Method | Granularity | Steady-state cost | Notes |
|---|---|---|---|
| `MEM_WRITE_WATCH` + `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` | 4 KB | Kernel scan per query, proportional to the range; no fault per write | [C] Only for `VirtualAlloc` memory (link 3.1). [C] Not possible for VRAM/GPU_UPLOAD (PIX link 1.3). [C] On `IsolatedMMU` GPUs, GPU writes can set bits (link 1.2). Proven in vkd3d-proton (2.5). |
| `VirtualProtect` + VEH | 4 KB (or coarser) | One fault per first write per page per epoch, plus a re-protect syscall per epoch | [I] Several µs per fault. Works on section views and placeholders, unlike write watch. Conflicts with other exception handlers. shadPS4 hit handler conflicts. https://shadps4.net/index.php/category/developing |
| Linux `UFFD_WP_ASYNC` + `PAGEMAP_SCAN` | 4 KB | No user faults; batch scan | [C] Built to emulate GetWriteWatch (link 3.2). Linux only. |
| Soft-dirty (`/proc/pid/clear_refs`) | 4 KB | Cheap | [C] False positives from VMA merging and mprotect (link 3.2). |
| Hash / compare on use | Arbitrary | O(bytes) per check | [I] No OS support needed. Good for small, rarely-written blocks (descriptor tables, constant buffers). |
| GPU-side compare | Arbitrary | GPU bandwidth | [S] Copy the host region into a staging VRAM buffer, compare against the VRAM copy in a compute shader, and only update texture/tiled copies for changed tiles. Moves the hashing cost to the GPU. Untested here. |
| Page-granular bitmaps (bookkeeping) | 4 KB | O(pages) with `countr_zero` | [C] yuzu's buffer cache rewrite uses per-buffer 4 KB bitmaps and a flat 32 MiB page→buffer array. It reports up to 84% (RTX 3070, OpenGL) and 223% (Vega iGPU) speedups. https://yuzu-mirror.github.io/entry/yuzu-bcr |

**[I] Granularity trade-offs:**
- 4 KB matches the OS tracker.
- 64 KB matches D3D12 tiles, placed-resource alignment, and the VirtualAlloc allocation granularity.
- Write watch can track at 4 KB while uploads and remaps coalesce to 64 KB runs.

**[I] The GPU→CPU direction (GPU writes that the title later reads)** needs a separate mechanism:
- Write-back on fence, or
- Protect the CPU copy as no-access after a GPU write and fault it in lazily.

With zero-copy host import this direction is free: the GPU writes straight into title memory, coherently, over PCIe.

---

### 6. Synthesis: what "unified memory on PC" can actually look like

Facts this rests on:
- (a) No public API lets you choose the GPU VA (1.6, 2.3).
- (b) You *can* choose the CPU VA of GPU-accessible system memory, through `OpenExistingHeapFromAddress1` or `VK_EXT_external_memory_host` (1.4, 2.2).
- (c) You cannot choose the CPU VA of VRAM on Windows: `VK_EXT_map_memory_placed` has 1.13% coverage (2.3).
- (d) CPU reads of VRAM run at about 0.6 GB/s, and GPU reads of system RAM are about 32x slower than VRAM (4.2).

From these:

- **The title's own address space must be backed by system RAM on Windows dGPUs.** This is unavoidable if the title dereferences its pointers on the CPU at native speed. [I]
- **GPU visibility of that RAM can be zero-copy.** Import the arena once, in chunks of 4 GB or less, at 64 KB alignment. GPU VA = chunk_base_gpu + (title_va − chunk_base_cpu), which is affine and not identity. Translate title GPU pointers (descriptors, indirect arguments, root VAs, shader-loaded 64-bit pointers) with one add per chunk. Bound the chunk lookup by aligning chunks to a power of two. [I]
- **Bandwidth-critical GPU data becomes a VRAM cache over that RAM.** Render targets, depth, UAV-written buffers, and large textures are typical. Write watch on the arena invalidates the VRAM copy when the CPU writes. GPU writes go back to RAM on fence, or lazily on CPU fault. This is CPU/GPU "HMM in software". [I]
- **On cache-coherent UMA** (Strix Halo, Intel iGPUs reporting `CacheCoherentUMA`, RTX Spark), skip the VRAM cache and use the imported arena directly for everything except render targets, which may still benefit from DEFAULT layouts or compression. [I]

---

### 7. Ranked options for translating unified memory to PC

Ranking for **discrete GPUs on Windows** first, with notes for APUs.

#### Rank 1: Zero-copy host-imported title arena + write watch + selective VRAM cache (hybrid)
- **How:**
  1. Allocate the title arena with `VirtualAlloc(MEM_RESERVE|MEM_COMMIT|MEM_WRITE_WATCH)` at the title's VA.
  2. Import it through `OpenExistingHeapFromAddress1` (D3D12) or `VkImportMemoryHostPointerInfoEXT` (Vulkan), in chunks of at most 4 GB.
  3. Translate GPU pointers affinely.
  4. Promote GPU-hot ranges (RTs, textures, large read-mostly buffers) into DEFAULT/VRAM copies.
  5. Invalidate on `GetWriteWatch` hits, and write back GPU-dirty pages on fence.
- **Pros:**
  - The CPU side runs at native DRAM speed.
  - The GPU sees every CPU write with no upload for unpromoted data.
  - GPU writes into unpromoted memory are coherent for free.
  - It reuses a pattern vkd3d-proton already ships.
  - It works on every vendor that has `VK_EXT_external_memory_host` (87.9% on Windows).
- **Cons:**
  - Unpromoted GPU reads are capped at PCIe speed (~12–25 GB/s).
  - Choosing what to promote is a heuristic problem.
  - The NVIDIA >4 GB import truncation bug forces chunking.
  - Cross-adapter or host-import heaps may bypass GPU caches.
  - `OpenExistingHeapFromAddress` is officially "diagnostic only".
  - Write-watch false positives on IsolatedMMU GPUs.
- **Requirements:** `VK_EXT_external_memory_host` (or `D3D12_FEATURE_EXISTING_HEAPS`), and 64 KB / `minImportedHostPointerAlignment` alignment.
- **Status:** components confirmed, combination [I], performance [S].

#### Rank 2 (and Rank 1 on APUs): Cache-coherent UMA direct mode
- **How:** On `UMA && CacheCoherentUMA`, run Rank 1 with promotion disabled except for render targets. Use the WRITE_BACK L0 custom heap ("upload heaps everywhere").
- **Pros:** Closest to console semantics, with no copies and the same DRAM. Strix Halo GPU→host latency is unchanged compared with local memory.
- **Cons:**
  - Only a minority of PCs qualify.
  - The VGM carve-out splits the budget.
  - RTX Spark needs x64 emulation and suffers WDDM commit-charge issues.
- **Requirements:** a runtime check of `D3D12_FEATURE_DATA_ARCHITECTURE1`.
- **Status:** [C] guidance from Microsoft; [S] for this workload.

#### Rank 3: Shadow copies + better dirty tracking (current design, refined)
- **How:**
  - Keep host copies.
  - Replace VEH page protection with `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` where memory is `VirtualAlloc`-backed.
  - Use yuzu-style 4 KB bitmaps and coalesce uploads to 64 KB.
  - Upload through GPU_UPLOAD heaps (ReBAR) for sequential writes instead of a staging copy.
- **Pros:** Full GPU speed for all GPU data; no reliance on host-import paths; ReBAR shortens the upload path.
- **Cons:**
  - Double memory.
  - Per-frame scan and upload cost.
  - GPU→CPU readback still needs explicit sync.
  - Write watch is unavailable on mapped views and VRAM.
- **Requirements:** none beyond today's; ReBAR and Windows 11 24H2+ for GPU_UPLOAD.
- **Status:** [C] techniques.

#### Rank 4: Reserved-resource "GPU address space" layered over Rank 1 or 3
- **How:** Create one reserved buffer the size of the title's GPU address range. `UpdateTileMappings` points each 64 KB tile at a host-import heap tile (cold) or a VRAM heap tile (hot). GPU VA = R_base + offset gives one affine translation for the whole arena, and migration is a remap instead of a pointer rewrite.
- **Pros:** One constant offset; transparent promotion and demotion; it is how the console's own GPU page tables behave.
- **Cons:**
  - 64 KB granularity.
  - Remaps cost queue time (Linux AMD stalls were historically bad).
  - Conflicting Microsoft docs on whether host-import or cross-adapter heaps can back reserved resources.
  - Buffer-only.
  - Tier requirements.
- **Status:** [S]. Prototype first.

#### Rank 5: VRAM-backed title memory via ReBAR (`GPU_UPLOAD` / DEVICE_LOCAL|HOST_VISIBLE)
- **How:** Put write-combined, GPU-heavy title allocations (e.g., ones the title itself requested as WC or GPU-only) in CPU-visible VRAM.
- **Pros:** Full GPU bandwidth with no copies, and CPU sequential writes reach ~75% of DRAM speed.
- **Cons:**
  - CPU reads run at ~0.6 GB/s.
  - On Windows you cannot place the mapping at the title's VA (no map_memory_placed), so the title's CPU pointers break unless you rewrite them.
  - No OS write watch on VRAM.
  - Counts against the LOCAL budget.
  - On Linux with `VK_EXT_map_memory_placed` (77.75% coverage), the VA problem disappears.
- **Requirements:** ReBAR plus Windows 11 24H2+, or Linux Mesa.
- **Status:** [C] mechanisms; usable only for a narrow subset of memory [I].

#### Rank 6 (not viable on Windows today): Choose GPU VA = CPU VA
- **Options:**
  - BDA capture/replay with invented addresses ([S], against spec intent).
  - Direct `D3DKMTReserveGpuVirtualAddress(BaseAddress)` ([S], conflicts with the closed UMD).
  - WDDM IoMmu/SVM (driver-internal, iGPU only).
  - CUDA/HIP unified memory and HMM (Linux-only, not graphics).
- **Pros:** Would remove pointer translation entirely.
- **Cons:** No supported path; fragile; vendor-specific.
- **Status:** documented as unavailable [C]; workarounds [S].

#### Decision checklist for runtime selection [I]
1. `CacheCoherentUMA` true → Rank 2.
2. `UMA` true but not cache-coherent → Rank 1, with the WRITE_COMBINE vs WRITE_BACK choice benchmarked per device.
3. Discrete GPU with external-memory-host support → Rank 1, adding Rank 4 once prototyped. Use Rank 3's uploads (via GPU_UPLOAD when `GPUUploadHeapSupported`) for promoted data.
4. Fallback → Rank 3.
5. On Linux, add `VK_EXT_map_memory_placed` and `PAGEMAP_SCAN` to make Rank 5 and better tracking possible.

---

## Appendix D. Emulators, recompilations, translation layers and ports (research pass 4)

*Original title: R4: Prior art. How emulators, static recompilers and translation layers handle a console's unified CPU/GPU memory on PC*

Research date: 2026-12-02. Public sources only. Each fact is followed by its source. Labels:
- **[C]** Confirmed from primary source: project source code, official blog, release notes, or a project issue/PR.
- **[S]** Secondary: press coverage, a forum repost, or a third-party docs mirror.
- **[I]** My inference or recollection. It was not re-verified in this session.

Several primary sites refused automated fetches: dolphin-emu.org (403), rpcs3.net/blog (403), blog.ryujinx.org (DNS failure; the Ryujinx GitHub repository is gone), mintlify mirrors (410) and neogaf (403). For those projects I used source code, GitHub PRs and issues, and mirrors instead.

---

### 0. The common problem in one paragraph

On every console covered here, the CPU and GPU address the same DRAM. They either share it fully (Xbox 360, PS4, PS5, Switch, Xbox One/Series) or the GPU can read and write main RAM directly (PS3 RSX reading XDR; GameCube/Wii EFB copies to main RAM). Games therefore:
1. write vertex, index, texture and constant data with the CPU and hand the GPU a raw pointer, with no API-level "upload" call;
2. let the GPU write data into RAM (render-to-texture resolves, compute output, stream-out, histograms, occlusion results) that the CPU or a later GPU pass then reads at the same address.

On a discrete-GPU PC, every emulator has to keep a **shadow copy on the GPU** and decide **when that copy is stale** (after a CPU write) and **when guest RAM is stale** (after a GPU write). Every project below is a variation on four mechanisms:
- (a) page-protection or fault-based write tracking;
- (b) hashing or content comparison;
- (c) API-level hooks: lock/unlock, cache-flush calls, fences;
- (d) on GPU writes, either eager readback or lazy, fault-driven readback.

---

### 1. Xenia / Xenia Canary (Xbox 360)

**Guest memory model.** 512 MB of GDDR3 is shared by the CPU and GPU. There is also 10 MB of eDRAM attached to the GPU daughter die that holds render targets. Its contents reach main memory only through explicit "resolve" copies. [C] Xenia blog, 2021-04-27, "Leaving no pixel behind": https://xenia.jp/updates/2021/04/27/leaving-no-pixel-behind-new-render-target-cache-3x3-resolution-scaling.html

**Host mapping of guest memory.**
- The `Memory` class says: *"The memory is backed by a memory mapped file and is placed at a stable fixed address in the host address space."* [C] https://raw.githubusercontent.com/xenia-canary/xenia-canary/canary_experimental/src/xenia/memory.h
- The virtual membase is "often something like 0x100000000". The physical membase is "often something like 0x200000000". [C] same file
- Views of the same file mapping sit at 0x00000000, 0x40000000, 0x7F000000, 0x80000000, 0x90000000, 0xA0000000, 0xC0000000 and 0xE0000000, plus a "physical" view. So the physical RAM is aliased into several guest virtual windows on the host by mapping the same section multiple times. [C] same file
- `PhysicalHeap` instances cover 0x7F000000, 0xA0000000, 0xC0000000 and 0xE0000000: *"Physical ranges are used by the audio and graphics subsystems representing hardware wired directly to memory in the console."* [C] same file
- `TranslatePhysical` masks the address with 0x1FFFFFFF and adds `physical_membase_`. On Win32, 0x1000 is added for addresses at or above 0xE0000000. [C] same file

**Write tracking ("watches").**
- The scheme is described as *"simple per-system-page protection without reference counting or stored ranges."* Invalidation callbacks are *"One-shot callbacks for invalidation of various kinds of physical memory caches."* A fired page *"is not watched anymore until requested again later."* [C] memory.h
- Read watches also exist: the page is protected no-access, and the first access fires the callback. [C] memory.h
- `EnablePhysicalMemoryAccessCallbacks` arms watches "snapped to system page boundaries". [C] memory.h
- Data providers must write through the host physical heap directly, because watches only fire through the guest virtual views. This is the "write through a non-protected alias" trick. [C] memory.h

**GPU side: "SharedMemory".**
- `kBufferSizeLog2 = 29`, so the GPU holds one 512 MB buffer mirroring all of guest physical RAM. Shaders address it with Xenon physical addresses. It holds unconverted textures, resolve targets, and vertex and index data. [C] https://raw.githubusercontent.com/xenia-canary/xenia-canary/canary_experimental/src/xenia/gpu/shared_memory.h
- Each page has two bits, `valid` and `valid_and_gpu_written`, stored in 64-page blocks. [C] shared_memory.h / shared_memory.cc
- `RequestRange()` uploads invalid pages before use. `MakeRangeValid()` marks pages valid and calls `EnablePhysicalMemoryAccessCallbacks(..., true, false)` to write-protect them. A later CPU write faults into `MemoryInvalidationCallback`, which clears the valid bits and fires range watches (for example, the texture cache). [C] https://raw.githubusercontent.com/xenia-canary/xenia-canary/canary_experimental/src/xenia/gpu/shared_memory.cc
- Range watches are bucketed in 4 MB buckets (`kWatchBucketSizeLog2 = 22`). [C] shared_memory.h
- **Granularity lesson (with numbers).** The comment in `shared_memory.cc`: *"It's a lot cheaper to upload some excess data than to catch access violations."* With 4 KB callbacks, one software-rendered game ran at 4 FPS. Widening the invalidation took CPU cost per frame from 3 ms (64 KB regions) to 0.7 ms (256 KB regions). The widening uses lzcnt/tzcnt so it stops at GPU-written pages and never discards GPU-produced data. [C] shared_memory.cc. The blog confirms "4 KB pages, with a 256 KB region invalidated around touched locations". [C] Xenia blog 2021
- **GPU writes** (`RangeWrittenByGpu`) fire watches so that, for example, *"resolved data is loaded to the texture"*. The pages are marked valid and GPU-written, so they are not re-uploaded until the CPU modifies them. [C] shared_memory.cc
- **GPU-written data is NOT copied back to CPU memory.** The blog says: *"GPU-generated data is not mirrored in CPU-visible memory in Xenia."* Resolves and memexport live only in the GPU shadow copy. Invalidation is careful not to overwrite GPU-written pages with stale CPU data. [C] Xenia blog 2021. Implication [I]: games that read resolve output with the CPU see stale data. Xenia accepts this trade by default.
- **Correction / addendum.** Community config files and user reports show optional cvars `d3d12_readback_resolve` and `d3d12_readback_memexport`, both default off. The memexport help reads: *"Read data written by memory export in shaders on the CPU"*. It forces mid-frame sync at a large performance cost. One user reported that the resolve readback roughly halved Forza Horizon FPS but fixed car thumbnails. The xenia-edge fork *removed* the memexport readback path. [S] https://retro.aurora7795.duckdns.org/Emulation/roms/xbox360/xenia.config.toml , https://newreleases.io/project/github/has207/xenia-edge/release/a84f4d1. I could not locate these cvar definitions in the canary_experimental files I fetched (gpu_flags.cc and the first 100 KB of d3d12_render_target_cache.cc).
- **D3D12 backend.** The 512 MB buffer is created with `CreateReservedResource` (a tiled/sparse buffer) when `cvars::tiled_shared_memory` is set and tiled resources are supported. Tile heaps are allocated on demand (4 MB preferred, `kHostGpuMemoryOptimalSparseAllocationLog2 = 22`) and mapped with `UpdateTileMappings`. Otherwise it uses a committed 512 MB buffer, with the warning that "video memory usage may increase significantly". Uploads go through an upload buffer pool with `CopyBufferRegion`. Raw SRV and UAV views cover the whole buffer. [C] https://raw.githubusercontent.com/xenia-canary/xenia-canary/canary_experimental/src/xenia/gpu/d3d12/d3d12_shared_memory.cc
- **Resolution scaling.** *"Xenia maintains a 2 GB — 512 MB x 2x2 — virtual address space on the GPU for resolution-scaled render-to-texture data"*. It is sparse, and only rendered-to regions are backed. Sparse binding support is now required. Wrongly marked render-to-texture ranges cause flashing or blank images. [C] Xenia blog 2021 (second half)
- **eDRAM.** There are two paths:
  - The ROV path is a full output merger in pixel shaders and gives the most accuracy.
  - The host render target path tracks eDRAM ownership per range and copies only when format, width or MSAA change.
  - New cache vs old (GTX 1070): Halo 3 lobby 79.8 → 23.5 ms (3.4x); Sonic 19.5 → 9.2 ms. [C] Xenia blog 2021
- **Traces.** The trace dumper downloads GPU-written ranges through a readback buffer (`PrepareForTraceDownload`, `InitializeTraceSubmitDownloads`). Readback exists only for debugging. [C] d3d12_shared_memory.cc

**Lesson.** Mirror the whole unified RAM as one sparse GPU buffer. Track CPU writes with one-shot page protection at coarse invalidation granularity. Treat GPU-written pages as authoritative on the GPU, and read them back only behind opt-in toggles.

---

### 2. Xbox 360 static recompilation: XenonRecomp / UnleashedRecomp / ReXGlue

#### XenonRecomp (hedge-dev)
- Every recompiled function receives the CPU context plus *"the base address pointer, as the Xbox 360 CPU uses 32-bit pointers."* Guest address `A` maps to `base + A`. [C] https://raw.githubusercontent.com/hedge-dev/XenonRecomp/main/README.md
- Loads byte-swap on read and stores swap back before writing. *"All the memory loads and stores are marked volatile to prevent Clang from doing unsafe code reordering."* Vector registers are reversed as a whole 16-byte unit. [C] README
- An earlier design used an 8 GB virtual allocation (for the indirect-call table past the image) *"but it had too much memory pressure."* [C] README
- MMIO is unimplemented. *"This project does not provide a runtime implementation."* There is no GPU emulation. [C] README
- XenonRecomp is described as legacy and frozen, superseded by ReXGlue. [S] search summary https://github.com/bitedits/XenonRecomp

#### UnleashedRecomp (Sonic Unleashed PC port)
- Guest memory is one block reserved and committed at a preferred fixed address of `0x100000000` with `VirtualAlloc(..., PPC_MEMORY_SIZE, MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE)`. If that fails, the OS chooses the address. Linux uses `mmap` with the same pattern. The first 4 KB is made `PAGE_NOACCESS` to catch null derefs. [C] https://raw.githubusercontent.com/hedge-dev/UnleashedRecomp/main/UnleashedRecomp/kernel/memory.cpp
- `Translate(offset) = base + offset`, and `MapVirtual(host) = host - base`. [C] memory.h
- **There is no GPU memory emulation.** The port hooks the game's D3D9-like (Xbox D3D) calls instead of emulating Xenos:
  - `LockTextureRect` and `LockBuffer` allocate a backing store in guest heap memory (`g_userHeap.AllocPhysical`) and return its guest address.
  - On unlock, the renderer (Plume, the RHI over D3D12/Vulkan) copies from that guest memory into a per-frame `UploadAllocator`, using 16 MB upload buffers. The copy is a plain `memcpy` for textures and a byte swap for vertex and index buffers (`*dest = ByteSwap(*src)`).
  - If a GPU upload heap is available, it maps the destination buffer directly and writes swapped data in place. Otherwise it uses `copyBufferRegion`. [C] https://raw.githubusercontent.com/hedge-dev/UnleashedRecomp/main/UnleashedRecomp/gpu/video.cpp
- **Lesson.** "Guest memory is host memory" for the CPU. Coherency with the GPU is solved at the graphics API boundary (lock/unlock). This works because the game used the Xbox D3D API rather than writing PM4 or raw GPU memory everywhere. No dirty tracking is needed.

#### ReXGlue SDK (successor; Xenia-derived runtime)
- *"The runtime maps the whole guest address space at one host base, the `u8* base`"*. Physical RAM (512 MiB) is also visible at `base + 0x100000000`. [C] https://docs.rexglue.com/runtime/memory/
- Physical views:
  - 0xA0000000: 64 KiB pages.
  - 0xC0000000: 16 MiB pages.
  - 0xE0000000: 4 KiB pages, physical = A − 0xE0000000 + 0x1000.
- Each view has its own page table, so one physical page can have different protections per view. On 16 KB-page hosts (macOS arm64), the +0x1000 offset is applied in generated code (`REX_PHYS_HOST_OFFSET`, CMake `REX_PHYSICAL_OFFSET_IN_CODE`). [C] same page
- Write watches are kept per host page and per view:
  - `WatchPhysicalWrites` makes watched pages read-only.
  - A write faults, listeners run with `exact=false`, then the range is unwatched and the write resumes.
  - `CopyToPhysical` calls listeners with `exact=true`.
  - Writes through `GetWritablePhysicalSpan`, `StoreRelease32` or the `base+0x100000000` host alias call **no** listener, which is the deliberate bypass channel.
  - A watch fires once. [C] same page
- MMIO: the GPU register block at 0x7FC80000 and the XMA block at 0x7FEA0000. Codegen turns recognized loads and stores into recipient calls. An unrecognized access faults with an "MMIO miss". A write narrower than 32 bits is fatal. [C] same page
- The graphics driver runs PM4 from the guest ring buffer. `any` selects D3D12 on Windows and Vulkan elsewhere. [C] https://docs.rexglue.com/devices/graphics/. It is described as heavily rooted in Xenia. [C] https://raw.githubusercontent.com/rexglue/rexglue-sdk/main/README.md. Whether it reuses Xenia's SharedMemory is not stated [I: likely].
- **Lesson.** Static recompilation keeps Xenia's page-watch model for the GPU when the GPU is emulated at the PM4 level. Making the memory layout fixed at compile time lets codegen route MMIO statically.

---

### 3. Xemu (original Xbox)

**Guest.** 64 MB (128 MB dev) UMA shared by a Pentium III and the NV2A GPU. [I, well known]

**Mechanism (OpenGL backend source).**
- Guest RAM is a QEMU `MemoryRegion` (`d->vram`). [C] https://raw.githubusercontent.com/xemu-project/xemu/master/hw/xbox/nv2a/pgraph/gl/surface.c
- **Surfaces (render targets).** Without TCG (KVM/HAXM/WHPX), xemu uses QEMU's dirty-page bitmap:
  ```c
  bool mem_dirty = !tcg_enabled() && memory_region_test_and_clear_dirty(d->vram, entry.vram_addr, entry.size, DIRTY_MEMORY_NV2A);
  ```
  A dirty range sets `upload_pending`. Under TCG it installs per-range CPU access callbacks (`mem_access_callback_insert`). [C] surface.c
- A CPU **read** of a `draw_dirty` surface sets `download_pending`, kicks PFIFO, and **blocks the CPU thread until the GPU downloads the surface into guest RAM**. A write only marks it for re-upload. [C] surface.c
- Under non-TCG the CPU can't watch reads, so the comment says `/* FIXME: Cannot monitor for reads/writes; flush now */` and downloads eagerly. [C] surface.c
- `flush_surfaces` has the download commented out: *"FIXME: We should download all surfaces to ram, but need to investigate corruption issue"*. [C] surface.c
- After a download, the range is marked dirty for the VGA, NV2A_TEX and NV2A clients, so other consumers see the update. [C] surface.c
- **Textures** use two levels:
  1. A page-granular dirty bitmap: `memory_region_test_and_clear_dirty(..., DIRTY_MEMORY_NV2A_TEX)` sets `possibly_dirty` on overlapping cached textures.
  2. A whole-texture `fast_hash()` (plus the palette) confirms an actual change before re-upload. [C] https://raw.githubusercontent.com/xemu-project/xemu/master/hw/xbox/nv2a/pgraph/gl/texture.c
- **Known problem.** Xemu captures a SurfaceBinding and keeps using it after CPU mutations of VRAM, which gives wrong results for GPU draws interleaved with direct CPU writes (≤ v0.7.55). Related xemu issues: #652, #1165. [S/C] gist by abaire: https://gist.github.com/abaire/8345ff167c4d89d4ff4a3a78e87b9ae4

**Lesson.** A hypervisor- or QEMU-style dirty log gives cheap write detection without signal handlers. Read detection needs instrumentation (TCG callbacks) or eager downloads. Combining a page-dirty bit with a content hash avoids re-uploading pages that were touched but unchanged.

---

### 4. shadPS4 (PS4) plus fpPS4, Kyty, obliteration

**Guest.** 8 GB GDDR5 unified. PS4 apps map "direct memory" into a 40-bit-ish virtual address space, and the GPU (GCN) reads raw virtual addresses from shader descriptors (V#, T#) and can write anywhere. [I/C] `ADDRESS_SPACE_BITS = 40` in the buffer cache. [C] below

**Buffer cache (current main, late 2026).** [C] https://raw.githubusercontent.com/shadps4-emu/shadPS4/main/src/video_core/buffer_cache/buffer_cache.h and buffer_cache.cpp
- The cache is a **sparse arena** design. `ARENA_PAGE_BITS = 32` gives 4 GiB arena pages and `NUM_ARENA_PAGES = 256`, covering the 40-bit space.
- Each arena is a sparse Vulkan buffer. Device-local memory is bound on demand (`EnsureResident`, `vk::SparseMemoryBind`, `bindSparse` signaling a timeline semaphore). The block size is the driver sparse alignment, with a minimum of 16 KB.
- Arenas that a request spans get merged ("Migrating arena"). This mirrors Xenia's sparse 512 MB buffer, scaled to a 1 TB virtual space.
- A **BDA page table** buffer holds one device address per block. A `FaultManager`/`fault_buffer` exists for shaders that use raw pointers and touch non-resident blocks; `ProcessFaultBuffer` runs on `TickFrame`. [C] buffer_cache.cpp. In practice, issue #4316 measured zero `ProcessFaultBuffer` dispatches in Bloodborne and DriveClub. [C] https://github.com/shadps4-emu/shadPS4/issues/4316
- **CPU → GPU.** `MemoryTracker.ForEachUploadRange` copies dirty ranges through staging into the arena. Small read-only buffers go through a device-local stream buffer *"to reduce renderpass breaks."* [C] buffer_cache.cpp. An older developer post describes a bit-based tracker at 4 KB granularity, with one `WordManager` per 4 MB created lazily. [S] https://shadps4.net/?p=180 (search snippet; the page now serves an index)
- **GPU → CPU ("readbacks").** `gpu_modified_ranges` is a RangeSet.
  - `ReadMemory()` *"Flushes any GPU modified buffer in the logical page range back to CPU memory."* It widens the request to a 512 KB window because *"GPU-modified ranges come as many small scattered islands"*.
  - Sync mode uses `scheduler.Finish()`. Async mode uses `DeferOperation`. [C] buffer_cache.cpp/.h

**Page manager (fault-based tracking).** [C] https://raw.githubusercontent.com/shadps4-emu/shadPS4/main/src/video_core/page_manager.cpp
- On Linux it can use **userfaultfd** write-protect (`UFFDIO_WRITEPROTECT`, a dedicated "shadPS4:Uffd" thread). Otherwise, and on Windows and macOS, it uses signals/SEH via `mprotect`/`VirtualProtect`.
- Each page holds `u8 num_write_watchers`/`num_read_watchers`, a reference count of cached resources that care. Write permission is removed while the count is non-zero.
- Runs of adjacent pages with the same new protection are batched into one `ProtectMapped` call.
- A write fault calls `rasterizer->InvalidateMemory`. A read fault on a GPU-modified page calls `ReadMemory`, a lazy readback.
- **Earlier history.** The texture cache fault handler once conflicted with the buffer manager's handler. Tracking was unified at the 4 KB host page. [S] shadps4.net developing posts (search snippets). The posts also note that VK_EXT_map_memory_placed would "map GPU memory directly into their virtual address space, largely avoiding page dirty tracking". A noted drawback: *"the cache doesn't preserve GPU-modified regions when a CPU write hits an unrelated part of the same page."* [S] search snippet of shadps4.net post

**Readback cost data.** Issue #4316, April–Aug 2026, RTX 5090, 7950X3D, Linux. [C] https://github.com/shadps4-emu/shadPS4/issues/4316
- `readbacks_mode` (Disabled/Relaxed/Precise) is **off by default** because of performance and stability costs.
- Each `Scheduler::Finish` costs ~68 µs. Bloodborne gameplay in Precise mode: ~106 `ReadMemory` calls per frame, **7.23 ms/frame of CPU stall**, and 809 mprotect calls per frame (462 with readbacks disabled).
- DriveClub menu: ~15 Finishes per frame, ~2.7–2.8 ms.
- On an AMD RX 6750 XT, DriveClub's night-to-dawn race blacks out unless Precise is used, because auto-exposure reads a GPU histogram on the CPU. Precise drops 30 → 17–20 FPS. Forcing a high GPU power profile restores ~30 FPS, since the governor misreads bursty readback stalls as idle.
- Proposed "Batched" mode: coalesce ReadMemory calls into one Finish per PM4 sync packet.
- Readbacks were introduced in v0.10.0 (July 2025). They fixed disappearing models in Bloodborne and a climbing animation in The Last Guardian, and were experimental and off by default. [S] https://en.gamegpu.com/news/igry/emulyator-shadps4-obnovilsya-do-versii-0-10-0-uluchsheniya-grafiki-sovmestimosti-i-novoe-yadro-readbacks

**VK_EXT_map_memory_placed.** It lets `vkMapMemory2KHR` place a mapping at a chosen VA (`VK_MEMORY_MAP_PLACED_BIT_EXT`). The proposal's motivation is emulation and 32-bit-on-64-bit. The alternative (memfd + mmap + VK_EXT_external_memory_host import) *"requires every mappable Vulkan memory allocation to be a host pointer import"*, which restricts heaps and may have significant performance costs. [C] https://docs.vulkan.org/features/latest/features/proposals/VK_EXT_map_memory_placed.html. Wine adopted it for WoW64, replacing the external_memory_host approach as "both more correct and more performant". Turnip implemented it by Mark Collins (Mesa MR 28928). Released in Vulkan 1.3.278 (Feb 2024). [C/S] https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/28928, https://gitlab.winehq.org/wine/wine/-/merge_requests/1502. Whether current shadPS4 main uses placed mapping on any platform was **not confirmed**; the current buffer cache is the sparse-arena design above.

**Kyty (InoriRus; PS4/early PS5).** Coherency is **hash-based and opt-in**.
- `calc_hash` = XXH64 per object range. Up to 3 ranges per object, one whole-range hash each, checked only when a newer submit occurred or on `Flush`.
- The page-protection watcher is stubbed out: `mem_watch = false`, `GpuMemoryWatcherEnabled()` returns false.
- GPU → CPU uses `WriteBack` for objects with a `write_back_func`. [C] https://raw.githubusercontent.com/InoriRus/Kyty/master/source/emulator/src/Graphics/Objects/GpuMemory.cpp

**fpPS4 / obliteration.** No public design notes on GPU memory coherency were found. red-prig (fpPS4 author) commented on shadPS4 issue #4316. [C] issue #4316

---

### 5. PS5 emulation (2026)

- KytyPS5 / KytyPlus (Vulkan 1.3, Windows), SharpEmu (C#, open-sourced 2026-07-15; 12 of 55 tested games reach gameplay) and AnyPS5 (converts PS5 executables to native Windows/Linux binaries, a static-recomp-like approach) are active. [S] https://allthings.how/ps5-emulation-in-what-sharpemu-and-kytyps5-can-run-now/, https://www.notebookcheck.net/PS5-emulation-hits-new-milestone-SharpEmu-now-runs-six-games-at-60-FPS.1409228.0.html
- KytyPlus rendered Silent Hill 2 Remake on a Radeon 840 iGPU with 512 MB dedicated VRAM plus shared memory, at ~4 FPS. [S] https://www.digitalcitizen.life/kytyplus-ps5-emulator-renders-silent-hill-2-remake-on-radeon-840-integrated-graphics/
- **No public technical write-up on how any PS5 project handles 16 GB unified GDDR6 coherency was found.** Kyty-derived projects presumably inherit Kyty's hash model [I]. No "spine" or "shadPS5" project was found.

---

### 6. Switch: yuzu and its forks (suyu/Sudachi/Citron/Eden) and Ryujinx

**Guest.** 4 GB LPDDR4 unified. The GPU (Maxwell GM20B) has its own GPU virtual address space managed by NVMM (nvhost-as-gpu) that maps the same physical memory through the SMMU. Emulators therefore have two translations: guest CPU VA → memory, and GPU VA → CPU VA or device address. [I, well known]

#### yuzu (and forks)
- **Fastmem (June 2021).** It uses *"the host PC MMU to decode memory addresses"* and needs Windows 10 1803+ placeholder APIs (the `MEM_RESERVE_PLACEHOLDER` constant was mentioned in a MinGW fix). It falls back to the software MMU otherwise. [C] https://yuzu-mirror.github.io/entry/yuzu-progress-report-jun-2021
- Fastmem emulates a 39-bit, 512 GB address space. Super Smash Bros. Ultimate character select went from 10–20 to 60 FPS. Gains were 15–60% in demanding areas. [C] https://yuzu-mirror.github.io/entry/yuzu-fastmem
- **Fastmem and the GPU caches** (`core/memory.cpp`; mirror of yuzu source). [C] https://huggingface.co/GilbertClaus/Emulator/raw/main/Source%20Code/Yuzu/src/core/memory.cpp
  - `RasterizerMarkRegionCached` flips the software page-table entry to `RasterizerCachedMemory`, so the JIT slow path is taken, and protects the fastmem arena:
    ```cpp
    if (!Settings::values.use_reactive_flushing.GetValue() || !cached) perm |= Read;
    if (!cached) perm |= Write;
    buffer->Protect(vaddr, size, perm);
    ```
  - Cached pages lose Write, and lose Read too when **reactive flushing** is enabled (so CPU reads can trigger GPU→CPU flushes).
  - Writes go through `HandleRasterizerWrite` → `GPU::OnCPUWrite` → per-core `GPUDirtyMemoryManager::Collect(address, size)`. Writes from threads beyond the core count are routed to the last core under a lock.
  - Reads go through `HandleRasterizerDownload` → `GPU::OnCPURead`, cached per core in a `RasterizerDownloadArea` so repeat reads in the same area don't re-trigger.
- **Buffer Cache Rewrite (Jan 2021).** Buffers are *"forcibly aligned to 4K"*. Per-page bit arrays (1 = modified) are scanned with `countr_zero`/`countr_one`. A flat 32 MiB array maps CPU pages to buffers. Modifying one byte of a 524,288-byte buffer uploads only the 4 KB page. The Citra stream buffer was dropped on NVIDIA GL but kept for small uploads on other vendors. Gains up to +84% (RTX 3070 GL), +55% (RX 550 VK), +223% (Vega iGPU, Paper Mario). [C] https://yuzu-mirror.github.io/entry/yuzu-bcr
- **Project Y.F.C. (July 2022).** *"Full rework of GPU memory management,"* partly from Skyline. **"GPU fastmem"** (mapping guest memory directly for the GPU) was listed as future work, needing larger driver limits, ReBAR, and less PCIe traffic. [C] https://yuzu-mirror.github.io/entry/yuzu-progress-report-jul-2022
- **Y.F.C. 1.90 (April 2023).** *"a rewrite of the Buffer Cache Rewrite."* It added async downloads with fence verification on a separate thread, and the "pessimistic flushes" option was removed. Results: up to 87% faster, 50% on average. [C] https://yuzu-mirror.github.io/entry/yuzu-progress-report-apr-2023
- **DMA acceleration (Feb 2023).** It moves texture downloads to the GPU, *"avoiding having to transfer information back to system memory."* [C] https://yuzu-mirror.github.io/entry/yuzu-progress-report-feb-2023
- **GPU accuracy.** Normal gives the best performance at a small accuracy cost. High is better for particles and lighting, which in practice means more GPU→CPU flushes [I]. [S] yuzu progress reports, e.g. https://yuzu-mirror.github.io/entry/yuzu-progress-report-jul-2021
- **Forks.** Eden (yuzu fork, v0.0.4 Dec 2025) and Citron (claims a ground-up rewrite) are active. Sudachi stopped regular builds around Aug 2025. No technical memory write-ups were found. [S] https://www.androidauthority.com/eden-switch-emulator-v-0-0-4-3627246/

#### Ryujinx (archived October 2024; continued as Ryubing forks)
- **"POWER" update (May 24, 2021).** A *"major memory management overhaul,"* with performance +20–100% and faster boots. [S] https://wccftech.com/ryujinx-nintendo-switch-emulator-just-got-a-massive-performance-boost/amp/ (original https://blog.ryujinx.org/ryujinx-power/ was unreachable)
- **Memory manager modes:** Software page table, HostMapped, and HostMappedUnsafe (default "host unchecked"). [S] mirror docs. A known crash in Persona 5 Strikers under the HostUnchecked/HostMappedUnsafe modes was fixed by lowering the mode. [S] https://www.Github.com/Ryujinx/Ryujinx/issues/6744
- **HostMapped.** The address space is reserved twice, `_addressSpace` plus `_addressSpaceMirror`, mapping the same backing memory. Guest JIT code runs against the protected view. Managed (emulator) accesses go through the unprotected mirror after a software check. A 2-bit-per-page bitmap holds Unmapped/Mapped/WriteTracked/ReadWriteTracked, with 32 pages per `ulong`. Tracked accesses call `Tracking.VirtualMemoryEvent`. [C] https://git.dawidpotocki.com/mirror/ryujinx/plain/Ryujinx.Cpu/Jit/MemoryManagerHostMapped.cs?h=1.1.334
- **HostTracked** (newer). It maps guest memory onto a host region via `AddressSpacePartitioned`. When the host page size exceeds 4 KB (e.g. Apple silicon 16 KB), it uses "protection mirrors" and patches the fault address to *"emulate 4KB granularity protection"*. It throws if the native signal handler can't. [C] https://git.dawidpotocki.com/mirror/ryujinx/plain/src/Ryujinx.Cpu/Jit/MemoryManagerHostTracked.cs?h=1.1.1365
- **GPU buffers** (`Buffer.cs`). [C] https://git.dawidpotocki.com/mirror/ryujinx/plain/src/Ryujinx.Graphics.Gpu/Memory/Buffer.cs?h=1.1.1235
  - `GranularBufferThreshold = 4096`. Bigger buffers use a `MultiRegionHandle` with per-page tracking. Smaller ones use one `RegionHandle`.
  - `SynchronizeMemory` uploads CPU-dirty ranges, excluding GPU-modified ranges.
  - GPU writes go to a lazily created `BufferModifiedRangeList` and register a sync action. On a CPU access, `ExternalFlush` *"may block to wait for GPU sync"* and then flushes.
  - A precise CPU **write** over GPU-modified data skips the flush and *"punch[es] holes directly into the modified range list"*.
- **Texture flush rule** (PR #2971). Given a race, *"the GPU always wins."* Textures flushed from the GPU thread skip sync, but buffers must wait. [S] search snippet of https://github.com/Ryujinx/Ryujinx/pull/2971 (repo now 404)

**Lesson (Switch).**
- Host-mapped guest memory plus a protected/unprotected view pair is the standard fastmem pattern.
- GPU caches piggyback on page protection at 4 KB, with per-page bitmaps inside buffers.
- GPU-written data is tracked as ranges and flushed lazily on CPU access, with an optional "reactive" read trap.
- The biggest single wins came from rewriting the buffer cache (yuzu 2021: up to +223% on an iGPU; 2023: +50% average).

---

### 7. Cemu (Wii U)

- **Guest.** MEM1 (32 MB eDRAM-like fast memory) plus MEM2 (2 GB DDR3, 1 GB for games). The CPU and GPU (Latte) share MEM2. Games issue explicit `DCFlushRange`/`DCInvalidate` cache operations because the PowerPC caches are not coherent with the GPU. [I, well known]
- **Buffer cache: no page protection, pure hashing.** [C] https://raw.githubusercontent.com/cemu-project/Cemu/main/src/Cafe/HW/Latte/Core/LatteBufferCache.cpp
  - Each 1 KB page (`CACHE_PAGE_SIZE 0x400`) has a 64-bit hash. `checkAndSyncModifications()` re-hashes and uploads changed pages, merging consecutive ones.
  - Checks run lazily when a range is fetched, if the global "chronon" changed or the range has a pending invalidation.
  - The chronon increments on swap only if `FlushGPUCacheOnSwap` is enabled.
- **Uses guest cache-flush hints.** `LatteBufferCache_notifyDCFlush(address, size)` queues the pages a guest `DCFlushRange` touched into a sparse bitset. They are processed as invalidations. Global flushes (addr 0, size 0xFFFFFFFF) *"are ignored for now."* [C] same file
- **Stream-out (GPU writes)** is *not* copied back to guest RAM. Cemu writes a 16-byte **signature** pattern into guest RAM for the affected blocks and keeps the real data on the GPU. Pages with streamout skip uploading signature blocks. The hash is updated so *"signature writes [don't trigger] a data upload."* [C] same file
- Eviction ages scale with heap fill: 2 frames at ≥80% down to 500 frames at <50%. [C] same file
- "Accurate barriers (Vulkan)" is a debug toggle, and disabling it is recommended on macOS for performance. [S] https://wiki.cemu.info/wiki/Performance_Guide

**Lesson.** When the guest ABI already has explicit cache-maintenance calls, hooking them gives precise invalidation for free. Hashing 1 KB pages works for a 1–2 GB guest. GPU-only data can be represented in guest RAM by a sentinel.

---

### 8. RPCS3 (PS3)

- **Guest.** 256 MB XDR (Cell) plus 256 MB GDDR3 (RSX local, mapped at 0xC0000000 [I]). RSX can read and write main memory via IO mapping and pulls data from XDR as if it were local memory. [S] rpcs3.net blog snippet https://rpcs3.net/blog/?p=1650
- **Host mapping.** `vm::g_base_addr` plus `g_sudo_addr`. `get_super_ptr` is documented as *"Access memory bypassing memory protection"*. This is a second view of the same memory for RSX/SPU/emulator access, while the guest view carries protections. [C] https://raw.githubusercontent.com/RPCS3/rpcs3/master/rpcs3/Emu/Memory/vm.h
- **Texture and surface cache protection.** [C] https://raw.githubusercontent.com/RPCS3/rpcs3/master/rpcs3/Emu/RSX/Common/texture_cache_utils.h
  - Protection is per 4 KB page. Bookkeeping uses 1 MB blocks.
  - Two strategies per section: `section_protection_strategy::lock` (page protect) or `hash` (`mem_hash`).
  - A section is *"flushable to cpu"* when its protection is `no` (no-access), i.e. GPU-written data is guarded so that a CPU read faults and triggers a flush.
  - `memory_read_flags` is `flush_once` or `flush_always`. A **predictor** tracks which sections tend to be read back.
- **Re-sync behaviour.** The texture cache *"needs to re-synchronize the original (copy from host VRAM back to guest VRAM) before touching it, as memory protection will be triggered on access"*. Out-of-sync regions can stay No-Access locked while background re-sync continues. [S] RPCS3 progress report Sept 2018 (snippet), https://rpcs3.net/blog/?p=1495
- **User toggles.** [C] https://raw.githubusercontent.com/RPCS3/rpcs3/master/rpcs3/rpcqt/tooltips.h (path rpcs3/rpcs3qt/tooltips.h)
  - Write Color Buffers: *"Enable this option if you get missing graphics or broken lighting"*. This writes render targets back to guest memory.
  - Read Color/Depth Buffers: *"Initializes render target memory using vm memory."*
  - Write Depth Buffer.
  - Strict Rendering Mode.
  - Strict Texture Flushing.
  - Accurate RSX reservation access: *"Forces RSX pauses on SPU MFC_GETLLAR and MFC_PUTLLUC"*.
  - Handle RSX memory tiling.
  - Force CPU blit emulation.
  - GPU texture scaling.
- **Known problems.** WCB on vs off is game-dependent: it fixes missing lighting in some games and breaks or flickers others. [S] RPCS3 forums, e.g. https://forums.rpcs3.net/showthread.php?pid=279217

**Lesson.** Readback is the expensive, game-specific path. RPCS3 exposes it as user toggles plus a per-section predictor, and uses no-access protection on GPU-dirty sections so a CPU read triggers a lazy flush.

---

### 9. Dolphin (GameCube/Wii)

- **Guest.** 24 MB 1T-SRAM (plus 64 MB GDDR3 on Wii) shared by CPU and GPU. Flipper/Hollywood renders into embedded framebuffer (EFB) eDRAM and copies results into main RAM (EFB copies, XFB copies). [I, well known]
- **Store EFB Copies to Texture Only.** This keeps copies on the GPU only. It is the default and fastest. Games that read the copy with the CPU (e.g. Metroid Prime texture-override issues, missing lens flares and shadows) need texture+RAM, set through per-game INIs. [S] https://forums.dolphin-emu.org/Thread-what-is-the-difference-between-xfb-and-efb?pid=505591, https://bugs.dolphin-emu.org/issues/8299
- **Defer EFB Copies to RAM** (PR #7539, stenzek, merged 2018-11-07). [C] https://github.com/dolphin-emu/dolphin/pull/7539
  - The old path: encode → idle the GPU → copy to RAM, per copy. The new path queues copies and writes them to RAM in order at sync points (DrawDone, PE tokens, CP breakpoints).
  - Fully overwritten older copies are dropped on the CPU side.
  - Xenoblade sunset: 62 → 156 FPS (texture-only: 180). Wind Waker ocean: 105 → 130 (150). Silent Hill SM: 49 → 55 (63). Android Vulkan: 14.7 → 18.9.
- **Texture invalidation is hash-based, not protection-based.** Texture Cache Accuracy sets the number of samples hashed: safe = all data, medium = 512, fast = 128 samples of 64 bits. Fast is the default; Safe is forced per game. [S] https://bugs.dolphin-emu.org/issues/7750 and Hash.cpp https://sources.debian.org/src/dolphin-emu/5.0%2Bdfsg-1/Source/Core/Common/Hash.cpp
- Fastmem (host MMU mapping of guest RAM with fault fallback) is a long-standing Dolphin feature. [I]

**Lesson.** The biggest Dolphin wins came from (1) not doing readback at all by default, and (2) **batching** readbacks to sync points instead of stalling per copy (2.5x on Xenoblade).

---

### 10. PPSSPP (PSP) and Vita3K (PS Vita)

- **PPSSPP.**
  - "Rendering Mode" was replaced by a "Skip buffer effects" checkbox. "Simulate block transfer" was renamed "Skip GPU Readbacks" (1.16.x). [S] https://packagehub.suse.com/packages/ppsspp/1_16_6-bp156_2_8
  - Enabling framebuffer-to-memory readback costs speed across games but is needed by some. [S] https://forums.ppsspp.org/showthread.php?pid=37008
  - Per-game readback avoidance shows up in release notes, e.g. "Performance improvement in Tactics Ogre by avoiding a readback (#18599)". [S] https://www.softpedia.com/progChangelog/PPSSPP-Portable-Changelog-256385.html
- **Vita3K.** The Memory Mapping option offers OFF, Double Buffer, External Host, Page Table and Native Buffer. Higher methods improve performance but require GPU support. "External Host" corresponds to VK_EXT_external_memory_host import of guest memory [I from name]. [S] https://docs.libretro.com/library/vita3k/

---

### 11. Translation layers: vkd3d-proton and DXVK

#### vkd3d-proton (D3D12 → Vulkan)
- **ReBAR.** `no_upload_hvv`: *"Blocks any attempt to use host-visible VRAM (large/resizable BAR) for the UPLOAD heap. May free up vital VRAM ... at cost of lower GPU performance."* *"A fraction of VRAM is reserved for resizable BAR allocations either way."* `force_host_cached` exists for captures. VK_EXT_descriptor_buffer is *"highly recommended, but not mandatory."* [C] https://raw.githubusercontent.com/HansKristian-Work/vkd3d-proton/master/README.md
  - Logs show automatic choice, e.g. "Device heaps are split. Assuming small BAR situation. Using HOST_COHERENT only" vs "DEVICE_LOCAL | HOST_COHERENT for UPLOAD". [S] https://forums.developer.nvidia.com/t/performance-regression-with-steam-proton-on-nvidia-only/232018
  - **Note:** the option is `no_upload_hvv`. ReBAR use is the default when available; no `upload_hvv` key exists in the README.
- **GPU VA.** In upstream vkd3d (2019), each placed resource had its own VkBuffer and VA. A patch proposed one "omnipotent" VkBuffer per heap, with placed buffers addressed as offsets "so VA space stays sane". Reviewers worried about aliasing. A VA allocator dereferences GPU addresses to resources. [C] wine-devel threads https://list.winehq.org/archives/list/wine-devel@list.winehq.org/thread/SUIQJX3XXBY2GP6Q4JP52M2U2FFKX5GP. vkd3d-proton uses buffer device addresses extensively, e.g. root descriptors as BDA in push constants. [C] https://themaister.net/blog/2022/04/11/my-personal-hell-of-translating-dxil-to-spir-v-part-4/. It merged VK_EXT_descriptor_heap support in May 2026. [S] https://phoronix.com/news/vkd3d-proton-descriptor-heaps
- **D3D12 GPU upload heaps** (`D3D12_HEAP_TYPE_GPU_UPLOAD`). Introduced as a preview in Agility SDK 1.710.0 (2023-03-30) and retail in 1.613.0. Needs ReBAR on dGPUs. NVIDIA 531.41+ on Ampere+. [S/C] https://devblogs.microsoft.com/directx/preview-agility-sdk-1-710-0/. The AMD GPUOpen guidance:
  - The memory is *"uncached and write-combined from the CPU perspective"*.
  - *"It is very important to never read from it."*
  - Write sequentially or memcpy.
  - It counts against the VRAM budget.
  - Use ≥64 KB buffers and keep them persistently mapped. [C] https://gpuopen.com/learn/using-d3d12-heap-type-gpu-upload/

#### DXVK (D3D9/10/11 → Vulkan)
- Dynamic and mapped resources generally go in host-visible VRAM, *"especially on systems with Resizeable BAR enabled"*. The guidance is to map with MAP_WRITE_DISCARD only a few times per frame. [C] DXVK wiki developer guidelines https://github.com/doitsujin/dxvk/wiki/Developer-guidelines/0c939106d97474ca87e0a00303a115ab212b6d5c. DISCARD is implemented by renaming (a new buffer slice) when the GPU still uses the old one [I; matches D3D semantics per https://learn.microsoft.com/en-us/windows/win32/direct3d11/how-to--use-dynamic-resources].
- **2.4.1.** Chunk size became dynamic, and `dxvk.maxChunkSize` was **removed**. [S] https://www.linuxcompatible.org/story/dxvk-241-released
- **2.5 (11 Nov 2024).** *"Resource and memory management were completely rewritten."* Up to 1 GiB lower peak usage in God of War. Periodic, conservative defragmentation (disabled on ANV; `dxvk.enableMemoryDefrag`). Works best with VK_EXT_memory_budget + VK_KHR_maintenance5, and uses VK_EXT_pageable_device_local_memory. Creating, uploading and discarding resources is throttled when staging passes a threshold. Large DYNAMIC video textures no longer use staging. [C] https://github.com/doitsujin/dxvk/releases/tag/v2.5
- **2.7.** *"Enabling Resizeable BAR on supported systems is strongly recommended"* because descriptor buffers are now the default on newer AMD/NVIDIA. DXVK enforces the driver VRAM budget by evicting to system memory, which *"does not work as intended on AMD GPUs due to kernel driver issues."* [C] https://github.com/doitsujin/dxvk/releases/tag/v2.7

**Lesson.** On a ReBAR host, translation layers put CPU-written, GPU-read data directly in host-visible VRAM (write-combined, never read). This is the closest PC analogue to console UMA for the CPU→GPU direction. GPU→CPU still requires a copy into cached system memory.

---

### 12. Apple silicon / Game Porting Toolkit (true UMA host)

- Apple: *"Apple chips use a unified memory architecture, and the CPU, GPU, Neural, and Media engines can all reach the same system memory"*. The recommendation is to skip redundant blits when unified memory is detected. [C] WWDC21 https://developer.apple.com/videos/play/wwdc2021/10153?time=653
- Metal 4 still needs residency management despite one large unified space. [C/S] WWDC25 https://developer.apple.com/videos/play/wwdc2025/205
- Game Porting Toolkit (now GPTK 4) runs unmodified Windows executables for evaluation via D3DMetal. [C] https://developer.apple.com/games/game-porting-toolkit
- **No Apple or porting-studio statement was found** that console ports are easier on Mac *because* of UMA. Treat that as speculation.
- One relevant emulator detail: Apple silicon uses 16 KB pages. Ryujinx HostTracked emulates 4 KB protection with mirrors and fault-address patching. ReXGlue moves the 0xE0000000 +0x1000 offset into codegen on 16 KB hosts. [C] sections 2 and 6
- [I] 16 KB host pages make 4 KB guest write-tracking coarser or costlier on Mac. UMA removes the PCIe copy but not the need for dirty tracking when the guest GPU format and layout differ from the host's.

---

### 13. Commercial ports: public statements

- **Mark Cerny (PS4, 2013).** Unified memory was the most requested feature. Without it, *"you end up having to do a lot of shuffling between the pools to make your game work."* [S] https://gamedeveloper.com/business/inside-the-playstation-4-with-mark-cerny and secondary coverage
- **Nixxes, Marvel's Spider-Man Remastered** (Digital Foundry interview, 2022, via forum repost). The game *"actually use[s] some read-back information, which we definitely need to copy stuff around [from system memory to video memory] which they can just read [from unified memory on PlayStation],"* described as fairly minor changes. [S] https://www2.neogaf.com/threads/df-nixxes-tech-interview-on-spiderman-remastered-pc-port.1640731/ (the original DF article could not be fetched)
- **Nixxes GDC 2023** (Rebecca Fernandez O'Shea, Michiel Roza). [S] https://www.gamedeveloper.com/marketing/gdc-how-marvel-s-spider-man-weaved-an-optimized-web-for-pc-gamers ; vault https://gdcvault.com/play/1028914/Advanced-Graphics-Summit-Marvel-s
  - They built a *"non-unified memory management system"* for settings that exceed VRAM. It ranks allocations by importance and by *"distance to 512 MB"* to decide which large chunks to move from VRAM to system RAM, because Windows' own demotion is *"unoptimized by default."*
  - They fixed *"a bottleneck in how the PS5 version read from 'UPLOAD' memory"* for ray tracing. The CPU was reading write-combined memory, the same pitfall GPUOpen warns about.
- **The Last of Us Part I PC (2023).** Patches reduced PSO cache size to cut OOM crashes, fixed the VRAM usage display (actual use unchanged), and added a Texture Streaming Rate option. They improved Low/Medium textures for 8 GB GPUs. CPU and memory demands remained high. [S] https://www.pcgamer.com/the-last-of-us-gets-another-whopping-patch-as-naughty-dog-admits-theres-more-to-be-done , https://feedback.naughtydog.com/hc/en-us/articles/14993933992084-The-Last-of-Us-Part-I-v1-0-4-0-Patch-Notes-for-PC
- **Spider-Man 2 PC.** GPU-decompression DirectStorage was reported as hurting performance. [S] https://pcgamer.com/hardware/graphics-cards/spider-man-2s-pc-launch-woes-are-woe-ier-than-you-think-as-it-looks-like-gpu-powered-directstorage-is-hobbling-performance
- **Hogwarts Legacy, Horizon Zero Dawn, Forza Horizon, Starfield.** No primary technical source on unified-memory porting issues was found in this pass. Not covered further, to avoid speculation.

---

### 14. Cross-cutting findings

1. **Mirror the whole guest RAM as one GPU buffer, sparsely backed.** Xenia (512 MB reserved D3D12 resource, 4 MB tile heaps) and shadPS4 (4 GiB sparse arenas over a 40-bit space) converged on this. Raw guest addresses become buffer offsets or BDAs in translated shaders, with no per-resource buffer objects. [C]
2. **CPU→GPU coherency is almost always page-protection based at a 4 KB tracking unit.** The exceptions are hashing (Dolphin, Cemu at 1 KB, Kyty, xemu's confirm-step) and API hooks (UnleashedRecomp lock/unlock, Cemu DCFlush).
3. **Fault cost dominates at fine granularity.** Xenia's measurement: 4 KB faults gave 4 FPS in one title. 256 KB invalidation windows cost 0.7 ms vs 3 ms at 64 KB. shadPS4 Bloodborne sees ~460–810 mprotect calls per frame. Batch protection changes (shadPS4) and widen invalidations (Xenia), but stop at GPU-owned pages. [C]
4. **GPU→CPU is the hard direction.**
   - Xenia (by default; optional readback cvars exist) and Cemu do not read back.
   - Dolphin defaults to texture-only and batches RAM copies (2.5x speedup).
   - shadPS4 readbacks are off by default and cost ~7 ms/frame in Bloodborne at ~68 µs per GPU wait. Yet they are required for correctness (DriveClub auto-exposure histogram).
   - RPCS3 and yuzu expose it as accuracy toggles. Ryujinx and yuzu flush lazily on a CPU access fault ("reactive flushing").
5. **Two views of the same memory (protected guest view plus unprotected emulator view)** is universal: Xenia physical membase, ReXGlue `base+0x100000000`, RPCS3 `g_sudo_addr`, Ryujinx `_addressSpaceMirror`. It lets the emulator, GPU thread and DMA write without tripping its own watches. [C]
6. **"GPU writes win" races.** Ryujinx textures and Xenia's GPU-written bits both resolve CPU/GPU races in favour of GPU data. Ryujinx precise CPU writes punch holes in the GPU-modified range list instead of flushing first. [C]
7. **Host features that help:**
   - ReBAR / D3D12 GPU upload heaps / host-visible VRAM, for direct CPU writes. Never read them; they are write-combined.
   - Sparse/tiled resources.
   - VK_EXT_map_memory_placed or external_memory_host, to put guest memory and GPU mappings at the same VA. Pitfalls: restricted heaps and performance when importing.
   - userfaultfd write-protect on Linux.
   - Windows 10 1803+ placeholder APIs.
   - 16 KB host pages complicate 4 KB tracking.
8. **Static recompilers that hook the graphics API** (UnleashedRecomp) avoid the whole problem. Coherency points are the lock/unlock calls, with endian swap at unlock. Ones that emulate the GPU at PM4 level (ReXGlue) inherit Xenia's page-watch machinery. [C]

---

### 15. Comparison table

| Project | Guest memory | Host mapping of guest RAM | CPU→GPU coherency | GPU→CPU coherency | Granularity | Notable lesson |
|---|---|---|---|---|---|---|
| Xenia / Canary | 512 MB GDDR3 UMA + 10 MB eDRAM | Memory-mapped file at fixed base; physical RAM aliased into 0xA0/0xC0/0xE0 views | One-shot write-protect watches → invalidate `valid` bits + fire range watches; upload via pool + CopyBufferRegion into 512 MB (tiled) buffer | Default none: GPU-written data stays in GPU shadow; optional `d3d12_readback_resolve`/`_memexport` (off; ~2x FPS cost reported) | 4 KB pages, invalidation widened to 256 KB; sparse tiles 64 KB, 4 MB allocs | Fault cost dominates; widen invalidation; GPU-written pages are authoritative |
| UnleashedRecomp | Xbox 360 4 GB VA | `VirtualAlloc` at 0x100000000, base+addr | API hooks: Lock/Unlock → memcpy / byte-swap into upload ring or GPU upload heap | n/a (no readback) | Per resource | Hooking the D3D API removes dirty tracking entirely |
| ReXGlue | Same | Single base; physical at base+0x100000000; per-view page tables; 16 KB host offset in codegen | Xenia-style per-page per-view write watches (one-shot); static MMIO routing | Not documented | Host page per view | Static layout enables compile-time MMIO; keep a no-watch alias |
| Xemu | 64 MB UMA | QEMU MemoryRegion | QEMU dirty bitmap (non-TCG) or TCG access callbacks; texture hash confirms change | CPU read of draw-dirty surface blocks until download; eager download under KVM/WHPX | Target page + whole-texture hash | Dirty log is cheap for writes; reads need instrumentation or eager flush |
| shadPS4 | 8 GB GDDR5 UMA, 40-bit VA | Host VA reservation; sparse Vulkan arenas (4 GiB pages) for GPU; BDA page table | Page manager: refcounted per-page write watchers, mprotect/SEH or userfaultfd, batched; MemoryTracker bitmaps | Optional readbacks (Disabled/Relaxed/Precise): fault on read → Finish → download (512 KB window) | 4 KB track; sparse block ≥16 KB | Readback ~7 ms/frame but needed for correctness; batching proposed |
| Kyty / KytyPS5 | PS4/PS5 UMA | Host VA | XXH64 hash per object range on new submit/Flush; watcher stubbed | WriteBack for flagged objects | Per object (≤3 ranges) | Simple, but cost scales with bound data |
| yuzu (+forks) | 4 GB LPDDR4 + NVMM GPU VA | Fastmem: 39-bit arena via Win 1803 placeholders / mmap | Cached pages lose Write in fastmem arena → slow path → per-core GPUDirtyMemoryManager; buffer cache per-page bitmaps | Async downloads w/ fences; "reactive flushing" also drops Read; GPU accuracy levels | 4 KB | Buffer cache rewrites: +50% avg (2023), up to +223% (2021); "GPU fastmem" wished for |
| Ryujinx | Same | HostMapped (protected + mirror view), HostTracked (4 KB emulated on 16 KB hosts), software PT | Region/MultiRegionHandle tracking via host exceptions; granular >4 KB | BufferModifiedRangeList; flush on CPU access after sync; precise writes punch holes; "GPU wins" | 4 KB | Mirror view for emulator access; lazy fault-driven flush |
| Cemu | MEM1 32 MB + MEM2 2 GB | Host VA | 64-bit hash per 1 KB page, lazy on use + guest DCFlushRange notifications | Stream-out kept on GPU; signature placeholders in RAM | 1 KB | Hook guest cache-maintenance calls; sentinel for GPU-only data |
| RPCS3 | 256 MB XDR + 256 MB GDDR3, RSX reads XDR | `g_base_addr` + `g_sudo_addr` (protection bypass) | Sections protected (lock) or hashed | No-access on GPU-dirty sections → flush on CPU touch; WCB/strict toggles; predictor | 4 KB pages, 1 MB blocks | Readback is per-game; expose toggles plus predictor |
| Dolphin | 24 MB (+64 MB Wii) | Fastmem [I] | Texture hashing (sampled: 128/512/all) | EFB copies texture-only by default; deferred batched RAM copies | Sampled per texture | Avoid readback; batch to sync points (2.5x) |
| PPSSPP / Vita3K | PSP 32 MB / Vita UMA | Host VA; Vita3K host-import modes | Hash/texture cache [I] | "Skip GPU readbacks" option; per-game avoidance | n/a | Readback is the user-visible speed knob |
| vkd3d-proton | D3D12 heaps + GPU VA | VkBuffer per heap + BDA; VA allocator | UPLOAD heap in ReBAR host-visible VRAM by default (`no_upload_hvv` to disable) | READBACK heap = cached sysmem copy | Heap/resource | ReBAR ≈ UMA for CPU writes; reserve VRAM for it |
| DXVK | D3D9–11 dynamic resources | Host-visible VRAM (ReBAR) | DISCARD renaming; throttled staging | Staging readback | Slice / chunk (dynamic) | 2.5 allocator rewrite −1 GiB peak; ReBAR "strongly recommended" (2.7) |
| Nixxes ports | PS4/PS5 UMA | Native PC D3D12 | Engine-level budgets, ranked VRAM→sysmem demotion | Explicit readback copies | Allocation | Fix CPU reads of WC "UPLOAD" memory; budget-aware demotion |

---

### 16. Gaps and items not confirmed

- The Ryujinx POWER blog text (blog unreachable) and the PR #2971 body (repo deleted). Only a snippet and code mirrors were available.
- Dolphin blog posts (403). Dolphin's fastmem details were not re-verified.
- Whether shadPS4 currently uses VK_EXT_map_memory_placed anywhere. The current main shows the sparse-arena design instead.
- Whether ReXGlue reuses Xenia's SharedMemory and texture cache verbatim.
- Internals of Kyty, fpPS4, obliteration, SharpEmu and AnyPS5 memory handling.
- Primary sources for Horizon Zero Dawn, Forza Horizon, Hogwarts Legacy and Starfield memory porting issues.
- Apple or porting-studio statements that UMA makes Mac console ports easier.

---

### Addendum (scope change): concrete coherency techniques, deeper source reading

This addendum covers the coordinator's priority list: shadPS4, Xenia shared memory, yuzu and Ryujinx buffer and texture caches, vkd3d-proton, and Xbox One/Series and PS5 work. Everything here comes from the source files linked, read on 2026-12-02 from main branches or mirrors.

### A1. shadPS4: full data-structure walk

Files are under `src/video_core/` at https://github.com/shadps4-emu/shadPS4 (main).

**1. `buffer_cache/region_definitions.h`** [C] https://raw.githubusercontent.com/shadps4-emu/shadPS4/main/src/video_core/buffer_cache/region_definitions.h
- `BYTES_PER_PAGE = 4_KB` and `PAGES_PER_WORD = 64`, so one u64 word covers 256 KB.
- `HIGHER_PAGE_BITS = 24`, so each `RegionManager` covers **16 MiB**. That is 4096 pages, or 64 words per bitset.

**2. `buffer_cache/region_manager.h`** [C] https://raw.githubusercontent.com/shadps4-emu/shadPS4/main/src/video_core/buffer_cache/region_manager.h
- Two bitsets per region: `cpu` (initialised **all true**, so everything starts CPU-dirty and needs upload) and `gpu` (all false).
- Each bitset keeps `set_summary`/`clear_summary` masks so `HasEffect` can skip no-op calls without scanning.
- `ChangeRegionState` runs in two passes:
  1. Diff each word into local `write_prot`/`read_prot` masks.
  2. Make **one** `tracker->UpdatePageWatchersForRegion` call, then apply the state.
- State → page op mapping:
  - CPU-dirty Set → Untrack: the page is already dirty, so stop faulting.
  - CPU Clear → Track: the page is uploaded, so watch for writes.
  - GPU Set → Track, only in **Precise** readback mode, so a CPU read faults and triggers a download.
- Lock: `AdaptiveMutex` per region.
- The class comment says state is *"stored in bitsets for spacial locality and fast update of single pages."*

**3. `buffer_cache/memory_tracker.h`** [C] https://raw.githubusercontent.com/shadps4-emu/shadPS4/main/src/video_core/buffer_cache/memory_tracker.h
- `MAX_CPU_PAGE_BITS = 40`. `top_tier[]` holds `RegionManager*` indexed by 16 MiB page and is created lazily from a pool (`MANAGER_POOL_SIZE = 32`).
- `ForEachUploadRange` walks CPU-dirty runs, calls the upload, and clears CPU-dirty. If the buffer is GPU-written, it also sets GPU-dirty.
- `InvalidateRegion` is the page-fault entry point:
  - With readbacks Disabled, it just marks CPU-modified.
  - Otherwise it locks the region bounds. If there is no GPU-modified data, it marks CPU-dirty and untracks. If any GPU-modified data is present, it calls `on_flush` first, which downloads before the CPU write proceeds.

**4. `page_manager.cpp`** (see section 4): per-4 KB-page `u8` watcher refcounts, batched `ProtectMapped`, and userfaultfd or signal backends.

**5. `buffer_cache/buffer_cache.cpp`** (see section 4):
- Sparse 4 GiB arenas, device-local, with ≥16 KB blocks bound on demand. The BDA page table has one device address per block, plus a FaultManager.
- `ReadMemory` widens to a 512 KB window, pads downloads to 64 B, and uses a HostCached staging region. It either waits with `Finish()` or defers.

**6. `texture_cache/texture_cache.h`** [C] https://raw.githubusercontent.com/shadps4-emu/shadPS4/main/src/video_core/texture_cache/texture_cache.h
- Image lookup is a `MultiLevelPageTable` with `PAGE_BITS = 18` (**256 KiB lookup pages**) and 256-byte bucket keys.
- `TrackImage`/`UntrackImage` register an image's pages with the page manager. `UntrackImageHead`/`UntrackImageTail` exist because an image's partial head and tail pages are shared with other data. `MarkDirtyIfEdgesModified` checks those *"untracked head or tail page"* separately.
- `InvalidateMemoryFromGPU` marks images dirty when GPU buffer writes alias them.
- `DownloadImageMemory(flags: Sync | Priority | DiscardBufferCache)` and `ProcessDownloadImages` handle the readback of render targets the CPU needs.
- GC thresholds: pressure at 1.5 GB, critical at 3 GB, target 8 GB.

**7. Measured costs** (issue #4316, RTX 5090): ~68 µs per GPU wait. Bloodborne gameplay in Precise mode: 106 waits and 7.23 ms per frame, with 809 vs 462 mprotect per frame. The FaultManager's fault-buffer pass was never dispatched in the games measured. [C] https://github.com/shadps4-emu/shadPS4/issues/4316

**How shadPS4 decides what to read back:**
- Only pages whose GPU bit is set get read back.
- Only in Relaxed or Precise mode.
- Precise additionally re-protects GPU-dirty pages for *reads*, so any CPU read of GPU output faults and downloads.
- Relaxed downloads at sync points or on writes. [I from GetPageOp mapping]

### A2. Xenia: Vulkan shared memory (complements the D3D12 notes)
[C] https://raw.githubusercontent.com/xenia-canary/xenia-canary/canary_experimental/src/xenia/gpu/vulkan/vulkan_shared_memory.cc
- The sparse path requires `sparseResidencyBuffer` (cvar `vulkan_sparse_shared_memory`, default true). The buffer uses `SPARSE_BINDING|SPARSE_RESIDENCY` with a device-local type.
- Allocation granularity is ≥ max(4 MB, 512 MB/1024). The comment says *"Maximum of 1024 allocations in the worst case for all of the buffer"*, to stay under Windows' 4096-allocation driver limit.
- Fallback is a dedicated 512 MB device-local allocation.
- Uploads: staging pool → `vkCmdCopyBuffer`. Chunks of 8 KB or more use `vastcpy` plus a write fence.
- Barriers: one whole-buffer barrier on usage change, otherwise only the last written range.

### A3. yuzu (and Eden/Citron, which inherit it): buffer and texture cache internals

**WordManager** (`video_core/buffer_cache/word_manager.h`). [C] https://huggingface.co/GilbertClaus/Emulator/raw/main/Source%20Code/Yuzu/src/video_core/buffer_cache/word_manager.h
- Per buffer there are five parallel bitmaps: `CPU`, `GPU`, `CachedCPU`, `Untracked` and `Preflushable`. Each word covers 64 pages of `DEVICE_PAGESIZE`.
- Small-vector optimisation: short buffers keep their words inline. Large ones share one heap block for all five maps.
- `CachedCPU` implements **deferred CPU-write invalidation**. A write fault records the page as cached-CPU; `FlushCachedWrites()` later merges those bits into `cpu` and `untracked` and notifies the rasterizer. This batches many small CPU writes per frame. [I on purpose; mechanism is C]
- Changes to CPU/CachedCPU bits call `NotifyRasterizer`, which calls `UpdatePagesCachedCount(±1)`.

**DeviceMemoryManager::UpdatePagesCachedCount** (`core/device_memory_manager.inc`). [C] https://huggingface.co/GilbertClaus/Emulator/raw/main/Source%20Code/Yuzu/src/core/device_memory_manager.inc
- Each page has an **8-bit atomic** refcount (comment: *"count is a unsigned 8-bit value"*).
- A 0→1 transition marks the page cached. A 1→0 transition unmarks it. This calls `MarkRegionCaching` on the owning CPU process, which changes the page type and protects the fastmem arena.
- Contiguous runs are batched, and flushed when the ASID changes, the vpage is discontiguous, or the page is unmapped.
- A `ScopedRangeLock` guards the counters.
- [I] An 8-bit counter can wrap if more than 255 overlapping cached objects exist; no check is present.

**Texture cache** (`video_core/texture_cache/texture_cache.h`). [C] https://huggingface.co/GilbertClaus/Emulator/raw/main/Source%20Code/Yuzu/src/video_core/texture_cache/texture_cache.h
- CPU write: `WriteMemory` sets `ImageFlagBits::CpuModified` and **untracks** the image, so further writes are free. On the next use, `RefreshContents` re-uploads and re-tracks.
- GPU write: `MarkModification` sets `GpuModified` plus a `modification_tick`. `DownloadMemory` sorts candidate images by tick, so older writes land first and newer ones overwrite, then swizzles each image into guest memory.
- Async downloads go through three stages: `uncommitted_downloads` → `CommitAsyncFlushes` (staging buffers allocated) → `PopAsyncFlushes` (written to guest memory after the fence). `ShouldWaitAsyncFlushes` gates this.
- Sparse images get one map view per GPU-VA segment (`sparse_page_table`).

**Measured.**
- BCR 2021: up to +84%, +55% and +223%.
- Y.F.C. 1.90 (2023): average +50%, up to +87%. Async downloads moved to a separate thread with fence verification. The "pessimistic flushes" option was removed. [C] yuzu reports cited in section 6.

### A4. Ryujinx: texture flush policy (TextureGroup.cs)
[C] https://git.dawidpotocki.com/mirror/ryujinx/plain/src/Ryujinx.Graphics.Gpu/Image/TextureGroup.cs?h=1.1.1235
- **Handle granularity.** One `TextureGroupHandle` covers the whole texture until views force subdivision per layer or mip. Arrays/3D with ≥8 layers (`GranularLayerThreshold = 8`) or partially mapped storage are fully subdivided.
- **CPU write vs GPU data.** In `SynchronizeMemory`, *"If the modified flag is still present, prefer the data written from gpu"*. A dirty handle is ignored while it is GPU-modified, because *"A write from CPU will do a flush before writing its data."*
- **Flush on CPU access.** A per-handle `FlushAction` is registered on the tracking region.
  - On a non-4 KB-page host (Apple silicon), non-linear textures skip flushing off the GPU thread: *"If the page size is larger than 4KB, we will have a lot of false positives for flushing."*
  - Off the GPU thread, the flush runs via `BackgroundContextAction` and `handle.Sync`.
- **Flush-to-buffer.** `FlushIntoBuffer` copies texture data into a **persistently mapped buffer**, importing host memory directly when the texture is linear and stride-compatible. The flush is then a memcpy from mapped memory with no GPU wait at fault time. Using it blacklists resolution scaling.
- **Incompatible overlaps.** Views with a host-incompatible format must flush before overlap consumers read.

### A5. vkd3d-proton: how D3D12 "pointer-addressed" memory maps to Vulkan

**`libs/vkd3d/memory.c`** [C] https://raw.githubusercontent.com/HansKristian-Work/vkd3d-proton/master/libs/vkd3d/memory.c
- Each heap or allocation gets **one global VkBuffer bound at offset 0**, created with `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`. Placed buffers are offsets into it, so a D3D12 GPU VA *is* a Vulkan BDA + offset.
- The alignment is forced to 64 KiB via a VALVE alignment extension. Without it, sizes are padded. The comment says *"D3D12 does not guarantee BDA alignment beyond 64k."*
- Heap type → memory flags:
  - DEFAULT → DEVICE_LOCAL.
  - UPLOAD → `upload_heap_memory_properties` (ReBAR if allowed). Once the app uses GPU_UPLOAD, DEVICE_LOCAL is removed from UPLOAD so UPLOAD stays out of ReBAR.
  - **GPU_UPLOAD → DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT.** vkd3d-proton implements D3D12 GPU upload heaps.
  - READBACK → HOST_VISIBLE|HOST_CACHED|HOST_COHERENT.
  - CUSTOM write-back → READBACK. CUSTOM write-combine → GPU_UPLOAD (L1) or UPLOAD.
- A **ReBAR budget** is tracked separately (`rebar_budget`; *"Budgets only apply to PCI-e BAR"*). Device-local allocations keep one eighth of the heap as headroom and fall back to system memory.
- Suballocation uses chunks with sorted free lists and best/exact fit. Suballocations are zeroed manually with FillBuffer.
- Host-visible memory is persistently mapped as a whole allocation.
- Host-pointer heaps import with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT`.
- **`ALLOW_WRITE_WATCH` heaps use `VirtualAlloc(MEM_WRITE_WATCH)`** on Windows, the D3D12 write-watch feature. Note for emulator design [I]: Windows `GetWriteWatch`/`ResetWriteWatch` give OS-level dirty-page bitmaps **without** taking a fault per page. That is a cheaper alternative to protection faults for CPU→GPU dirty detection, where usable.

**`libs/vkd3d/va_map.c`** [C] https://raw.githubusercontent.com/HansKristian-Work/vkd3d-proton/master/libs/vkd3d/va_map.c
- A VA → resource lookup, used for root descriptors, RTAS placement and descriptor creation from raw VAs.
- Structure: a multi-level lock-free tree (nodes published by CAS) whose leaf blocks hold left/right entries, plus a mutex-guarded sorted array for resources smaller than `VKD3D_VA_BLOCK_SIZE`.
- Acceleration structures placed at arbitrary VAs get lazily created views.
- **Lesson** [I]: a console's raw GPU pointers can be served the same way. Mirror guest RAM in one BDA-addressable buffer, so pointer arithmetic in translated shaders just works. Keep a VA→object map only for objects that need typed views (images, RTAS).

**Related host numbers (NVIDIA).** On a prerelease Watch Dogs: Legion frame (RTX 3080), moving one vertex-buffer upload to CPU-visible VRAM cut that workload from **0.2 ms to <0.01 ms**, which was 0.9% of the frame. A stray CPU read of BAR memory (`ReadFromSubresource`) cost **2.6 ms**. GPU upload heaps need full ReBAR. [C] https://developer.nvidia.com/blog/optimizing-dx12-resource-uploads-to-the-gpu-using-cpu-visible-vram

### A6. Xbox One / Series and PS5: what exists publicly
- **Microsoft's own PC backward compatibility (July–Aug 2026).** Original-Xbox games on PC run in XeFu (the OG Xbox emulator) *inside* an Xbox 360 emulator, named "Xe03/XeO3" ("Fission") in press. Modders ran some 360 titles by bolting it onto XWine1. Microsoft has not officially announced 360-on-PC. A leaked doc mentions an October 2026 PC launch; another report says 2027. **No technical details on its memory or GPU handling are public.** [S] https://www.tomshardware.com/video-games/xbox/microsoft-shipped-a-native-xbox-360-emulator-with-its-new-backwards-compatible-releases-on-pc-modders-quickly-got-360-games-running-with-minor-tweaks , https://wccftech.com/microsofts-pc-xbox-backward-compatibility-hides-360-emulator/amp/ , https://www.thurrott.com/games/340007/microsofts-xbox-emulator-on-windows-will-soon-support-xbox-360-games
- **XWine1.** A private Xbox One → Windows translation layer (Wine-like, not CPU emulation, since both are x86-64), announced in Sept 2024. Six titles were reported playable. It absorbed the earlier Spasaha layer. Per an unofficial Reddit comment, ESRAM is not handled yet, and the plan is *"essentially just using GDDR instead of esram"*. [S] https://www.gamesradar.com/platforms/xbox-one/after-11-years-xbox-one-emulators-are-finally-coming-to-pc-but-theyre-not-actually-using-emulation-at-all , https://cal1.lr.ggtyler.dev/r/Games/comments/1fc0ao1/introducing_xwine1_an_xbox_one_translation_layer/lm6n42q/?context=3
- **Utsuro.** Open source, runs Xbox One software on macOS/iOS "without emulation"; an early title booted. [S] https://hothardware.com/news/xbox-one-games-on-iphone-near-reality-utsuro
- **Xbox One/Series D3D12.X.** Microsoft describes it as the Game OS variant of D3D12, differing from PC D3D12. [S] https://devdocs.xbox.com/ko/build/core-features/graphics/d3d12x/atoc-d3d12x. [I] A translation layer for it faces the same UMA issue as ports: placed resources in CPU-visible "unified" heaps that the title reads and writes freely. vkd3d-proton's model (heap = BDA buffer, GPU_UPLOAD = ReBAR, READBACK = cached sysmem) is the natural target, plus write-watch or fault tracking for heaps the title treats as both CPU-cached and GPU-local.
- **PS5.** KytyPS5/KytyPlus, SharpEmu and AnyPS5 (static conversion) exist (see section 5). **No public design notes on 16 GB unified-memory coherency.** Kyty's base design is XXH64 hashing per object with the page watcher disabled (section 4).

### A7. Technique catalogue

| Technique | Who uses it | Unit | Cost evidence | Notes |
|---|---|---|---|---|
| One-shot write-protect watches + valid bits | Xenia, ReXGlue | 4 KB protect, invalidate widened to 256 KB | 4 KB: 4 FPS case; 64 KB: 3 ms/frame; 256 KB: 0.7 ms/frame (Xenia) | Stop widening at GPU-written pages |
| Refcounted per-page watchers + 2-bit CPU/GPU bitsets, batched protect | shadPS4 | 4 KB pages, 256 KB words, 16 MB regions | 460–810 mprotect/frame (Bloodborne) | userfaultfd WP on Linux avoids signals |
| Page-type flip + fastmem arena protect + 8-bit page refcounts | yuzu / Eden / Citron | 4 KB (device page) | n/a | Per-core dirty collectors; CachedCPU defers invalidation |
| Protected view + unprotected mirror | Xenia, ReXGlue, RPCS3, Ryujinx | Page | n/a | Emulator and GPU writes must not trip watches |
| Content hashing | Cemu (1 KB XXH-like), Dolphin (sampled), Kyty (XXH64/object), xemu (confirm step) | 1 KB to whole object | Dolphin Safe vs Fast trade-off | No faults; cost scales with bound bytes |
| OS dirty log | xemu (QEMU/KVM dirty bitmap); available on Windows via MEM_WRITE_WATCH (used by vkd3d-proton for D3D12 write-watch heaps) | Page | n/a | No per-write fault; needs polling at sync points |
| Guest cache-maintenance hooks | Cemu (DCFlushRange) | 1 KB | n/a | Precise if titles are well-behaved |
| API lock/unlock hooks | UnleashedRecomp | Resource | n/a | Only if the title uses an API, not raw GPU memory |
| Lazy readback on CPU fault | shadPS4 Precise, Ryujinx, yuzu reactive flushing, RPCS3 no-access sections, xemu TCG | Page / handle | ~68 µs per GPU wait (shadPS4) | Widen window (512 KB); batch per sync packet |
| Batched readback at sync points | Dolphin deferred EFB copies; proposed shadPS4 Batched | Copy | Xenoblade 62 → 156 FPS | Drop fully overwritten copies |
| Flush into persistently mapped buffer | Ryujinx FlushIntoBuffer | Texture | n/a | Turns fault-time GPU wait into memcpy |
| Sparse GPU mirror of guest RAM | Xenia (512 MB D3D12 tiled / VK sparse), shadPS4 (4 GiB arenas), Xenia scaled 2 GB | 64 KB to 4 MB tiles, ≥16 KB blocks | ≤1024 allocations (driver limit 4096) | Pointer-addressable from shaders (raw views / BDA) |
| ReBAR / GPU upload heap for CPU→GPU | DXVK, vkd3d-proton, UnleashedRecomp | Allocation | 0.2 → <0.01 ms (NVIDIA); stray read 2.6 ms | Never read; budget separately |

---

## Appendix E. Faster dirty-page tracking (research pass 5)

*Original title: R5 - Faster dirty-page tracking for a native-loaded Xbox Series title on a discrete-GPU PC*

Research date: 2026-12-02. Scope: Windows (primary host) and Linux/Wine (secondary host).

**Labels used throughout**
- **[CONFIRMED]**: stated in primary documentation, source code, or the author's own benchmark, and read directly for this report.
- **[REPORTED]**: stated by a secondary source (a news article, forum, third-party write-up, or search-result summary) and not checked against a primary source.
- **[SPECULATIVE]**: my inference or estimate, or background knowledge I could not re-verify in this session. Treat it as a hypothesis to measure.

**Method note.** This session's web-search budget (a shared 200-call limit) ran out partway through, after about 30 searches and about 30 page fetches. Some threads were therefore not followed as far as planned:
- Hyperlight per-call latency.
- Hyper-V's internal implementation of WHP dirty tracking.
- The KVM dirty-ring documentation text.
- DiDi/Amit TLB-shootdown cycle counts. The PDF could not be read as text.

These gaps are marked in place. For them I fall back on clearly labelled background knowledge.

**Baseline being improved (from the brief):**
- GetWriteWatch: about 3.6-3.8 ms per frame over 1-1.9 GB. That is about 1.9 us per call, about 0.94 us per MB queried, and about 0.24 us per dirty 4 KiB page.
- Guard faults: about 440 per frame.
- VirtualProtect: 7.3 ms per frame across threads, plus 4.4 ms of lock wait.
- **Total: roughly 15+ ms of CPU per frame spent on dirty tracking.**

---

### 1. Windows Hypervisor Platform (WHP) hardware dirty tracking

#### 1.1 What the API gives you

**[CONFIRMED]** `WHvMapGpaRange(Partition, SourceAddress, GuestAddress, SizeInBytes, Flags)` maps a page-aligned region of the *caller's own process* virtual memory into the guest physical address space.
- Flags include `WHvMapGpaRangeFlagTrackDirtyPages = 0x8`, alongside Read (1), Write (2) and Execute (4).
- Minimum OS: Windows 10 1803 (x64).
- https://learn.microsoft.com/en-us/virtualization/api/hypervisor-platform/funcs/whvmapgparange

**[CONFIRMED]** `WHvQueryGpaRangeDirtyBitmap(Partition, GuestAddress, RangeSizeInBytes, Bitmap, BitmapSizeInBytes)`:
- Returns one bit per page, with the bitmap rounded up to 8 bytes.
- Passing `BitmapSizeInBytes == 0` with a NULL bitmap *clears* the range's dirty state without querying it.
- The range must have been mapped with `TrackDirtyPages`, otherwise the call returns `WHV_E_GPA_RANGE_NOT_FOUND`.
- https://learn.microsoft.com/en-us/virtualization/api/hypervisor-platform/funcs/whvquerygparangedirtybitmap

**[CONFIRMED]** Support is advertised by the `DirtyPageTracking` bit in `WHV_CAPABILITY_FEATURES` (`WHvGetCapability(WHvCapabilityCodeFeatures)`). The same structure also has `DeviceAccessTracking`, and the extended exits include `GpaAccessFaultExit` and `ExceptionExit`. Callers must check the bit before use.
- https://learn.microsoft.com/en-us/virtualization/api/hypervisor-platform/funcs/whvgetcapability

**[CONFIRMED]** crosvm (ChromeOS VMM) has a WHPX backend that uses both pieces in production code:
- It sets `WHvMapGpaRangeFlagTrackDirtyPages` when `log_dirty_pages` is requested.
- `get_dirty_log()` calls `WHvQueryGpaRangeDirtyBitmap` per memory slot.
- `VmCap::DirtyLog` is gated on `Whpx::check_whpx_feature(WhpxFeature::DirtyPageTracking)`.
- Initial guest RAM is mapped *without* tracking. Tracking is opt-in per region.
- The file does not show whether the query also clears the bits.
- This is the best public reference implementation found.
- https://chromium.googlesource.com/chromiumos/platform/crosvm/+/7baf94a7af246e040bb79b56da7b43af814c6f60/hypervisor/src/whpx/vm.rs

**[REPORTED]** VirtualBox 7.2's NEM header has `NEM_NOTIFY_PHYS_MMIO_EX_F_TRACK_DIRTY_PAGES` and `NEMR3QueryMmio2DirtyBits` for MMIO2 ranges. That matches the WHP dirty-bitmap API, but I could not confirm the actual WHP call site.
- https://sources.debian.org/src/virtualbox/7.2.4-dfsg-3/include/VBox/vmm/nem.h

**[REPORTED]** Upstream QEMU WHPX: I found no evidence that it uses `TrackDirtyPages`. A March 2026 RFC adds dirty-page tracking to QEMU's *MSHV* accelerator (Linux root partition on Hyper-V), which fetches dirty bitmaps per GPA range and clears them in batches.
- https://patchew.org/QEMU/20260323135812.383509-1-magnuskulke@linux.microsoft.com/20260323135812.383509-33-magnuskulke@linux.microsoft.com

#### 1.2 Cost of WHP dirty tracking

**Gap.** No published per-call or per-GB timing of `WHvQueryGpaRangeDirtyBitmap` was found. Microsoft also does not document whether Hyper-V implements it with:
- (a) Intel PML (a hardware log),
- (b) EPT/NPT dirty bits harvested by scanning, or
- (c) SLAT write-protection with an intercept on the first write.

**[SPECULATIVE]** Expected behaviour:
- **If (a) or (b):** guest writes cost essentially nothing. The query cost is a hypervisor walk of second-level page tables plus a SLAT TLB flush (INVEPT) per query. That is the same order of work as GetWriteWatch's guest-PTE walk, but done once per range in the hypervisor, with no Windows working-set or VAD locks.
- **If (c):** each first write per page per frame costs a hypervisor-internal SLAT fault. That is cheaper than a Windows user-mode exception, likely sub-microsecond to a few microseconds, and is handled entirely in the hypervisor with no exit to your process.

Either way the *guest* never sees a fault. **You must benchmark: 1 GB mapped, query + clear, with 0 / 1 k / 100 k dirty pages.**

**[CONFIRMED]** Intel PML background:
- The hardware logs the GPA of each page whose EPT dirty bit transitions 0 to 1 into a 512-entry (4 KiB) per-vCPU buffer.
- A VM exit occurs only when the buffer is full.
- It replaces the classic "write-protect all guest pages, trap every first write" approach.
- KVM got it in Linux 4.0 and Xen in 4.6. One paper measured up to 10.18% shorter live-migration/checkpoint times versus write protection.
- PML only logs writes, and only the first write per page until the dirty bit is cleared.
- Sources: https://arxiv.org/pdf/2001.09991 , https://arxiv.org/pdf/2209.13111 , https://bugs.edge.launchpad.net/bugs/1397860

**[CONFIRMED]** A 2019 KVM series notes that PML is bypassed for nested guests, where writes cause EPT-violation exits instead. This matters if Windows already runs under VBS: WHP partitions are then *siblings* of the root partition, not nested, so this should not apply.
- https://lore.kernel.org/all/5c39ee9b-3b58-f1c9-889d-6e012bbbac6c@redhat.com/T/

**[REPORTED]** AMD now has an equivalent:
- AMD published "AMD64 Page Modification Logging" (pub. #69208 rev 1.00, March 2026).
- Linux KVM "SVM: Add Page Modification Logging (PML) support" went through versions from September 2025 to May 2026.
- Phoronix reports it merged for Linux 7.4, enabled by default on **EPYC Zen 6**.
- Consumer Zen 4/5 and Zen 5 EPYC are not confirmed to have it.
- Sources: https://kib.kiev.ua/x86docs/AMD/SEV/69208-r1.00.pdf , https://ci.syzbot.org/series/29deff7d-9fd9-4d81-ac0e-0000d3c55f2e , https://phoronix.com/news/Linux-7.4-KVM (403 on fetch; from search summary)

**Implication.** On today's AMD desktop chips, any hypervisor dirty tracking is EPT/NPT-dirty-bit-scan or write-protect based, not log based.

#### 1.3 VM exit costs on WHP

**[REPORTED]** The only measured WHPX exit table found comes from an openEuler `epkg` performance analysis (hardware unstated, WSL2-style host). Average exit round-trip latency through `WHvRunVirtualProcessor`:

| Exit type | Average latency |
|---|---|
| MemoryAccess (MMIO/unmapped GPA) | 3.0 us |
| X64IoPortAccess | 9.1 us |
| X64MsrAccess | 6.7 us |
| Canceled (`WHvCancelRunVirtualProcessor`) | 14.0 us |
| X64Cpuid | 51 us |
| Mean over 5,247 exits | 7.4 us |

- https://gitcode.com/openeuler/epkg/blob/master/docs/PERFORMANCE_ANALYSIS.md

**Implication [SPECULATIVE].** Budget **3-10 us per exit** on WHP, which is worse than KVM's roughly 1 us.
- An Xbox title making about 2,000-20,000 "host" calls per frame (D3D/driver calls, file I/O, sync, time queries) would pay 6-200 ms per frame if each call exits.
- **That rules out "one exit per import call."** Only a design where nearly all runtime code (including the D3D12 front end) runs *inside* the guest, with exits only for batched host operations, is viable.

**[CONFIRMED]** Hyperlight (Microsoft, CNCF sandbox):
- Runs *no-OS* guests (no_std Rust/C ELF) on KVM, MSHV, WHP or HVF.
- Claims millisecond VM creation, microsecond function calls, and about 0.9 ms per micro-VM from a warm pool.
- Explicitly not for workloads that need syscalls. Host calls go through `outb` exits.
- Supports snapshot/restore of VM memory. The README says nothing about dirty-page tracking.
- Useful as a WHP "minimal VMM" code reference, not as a ready solution.
- Sources: https://github.com/hyperlight-dev/hyperlight , https://opensource.microsoft.com/blog/2025/02/11/hyperlight-creating-a-0-0009-second-micro-vm-execution-time/

#### 1.4 Running a 64-bit Windows user-mode process inside a WHP partition: precedent

**[CONFIRMED] WinVisor** (x86matthew, write-up by Elastic Security Labs, January 2025) is the closest existing project. It runs an unmodified x64 Windows EXE's user-mode code in a WHP partition.
- https://www.elastic.co/security-labs/winvisor-hypervisor-based-emulator

How it works:
- **Setup:** It launches the target suspended and strips the IAT/TLS data directories so DLLs do not load early. It lets Windows initialise up to the entry point, then takes over. The hypervisor logic is a DLL injected into the target, because WHP can only map memory from the calling process.
- **Paging:** A tiny CPL0 bootloader sets up 4-level guest page tables (CR3 points to the PML4), then `SYSRET`s to CPL3. The guest virtual layout mirrors the host process.
- **Mapping:** Pages are mapped on demand. A guest access to a non-present page exits, and the host maps the page into the guest. Only 256 pages (1 MB) are mapped at once by default, with FIFO eviction and a CR3 reload to flush.
- **Syscalls:** `MSR_LSTAR` points at a placeholder kernel address, so `SYSCALL` page-faults into a handler. The handler reads RAX and R10/RDX/R8/R9 plus stack arguments (up to 32), replays the syscall on the host, writes back RAX, and resumes via SYSRET/IRETQ. `INT 2E` is handled through placeholder IDT vectors.
- **Limitations:**
  - Single thread only. Other threads run natively.
  - Thread/process creation and APCs can escape.
  - win32k user-mode callbacks bypass the VM.
  - Software exceptions are not virtualised.
  - All guest memory is RWX.
  - There is a WHP bug where reading the hypervisor shared page hangs the vCPU.
- **Benchmarks:** none published.

**Takeaways for this runtime [SPECULATIVE]:**
1. **Memory mapping.** Unlike WinVisor's 1 MB window, you would map *all* title memory once, 1:1 (GPA = host VA, or GPA = offset into the section), with large guest pages. Use `TrackDirtyPages` only on the GPU-visible ranges. Because `WHvMapGpaRange` takes any VA of the caller process, a section view can be the source. That sidesteps the "GetWriteWatch does not work on mapped views" problem entirely, though you must verify that dirty tracking works on view-backed ranges.
2. **Threads.** Each title thread needs its own vCPU and its own host thread blocked in `WHvRunVirtualProcessor`. Xbox titles use 6-7 game threads, which is fine.
3. **Exits.** Syscalls and imports must not exit per call. The runtime's HLE layer (kernel exports, D3D12X front end, XAudio and so on) must run *inside* the guest at CPL3 or a guest CPL0. It should exit only with batched work (command buffers, I/O requests), and use shared-memory rings to host worker threads.
4. **Exceptions.** Title SEH/VEH, TLS, FS/GS bases, XSAVE state, RDTSC and CPUID must all be virtualised. CPUID exits cost about 51 us each in the table above, so titles that spin on CPUID would suffer. They can be patched.
5. **Engineering effort.** This is a large redesign, effectively a mini guest kernel. It is weeks to months of work, not a patch.
6. **Availability.** WHP must be enabled (the "Windows Hypervisor Platform" optional feature). It is available on Windows 11 Home. Users running other hypervisors (old VMware/VirtualBox versions) may have conflicts.

**Other "user mode in a VM" precedents (background, [SPECULATIVE]: not re-fetched this session):**
- **Dune** (Stanford, OSDI'12) runs a Linux process in VMX non-root ring 0 with direct access to its own page tables. Syscalls are forwarded to the host by VMCALL.
- **gVisor's KVM platform** runs the sandboxed app in a KVM guest, with the Sentry kernel handling syscalls via ring transitions.
- **Blink** and unikernels (Nanos/OPS, Unikraft) are less relevant.
- **Xbox OS itself** runs titles in a dedicated "Exclusive"/"Game OS" partition on the Xbox hypervisor. Conceptually that is the same shape as the WHP design above, but the tooling is not public.

---

### 2. Windows-internals routes to cheaper dirty information

#### 2.1 How GetWriteWatch is actually implemented (and why it costs ~0.94 us/MB)

**[REPORTED, reverse-engineered]** gsuberland's "Windows-Reverse-Engineering" notes (`MEM_WRITE_WATCH.md` and `_internals.c`):
- `VirtualAlloc(MEM_RESERVE|MEM_WRITE_WATCH)` goes through `NtAllocateVirtualMemory`, `MiAllocateVirtualMemory`, `MiReserveUserMemory` and `MiCreateWriteWatchView`.
- `MiCreateWriteWatchView` allocates a one-bit-per-page bitmap (pool tag "Mmww", an `_RTL_BITMAP_EX` inside `_MI_VAD_EVENT_BLOCK`) attached to the **VAD** via `MiInsertVadEvent`, and sets `Process->Flags.WriteWatch`.
- Bits are set by `MiCaptureWriteWatchDirtyBit`, which is called from `MiRevertValidPte`, `MiWsleFlush`, `MiMakeVaRangeNoAccess`, `MiMakeCombineCandidateClean`, `MiProtectAweRegion` and `MiBuildForkPte`. In other words, **Windows harvests the hardware PTE Dirty bit when it manipulates PTEs**, folds it into the VAD bitmap, and the write itself takes no fault.
- `NtGetWriteWatch` walks the VADs and their event blocks, and involves "TLB flushes, management of working sets, and pagetable lock."
- `NtResetWriteWatch` "flushes the dirty bits to the PFNs."
- Sources: https://github.com/gsuberland/Windows-Reverse-Engineering ; files `MEM_WRITE_WATCH.md` and `MEM_WRITE_WATCH_internals.c` (raw.githubusercontent.com)

**[CONFIRMED]** Geoff Chappell's MMPTE_HARDWARE page:
- On x64, the hardware R/W bit (0x2) is named `Dirty1`, the hardware Dirty bit is 0x40, and bit 0x800 is the software "Write" bit, Windows' record of whether write access should be restored.
- When the Memory Manager acts on a set Dirty bit, it clears **both Dirty and Writable** so other CPUs cannot race it. The next write therefore takes a (kernel-internal, cheap) fault that re-sets them.
- https://www.geoffchappell.com/studies/windows/km/ntoskrnl/api/mm/mi/mmpte/hardware.htm

**[SPECULATIVE] What follows from this:**
- GetWriteWatch with reset walks every PTE in the queried range. It moves Dirty into the bitmap, clears Dirty and Writable, and issues one TLB flush per call (an IPI shootdown to every core running the process).
- Your measured 0.94 us per MB is about 3.7 ns per PTE, which is consistent with a PTE walk.
- The 1.9 us per call is the syscall, locks and flush.
- The 0.24 us per dirty page is the "Mmww" bitmap/PFN bookkeeping plus the in-kernel re-dirty fault the *next* time the title writes that page. **That in-kernel fault is cheap (no user-mode exception), and it is why write-watch beats guards.**
- **The cost is proportional to bytes queried, not bytes dirty.** The biggest lever is to query less memory, not to find a faster API.

**[CONFIRMED]** On Windows, GetWriteWatch fails if the range is not within a single view/allocation (observation by Paul Gofman on LKML):
- https://www.lkml.org/lkml/2023/7/27/1190

**[CONFIRMED]** MapViewOfFile3 supports only data and pagefile-backed sections. Neither MapViewOfFile3 nor VirtualAlloc2 placeholders document any write-watch flag. The MSDN GetWriteWatch page still says the region must come from VirtualAlloc with MEM_WRITE_WATCH.
- https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile3
- https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-getwritewatch

**No evidence was found** of a 24H2/25H2 change that adds write watch to section views. **[SPECULATIVE]:** the VAD-event-bitmap design is per-VAD. `MiAllocateChildVads` appears among the callers of `MiCreateWriteWatchView`, which hints at child-VAD support for placeholders, but that is for *private* placeholder splits, not section views. Testing `VirtualAlloc2(MEM_RESERVE|MEM_RESERVE_PLACEHOLDER|MEM_WRITE_WATCH)` followed by `VirtualAlloc2(MEM_REPLACE_PLACEHOLDER|MEM_COMMIT)` costs nothing to try. Do not expect `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)` to inherit write watch.

#### 2.2 NtQueryVirtualMemory / working-set info

**[CONFIRMED]** `PSAPI_WORKING_SET_EX_BLOCK` (`MemoryWorkingSetExInformation`) exposes these fields and **no dirty or modified bit**:
- Valid
- ShareCount (up to 7)
- Win32Protection
- Shared
- Node
- Locked
- LargePage
- Bad
- https://learn.microsoft.com/windows/win32/api/psapi/ns-psapi-psapi_working_set_ex_block
- ReactOS mirror: https://doxygen.reactos.org/d8/d8a/union__MEMORY__WORKING__SET__EX__BLOCK.html

**This route is a dead end for dirty information.**

**[SPECULATIVE]** `MemoryRegionInformation` / `MemoryBasicInformation` are per-region, not per-page. `NtSetInformationVirtualMemory` classes (prefetch, page priority, CFG targets) do not return dirty state.

#### 2.3 Kernel-driver option (read and clear PTE Dirty bits yourself)

**[SPECULATIVE, design analysis; no public project found that does exactly this]**

A signed driver could, once per frame, for each tracked VA range:
1. Lock the address space.
2. Walk the PML4, PDPT, PD and PT for the target process (via `MmGetVirtualForPhysical`/self-map, or `ZwQueryVirtualMemory` plus PTE base).
3. Collect `PTE.Dirty` (bit 6) into a bitmap and clear it.
4. Issue **one** process-wide TLB flush at the end, instead of one per call or region.

Expected cost:
- About 1-3 ns per PTE, so 1.9 GB (465 k PTEs) costs about 0.5-1.5 ms single-threaded. It can be split by range across cores.
- The single IPI flush adds about 5-20 us.
- Total: roughly **0.6-1.5 ms per frame, or about 2-6x better than GetWriteWatch**.

Showstoppers and risks:
- **Data loss.** The Windows MM *owns* the Dirty bit. For pageable or section-backed pages, clearing Dirty behind MM's back can cause a modified page to be treated as clean and discarded on trim. The tracked memory would have to be locked: `VirtualLock`, large pages (`MEM_LARGE_PAGES`, where one Dirty bit covers 2 MB, which is too coarse), or AWE. Alternatively, mirror MM's own protocol: clear Dirty *and* `Dirty1`, and let `MiSetDirtyBit` restore them on the next write. That keeps MM coherent because MM tolerates that state, but it is undocumented and fragile across builds.
- **Signing.** Shipping a kernel driver needs EV-certificate attestation or WHQL signing. HVCI-compatible code is required by default on Windows 11 (the memory-integrity setting). Anti-cheat software may flag it.
- **Precedents.** Cheat Engine's DBVM and its kernel module, and System Informer's KPH, read memory but expose no "harvest dirty bits" API. I found no off-the-shelf dirty-page-tracking driver for Windows. (Searches ran out before more targeted queries, so this gap should be re-checked.)

#### 2.4 VirtualProtect cost, batching, TLB shootdowns

**[CONFIRMED, Linux, qualitative]** IPI-based TLB shootdowns cost "several thousand cycles" and interrupt every target core. The cost grows with the number of cores the process runs on. Permission changes, which is what `VirtualProtect` does, are a primary trigger.
- https://arxiv.org/html/2409.10946v1
- https://www.doc.ic.ac.uk/~lvilanov/publications/files/pact11_didi.pdf (DiDi, PACT'11; the numbers could not be extracted)
- https://www.usenix.org/conference/atc17/technical-sessions/presentation/amit (Amit, ATC'17)

**No Windows-specific shootdown measurement was found.**

**[SPECULATIVE]** On a 16-24-thread desktop, expect about 2-10 us per shootdown on the calling thread, plus a few hundred ns stolen from every other core running the process.

Your numbers decompose as follows:
- 7.3 ms of VirtualProtect plus 4.4 ms of lock wait, at about 440 re-arms per frame, is about 17 us per call (wall) plus 10 us of lock wait.
- The lock is very likely the process **address-space or working-set push lock**, which serialises against the title's own allocations and faults.

What helps:
1. **Coalesce.** Re-arm contiguous dirty runs with one call each. Re-arm from one thread at one point in the frame to avoid lock convoying.
2. **Coarser granules.** 64 KiB, or the title's resource alignment. Fewer calls, at the price of more false-dirty bytes.
3. **Do not re-arm hot pages (the "hot set").** A page that faulted in N consecutive frames should stay writable and be treated as *always dirty* (or hash-compared, see §5). Typical game frames re-write the same constant/upload buffers every frame. Those pages generate a fault *and* a VirtualProtect every frame for zero information. **This alone could remove most of the 440 faults and most of the 7.3 ms.**
4. **NtProtectVirtualMemory instead of VirtualProtect.** VirtualProtect is a thin kernelbase wrapper, so there is no meaningful saving. There is no documented multi-range protect syscall. **[SPECULATIVE]**

#### 2.5 Exception (guard fault) cost on Windows x64 and tricks to cut it

**[REPORTED]** No public microsecond figure for a Windows x64 access-violation round trip (`KiPageFault`, `KiDispatchException`, `KiUserExceptionDispatcher`, `RtlDispatchException`, VEH, `NtContinue`) was found in emulator projects (Dolphin, RPCS3, Xenia, Cemu) or in WG21 papers. Sources only say that raising SEH is "always expensive" and that a C++ throw costs about 2 us.
- https://lists.boost.org/archives/list/boost@lists.boost.org/message/CERPJYCTOPITVHIRTNMBXNYJHMBMQRL2
- https://open-std.org/jtc1/sc22/wg21/docs/papers/2019/p1886r0.html

**[SPECULATIVE, commonly reported in emulator circles]** About 2-5 us per guard fault with a lean VEH that is first in the chain. Your 440 faults per frame is therefore about 1-2 ms, which is less than the VirtualProtect bill.

**[CONFIRMED, Wine]** Gofman's write-watch benchmark (MR 7871) gives average **write-to-page time**:

| Implementation | Write-to-page time |
|---|---|
| Native Windows write watch | 210-410 ns |
| Wine with UFFD | 175-350 ns |
| Wine with the old mprotect+SIGSEGV fallback | 1.3 us (light load) up to **70-73 us** (8 threads, 8192 pages) |

The fallback's figure is due to `mprotect` VMA splitting and Wine's global virtual-memory lock.
- https://list.winehq.org/archives/list/wine-gitlab@list.winehq.org/message/JXKI3P6HX4BIH63NBNKFKJO6CV43PZ43

**This is the strongest quantitative evidence that fault-based tracking under contention is 100x+ worse than kernel-side tracking, and that lock contention, not the fault itself, dominates.** Your 4.4 ms of lock wait is the Windows analogue.

Tricks to make a fault cheaper:
- **Instrumentation callback** (`NtSetInformationProcess(ProcessInstrumentationCallback, ...)`) **[SPECULATIVE / background]**. The callback runs on every kernel-to-user return, including exception delivery, so a handler can catch the AV *before* `KiUserExceptionDispatcher`. That skips the VEH/SEH chain walk and `RtlDispatchException`. It saves perhaps 0.5-1 us per fault. It does not remove the kernel trap or the context capture, and it adds cost to every syscall return in the process. Wine notes that anti-cheat software hooks `KiUserExceptionDispatcher` similarly (https://list.winehq.org/archives/list/wine-gitlab@list.winehq.org/message/2AG4PGWBEE2JITPH3TIUGPEFCDYVR7XE). **Marginal win; not recommended unless fault counts stay high.**
- **Avoid the second syscall.** Re-protecting in the handler with VirtualProtect costs a shootdown-free upgrade (RO to RW does not need a shootdown) plus the address-space lock. Recording the page and deferring the *downgrade* to a batched per-frame pass (as in §2.4) is the main win.
- **Kernel-mode shortcut.** Only a driver or a hypervisor can handle the write without a user-mode exception. That is exactly what write watch (in-kernel `MiSetDirtyBit`), UFFD-WP-async (Linux) and EPT/PML (WHP) do.

---

### 3. Linux / Wine / Proton as host

#### 3.1 Wine's GetWriteWatch implementations (timeline)

- **Old fallback [CONFIRMED]:** `mprotect` + SIGSEGV, with handling under Wine's global virtual lock (see the numbers in §2.5).
- **PAGEMAP_SCAN + UFFD_FEATURE_WP_ASYNC [CONFIRMED]:** In 2023 Gofman posted a series to `dlls/ntdll/unix/virtual.c` using `ioctl(pagemap_fd, PAGEMAP_SCAN)`, and commented on the kernel series. On the kernel side, the series is Muhammad Usama Anjum's PAGEMAP_SCAN (Linux 6.7). Design details:
  - Soft-dirty was rejected because VMA merging and `mprotect` produce false positives, and reading it is slow.
  - `UFFD_FEATURE_WP_ASYNC` lets the kernel resolve write-protect faults itself and record "written."
  - `PAGEMAP_SCAN` with `PM_SCAN_WP_MATCHING` returns written ranges and re-protects them atomically in one call, which is GetWriteWatch with reset.
  - Sources: https://lwn.net/Articles/940704 , https://www.kernel.org/doc/Documentation/admin-guide/mm/pagemap.rst
- **Merged in Wine 10.7 (May 2025) [CONFIRMED/REPORTED]:** "ntdll: Use UFFD for write watches support if available" (MR 7871, Paul Gofman, CodeWeavers). It needs kernel 6.7 or later.
  - Motivating case: Streets of Rage 4 level loads (.NET GC) took 6-8 s under the fallback, 1.5-2 s with UFFD, and were "near instant" on Windows.
  - Source: https://www.gamingonlinux.com/2025/05/wine-10-7-released-with-an-interesting-loading-time-performance-improvement/

**Gofman's micro-benchmark [CONFIRMED].** Values are average write-to-page time / average GetWriteWatch time. The query unit is shown as "ms" in the fetched text, but it is almost certainly **us**: the macOS follow-up uses us for the same benchmark.

| Threads, pages, delay | Windows | Wine with UFFD | Fallback |
|---|---|---|---|
| 6 thr, 1080 pg, 3 ms | 210 ns / 40 | 178 ns / 40 | 1800 ns / 1000 |
| 8 thr, 8192 pg, 3 ms | 290 ns / 290 | 245 ns / 295 | 70 000 ns / 1800 |
| 8 thr, 8192 pg, 1 ms | 410 ns / 265 | 340 ns / 285 | 71 000 ns / 1480 |
| 8 thr, 64 pg | 245 ns / 5 | 210 ns / 7 | 230 ns / 10 |

- https://list.winehq.org/archives/list/wine-gitlab@list.winehq.org/message/JXKI3P6HX4BIH63NBNKFKJO6CV43PZ43

**Conclusion [CONFIRMED by these numbers]:** Wine+UFFD write watch is *on par with* native Windows, about 15% faster per write and equal per query. It is **not dramatically faster** than native Windows.

Caveats in the MR:
- Socket I/O into watched buffers is not marked dirty.
- There are commit/decommit corner cases.
- UFFD tracking works on GPU-driver-mapped memory where `mprotect` tracking does not (useful for apitrace).

**macOS (MR 9090, Marc-Aurel Zent, October 2025) [CONFIRMED]:** Mach COW-based write watch. Writes are fast (about 370-640 ns) but GetWriteWatch is slow: 12.6 ms for 1080 pages and 113-120 ms for 8192 pages, versus 80-509 us on Windows. It was a net win in .NET workloads only because the fallback blocks all threads.
- https://list.winehq.org/hyperkitty/list/wine-gitlab@list.winehq.org/message/GF7R6WWUFVZKC4RO6ROGVCMRIB4ILVCF/

**[REPORTED]** A reader comment says Proton/SteamOS had a similar kernel-assisted mechanism before upstream UFFD.
- https://www.gamingonlinux.com/2025/05/wine-10-7-released-with-an-interesting-loading-time-performance-improvement/

#### 3.2 What a Linux-hosted version of *this runtime* could do directly

**[SPECULATIVE/background]** On Linux the runtime does not need to go through Wine's GetWriteWatch at all.
- **UFFD-WP async on shared memory.** Register the title's shared mappings (memfd/shmem: Linux's equivalent of section views, which is exactly the case Windows cannot handle) with `UFFDIO_REGISTER_MODE_WP` and `UFFD_FEATURE_WP_ASYNC`.
  - uffd-wp on shmem/hugetlbfs has been supported since about 5.19. Async mode and PAGEMAP_SCAN arrived in 6.7. The kernel docs (https://kernel.org/doc/html/next/admin-guide/mm/userfaultfd.html) describe uffd-wp as "equivalent to (but faster than) using mprotect and a SIGSEGV signal handler."
  - Each frame, one `PAGEMAP_SCAN(PAGE_IS_WRITTEN, PM_SCAN_WP_MATCHING)` call per range returns compact `page_region` runs (adjacent dirty pages collapsed) and re-arms them.
  - **Expected cost [SPECULATIVE]:** similar to Windows GetWriteWatch per MB (page-table walk) but with no user-mode faults at all, **so it also replaces the guard path**. Gofman notes that huge pages are tracked at huge-page granularity, so keep tracked memory on 4 KiB pages.
- **Soft-dirty** (`/proc/pid/clear_refs` = 4 plus a read of `/proc/pid/pagemap`) is whole-process, has false positives, and is slow (LWN). Not recommended.
- **KVM dirty ring** (KVM_CAP_DIRTY_LOG_RING, Linux 5.11+) and `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2` / `KVM_CLEAR_DIRTY_LOG` **[SPECULATIVE/background; the docs page was too long to fetch the section]**. These are only relevant if you take the VM route on Linux:
  - The dirty ring gives a per-vCPU ring of dirtied GFNs, harvested from user space without a bitmap scan. Cost is proportional to dirty pages, not memory size.
  - Combined with Intel PML (and AMD PML on Zen 6+), guest writes are nearly free.
  - **On Linux, the dirty ring is the asymptotically best mechanism of everything in this report**, but it requires the VM design.

---

### 4. Hardware features

| Feature | What it does | Availability | Relevance |
|---|---|---|---|
| x86 PTE Dirty bit (bit 6) | HW sets it on the first write through a translation | All x86-64 | This is what Windows write watch and Linux soft-dirty/UFFD ultimately rely on. A user process cannot read it directly. [CONFIRMED, Chappell] |
| EPT/NPT A/D bits | Dirty bit in second-level tables | Intel since Haswell; AMD NPT | Lets a hypervisor (WHP) scan for dirty guest pages without trapping. [SPECULATIVE re Hyper-V's use] |
| **Intel PML** | 512-entry per-vCPU log of GPAs whose EPT D-bit was set; exit when full | Intel Broadwell-and-later server/client parts with VMX | Hypervisor dirty logging with near-zero guest cost. [CONFIRMED arXiv 2001.09991] |
| **AMD PML** | Equivalent log for SVM | Spec rev 1.00, March 2026; Linux 7.4 enables it on **EPYC Zen 6** | Not on current consumer AMD. [REPORTED] |
| ARM FEAT_HAFDBS (DBM) | HW-managed dirty state in stage-1/2 descriptors | ARMv8.1+; WHP on ARM64 exposes `Hdbs` | Not applicable to x64 hosts. [CONFIRMED in the WHvGetCapability ARM64 feature list] |
| Intel LAM, CXL | — | — | Not relevant to dirty tracking (no dirty-log facility). [SPECULATIVE] |

**Scanning cost of A/D bits [SPECULATIVE].** About 1-3 ns per PTE when the page tables are cache-resident. 1.9 GB of 4 KiB pages is 465 k PTEs (3.6 MB of PTEs), so about 0.5-1.4 ms single-threaded.

---

### 5. Hashing / compare as an alternative

**[CONFIRMED] xxHash** (i7-9700K, clang -O3, in-cache 100 KB input; https://xxhash.com/):

| Hash | Throughput |
|---|---|
| XXH3 (AVX2) | 59.4 GB/s |
| XXH128 (AVX2) | 57.9 GB/s |
| XXH3 (SSE2) | 31.5 GB/s |
| XXH64 | 19.4 GB/s |
| **memcpy from RAM** | **28.0 GB/s** (i7-9700K), **28.5 GB/s** (Zen 5), 45 GB/s (M1 Pro) |

The site says the memcpy line shows "where the memory wall sits."

**[CONFIRMED/REPORTED] CRC32C:**
- Linux kernel VPCLMULQDQ CRC32C on Zen 5 (Turin) reaches about 89 GB/s on 16 KiB buffers (in cache).
- crc-fast reports about 112 GiB/s at 1 MiB on Sapphire Rapids (single- versus multi-core unclear).
- These are compute ceilings far above DRAM bandwidth.
- https://docs.rs/crate/crc-fast/1.2.2/source/README.md and https://commitfest.postgresql.org/patch/5545

**[REPORTED] BLAKE3:**
- About 12.7 GB/s single-thread on Zen 5 EPYC (64 KB inputs).
- Up to about 140 GiB/s across 48 cores (spec paper, as cited by a secondary blog).
- Cryptographic strength is unnecessary here, so XXH3 or CRC32C is the better choice.
- https://shattered.io/blake3-vs-sha-512-2026/ (low-reliability source)

**[REPORTED] DRAM bandwidth:**
- One Zen 4 core reads about 50 GB/s from a 3 GB array (Chips and Cheese, via search summary).
- Each Zen 5 desktop CCD is capped at 64 GB/s read; the system theoretical peak is 96 GB/s at DDR5-6000.
- Arrow Lake P-cores can reach near-full DRAM bandwidth (above 60 GB/s).
- https://old.chipsandcheese.com/2024/08/14/amds-ryzen-9950x-zen-5-on-desktop/ , https://chipsandcheese.com/p/examining-intels-arrow-lake-at-the

**Arithmetic for "hash everything every frame" [SPECULATIVE estimates from the above]:**

| Candidate memory per frame | 1 core (~25-50 GB/s, DRAM-bound) | All cores (~60-80 GB/s practical) |
|---|---|---|
| 1.9 GB | 38-76 ms | 24-32 ms, and saturates DRAM, starving the title |
| 1 GB | 20-40 ms | 13-17 ms |
| 256 MB | 5-10 ms | 3-4 ms |
| 64 MB | 1.3-2.6 ms | ~1 ms |
| 16 MB (hot set) | 0.3-0.6 ms | ~0.2 ms |

memcmp against a shadow copy reads *two* streams, so it is about 2x worse than hashing. It also doubles the memory footprint. **It is only competitive for small hot sets.**

**Verdict:**
- Whole-memory hashing is 5-20x **worse** than the current 15 ms tracking bill and also burns DRAM bandwidth.
- Hashing is excellent as the **hot-set** strategy (§2.4 item 3). Pages written every frame are kept unprotected and hashed or simply re-uploaded each frame. Note that "always re-upload" is often cheaper than hashing, because the upload copy must read the bytes anyway: if a page is dirty 90% of frames, hashing only adds work.

---

### 6. Ranked options for this runtime

Costs are per-frame CPU estimates for the brief's workload (1-1.9 GB tracked, about 440 guarded-page writes per frame, unknown write-watch dirty count). Baseline is about 3.7 ms GetWriteWatch + about 1-2 ms faults + 7.3 ms VirtualProtect + 4.4 ms lock wait, **roughly 15-17 ms**. Every number below is **[SPECULATIVE]** unless it is the measured baseline.

**1. Hot-set demotion + batched/coalesced re-arm for guarded views.** (Low effort, Windows, do first.)
- Pages or 64 KiB granules that fault K frames in a row (for example K=3) stop being guarded. They are treated as always dirty, or XXH3-checked if their upload is expensive.
- Cold pages are re-armed once per frame from a single thread, with adjacent pages coalesced into one VirtualProtect per run.
- Periodically (every N frames) re-arm the hot set to detect pages that have gone cold.
- Expected: faults drop from 440 to tens, VirtualProtect from 7.3 ms to about 0.3-1 ms, lock wait from 4.4 ms to near 0.
- **Total about 4.5-6 ms per frame**, dominated by GetWriteWatch, a 10 ms saving with no new platform dependencies.

**2. Shrink what GetWriteWatch queries.** (Low-medium effort, Windows.)
- Cost is proportional to MB queried (0.94 us/MB), not to dirty bytes.
- Query only ranges that back GPU resources referenced since the last sync (the runtime knows the bound resources and descriptor heaps), instead of all 1-1.9 GB.
- Split long-idle ranges into a "query every N frames" class.
- If 300 MB is live per frame: **about 0.3-0.5 ms**.
- Also try `VirtualAlloc2(MEM_RESERVE_PLACEHOLDER|MEM_WRITE_WATCH)` + `MEM_REPLACE_PLACEHOLDER` to see whether more title memory can be private and watched rather than view-backed.
- Combined with option 1: **about 1-2.5 ms per frame total**.

**3. Move section-view memory to private write-watched memory where aliasing is not truly required.**
- Every byte moved from guards to write watch swaps "fault + VirtualProtect + lock" for about 0.94 us/MB of scanning plus about 0.24 us per dirty page.
- Whether this is feasible depends on why views are used (CPU/GPU aliasing, mirrors). Where only a few aliased ranges need views, keep guards just for those.
- Gain: proportional to the guarded share.

**4. WHP partition with `WHvMapGpaRangeFlagTrackDirtyPages`.** (Very high effort; potentially the best steady state on Windows.)
- It handles section views natively, the guest takes no faults, and there is no VirtualProtect or Windows MM lock at all.
- The query cost is unmeasured publicly. A guess is about 0.2-1 ms per frame for 1.9 GB, either an EPT D-bit scan or PML-backed.
- The cost moves to VM exits at **3-10 us each (reported WHPX average 7.4 us; CPUID 51 us)**. That requires running the HLE/D3D front end inside the guest and batching host work through shared rings.
- WinVisor proves the mechanics: syscall-forwarding via an LSTAR page fault, CPL0 bootstrap, guest page tables. It is single-threaded and has many gaps.
- **First do a 1-day micro-benchmark** with crosvm's `vm.rs` as the template: 2 GB mapped with tracking, one vCPU writing N random pages, timing `WHvQueryGpaRangeDirtyBitmap` plus clear, on Intel and AMD. **Only pursue this if the query is under 0.5 ms per GB.**

**5. Linux host: UFFD-WP-async + PAGEMAP_SCAN directly on memfd/shmem title memory.** (Medium effort; Linux only.)
- This replaces *both* guards and write watch with one kernel-side mechanism that works on shared mappings.
- Per-write cost about 175-350 ns (measured in Wine's benchmark; versus 210-410 ns on Windows). Query cost is page-table-walk bound, similar to GetWriteWatch.
- **About 1-4 ms per frame for 1-1.9 GB**, with no faults and no protect calls.
- Under Wine/Proton, plain GetWriteWatch on 6.7+ kernels already performs about the same as Windows (it is not faster). Guards via `mprotect` under Wine are **far worse** (70 us per write under contention), so a Wine build must avoid guards entirely.

**6. Kernel driver harvesting PTE Dirty bits with one TLB flush per frame.**
- About 0.6-1.5 ms per frame for 1.9 GB, and it works for views.
- High risk: MM coherency and data loss unless memory is locked, driver signing and HVCI, anti-cheat friction, and build fragility. Only for a controlled or dev build.

**7. Instrumentation-callback fast-path for guard faults.**
- Saves perhaps 0.5-1 us per fault: 0.2-0.4 ms per frame at 440 faults, almost nothing after option 1.
- Not worth it alone.

**8. Whole-memory hashing/compare.**
- 24-76 ms per frame for 1.9 GB (DRAM-bound): **rejected** as the primary mechanism.
- Use it only for hot sets of 16-64 MB (about 0.2-2.6 ms).

**Recommended path:** do options 1 + 2 now (expected 15-17 ms down to about 1.5-3 ms), then option 3 where feasible. Prototype option 4's dirty-bitmap micro-benchmark before committing to a VM redesign. For a Linux port, design around option 5 from the start.

---

### 7. Open questions to measure (none have public data)

1. `WHvQueryGpaRangeDirtyBitmap` cost per GB and per dirty page on Intel (PML-capable) versus AMD Zen 4/5. Does it work on ranges whose source is a section view?
2. Windows x64 guard-fault round trip (AV, VEH, continue) on your hardware, with and without other threads hammering the address-space lock.
3. Whether `MEM_WRITE_WATCH` survives `MEM_REPLACE_PLACEHOLDER` on 24H2/25H2.
4. TLB-shootdown cost of a single-page VirtualProtect (RW to RO) as a function of the number of active title threads on your CPU.

---

## Appendix F. Instrumenting the title's code instead of the OS (research pass 6)

*Original title: R6: Tracking CPU writes and reads of GPU-visible memory by analysing or instrumenting the title's code instead of relying on the OS*

**Scope.** The runtime loads an unmodified Xbox Series x86-64 PE natively on Windows and emulates unified memory by keeping GPU copies of title memory. Today it finds CPU writes with page-protection faults plus `GetWriteWatch`, which costs about 10-20 ms per frame across threads. This report looks at the alternative of changing or analysing the title's *code*: static rewriting, hot-patching the store sites that fault, hooking copy routines, static classification, and x64-to-x64 dynamic recompilation.

**Evidence labels**
- **[C] Confirmed:** I read it in a primary source (paper text, official docs or source code) during this research.
- **[R] Reported:** it comes from a search-result snippet, a secondary source, or a figure I couldn't open directly.
- **[S] Speculative:** my own inference or estimate, or recalled from memory and not re-verified here. Treat these as hypotheses to measure.

**Method note.** I ran about 25 web searches before the session's shared search quota ran out (the brief asked for 30+). After that I read pages directly: about 45 page and PDF reads, including full-text extraction of the E9Patch, GMAC/ADSM, LMC, Pin, DynamoRIO-transparency, Dr. Memory, AddressSanitizer and NVIDIA paged-GPU-memory papers, and source for Dolphin, Xenia, Ryujinx, apitrace and GFXReconstruct. Where a number was only in a figure I couldn't read, I say so.

---

### 0. Baseline: what the OS-based approach costs, and what prior art does

Three facts are useful before looking at alternatives.

1. **Graphics debuggers on Windows mostly use the same mechanism as this runtime.** Microsoft's PIX team says that "PIX and other graphics debuggers typically rely on WRITE_WATCH" to detect CPU writes to mappable D3D12 resources (UPLOAD and GPU_UPLOAD). Because WRITE_WATCH memory couldn't live in video memory on retail Windows (as of March 2023), GPU_UPLOAD resources were forced into system memory under capture, which can lower frame rate. [C] https://devblogs.microsoft.com/pix/pix-and-id3d12manualwritetrackingresource/
   - Microsoft's way out was **instrumentation by cooperation**, not more OS cleverness. With `D3D12_HEAP_FLAG_TOOLS_USE_MANUAL_WRITE_TRACKING` (0x2000) and `ID3D12ManualWriteTrackingResource::TrackWrite(Subresource, pWrittenRange)`, the application reports its own writes and PIX turns WRITE_WATCH off for that resource. [C] same URL.
   - The title will not call `TrackWrite`, so the runtime must synthesise the equivalent calls, which is what sections 2-3 are about.
2. **GFXReconstruct (LunarG) offers four memory-tracking modes for Vulkan:** `page_guard` (default), `userfaultfd` (Linux only), `assisted` (trusts `vkFlushMappedMemoryRanges`) and `unassisted` (dump everything on unmap/submit). [C] https://github.com/LunarG/gfxreconstruct/blob/dev/USAGE_desktop_Vulkan.md
   - The docs call page_guard "the most efficient, both performance and capture file size wise, mechanism". It "requires allocating shadow memory for all mapped memory".
   - userfaultfd "is less efficient performance wise than page_guard" but "should be fast enough for real-world applications and games".
   - unassisted is "very inefficient for performance and it will bloat capture file sizes". [C]
   - **page_guard on Windows (source read, [C]):** https://raw.githubusercontent.com/LunarG/gfxreconstruct/dev/framework/util/page_guard_manager.cpp
     - Protections are `PAGE_READWRITE | PAGE_GUARD` (full tracking with shadow memory) or `PAGE_READONLY` (write-only tracking), applied via `VirtualProtect`. A vectored exception handler is installed at priority 1 (`AddVectoredExceptionHandler(1, …)`).
     - Reads and writes are told apart by `ExceptionInformation[0]` (0 = read, 1 = write).
     - On a write fault the page is marked as an "active write block" and opened (`PAGE_READWRITE`); data is not copied at fault time.
     - At the sync point, `ProcessActiveRange` first sets the range to `PAGE_READONLY` (to trap racing writers), `memcpy`s shadow to real mapped memory, invokes the callback, then re-arms `PAGE_READWRITE|PAGE_GUARD`. Adjacent dirty pages are concatenated so one handler call covers "as large a range as possible".
     - **External-memory mode** (default `true` for D3D12) replaces guards with `GetWriteWatch(WRITE_WATCH_FLAG_RESET, …)` on a system-memory allocation, which removes shadow copies but cannot track reads. [C] https://raw.githubusercontent.com/LunarG/gfxreconstruct/dev/USAGE_desktop_D3D12.md
     - **Documented failure mode:** system calls such as `fread()` into guarded memory do not raise a user-mode fault, so "the function will fail". [C] USAGE_desktop_Vulkan.md
   - **Lesson for this runtime:** the most mature open-source capture tool's best Windows mode is exactly the runtime's current approach (guard or read-only fault plus write-watch). No public tool does better *transparently*. Every improvement in the industry has needed either app cooperation (PIX `TrackWrite`, Vulkan explicit flush) or diffing (RenderDoc).
3. **RenderDoc diffs.** For D3D12 persistent maps, "RenderDoc must compare the whole allocation at every submit to determine what might have changed". It recommends small allocations or few submits per frame, and avoiding allocations of 1 GB and above. [C] https://renderdoc.org/docs/behind_scenes/d3d12_support.html
   - **apitrace (GL)** emulates coherent persistent maps with a shadow mapping, `NO_ACCESS`/read-only page protection, a VEH/SIGSEGV handler, and a dirty-page bitmap. Its handler has a useful heuristic: on a write fault it **widens the unprotected range when writes are sequential**, "Ensure that we would have log(n) page exceptions if traced application writes to n consecutive pages". `commitWrites()` re-protects dirty pages read-only, then coalesces consecutive dirty pages into single `memcpy`s. [C] https://raw.githubusercontent.com/apitrace/apitrace/master/wrappers/glmemshadow.cpp
     - That log(n) trick is directly reusable in the current fault handler to cut fault counts on streaming writes, with no instrumentation at all. [S: benefit depends on the title's write pattern]

**What a fault costs.** I found no rigorous public measurement of the Windows user-mode exception round trip (fault → `KiUserExceptionDispatcher` → VEH → `NtContinue`).
- An MMU textbook uses 2 µs per minor fault as an illustrative figure. [R] https://kalairajah-personal.github.io/the-mmu-handbook/chapters/chapter-07-WITH-FIGURES.html
- My estimate for a fault plus VEH plus a `VirtualProtect` syscall on modern Windows is roughly **2-10 µs**. Re-protecting pages *also* causes TLB-shootdown IPIs to every core running the process's threads, a cost paid by threads that never touched the page. [S]
- At that rate, 10-20 ms/frame corresponds to roughly 2,000-10,000 fault or re-protect events per frame. [S] This is the budget any instrumentation scheme must beat.

---

### 1. Static binary rewriting of x86-64 to add store instrumentation

#### 1.1 E9Patch / E9Tool (NUS, PLDI 2020): the best fit among static rewriters

**Design [C]** (paper text extracted from https://gaoxiang9430.github.io/papers/PLDI20.pdf):
- E9Patch rewrites x86-64 binaries **without control-flow recovery**. It never moves instructions and never changes the set of jump targets.
- Each patched instruction is replaced by a `jmpq rel32` (opcode E9, 5 bytes) to a trampoline. Patch sites shorter than 5 bytes are a problem because overwriting the successor instruction is unsafe when it might be a jump target.
- **Tactics:**
  - B1: direct jump, when the instruction is at least 5 bytes.
  - B2: *instruction punning*, where the jump's rel32 overlaps the following instruction's bytes, so the trampoline address is dictated by those bytes.
  - T1: padded jumps, using redundant prefixes.
  - T2: *successor eviction*, which moves the next instruction to its own trampoline so its bytes change and new puns appear.
  - T3: *neighbour eviction*, which uses a "double jump" through a freed nearby slot.
  - Patching runs in reverse address order (strategy S1).
- **Coverage:** B1+B2 alone patch "only 72.79% of all jump instructions and 81.63% of all heap write instructions". With T1-T3, E9Patch "patches 1.05×10^7 instructions while only 1098 fail", nearly 100%. Without T3, coverage would be "merely 90.5%". [C]
- **PIE matters:** "Even the baseline (Base%) for PIE binaries is >93%", because trampolines can go in negative address space. [C]
  - Xbox titles are relocatable PE images, so the runtime can choose the load address and leave room for trampolines within ±2 GB. [S]

**Overheads [C]** (same paper; Xeon Silver 4114):
- **Heap-write instructions (A2, empty instrumentation, SPEC2006): +64.71% runtime.** Jump instrumentation (A1): +110.81%.
- Browsers with A2: **+113% for Chrome, +46% for Firefox** (Dromaeo DOM).
- Heap-write bounds checking with LowFat: +127.27% SPEC; +170%/+60% for Chrome/Firefox.
- File size with physical page grouping: +30.90% (A2). Without grouping: +568.96%.
- The authors compare with relocating rewriters: "+60.48% overhead for Multiverse (empty instrumentation), +62% for PEBIL (basic block counting), and 70% for DynInst (basic block counting)". [C, as quoted in the E9Patch paper]
- The current E9Patch README says newer versions "can generate significantly faster binaries, sometimes by a factor of 2x" with `-O2`. [C] https://raw.githubusercontent.com/GJDuck/e9patch/master/README.md

**Windows PE status:**
- The upstream README describes only "x86_64 Linux ELF binaries". [C]
- But the upstream source tree contains `src/e9patch/e9pe.cpp`, `e9pe.h` and `e9loader_pe.cpp`. [C] https://api.github.com/repos/GJDuck/e9patch/contents/src/e9patch
- A fork's README states "NEW (9th Sep 2021): Experimental support for Windows PE binaries has been added." [C] https://github.com/spinpx/e9patch
- Upstream is still maintained (commits in 2026, including "Fix RIP-relative detection"). [C] https://api.github.com/repos/GJDuck/e9patch/commits
- E9Tool can select stores with `mem[i].access` values `{-,r,w,rw}`. Its "call" trampolines are "primarily designed for ease-of-use and not for speed"; plugin trampolines are recommended for speed. [C] https://raw.githubusercontent.com/GJDuck/e9patch/master/doc/e9tool-user-guide.md

**Relevance:**
- E9Patch's *tactics* (punning and eviction) are the right technology for patching arbitrary store sites in a binary whose control flow is unknown. This is the crux of option 2 below.
- Running E9Patch as an *offline whole-binary rewriter* on a game executable means instrumenting every store. Expect a SPEC-like **+50-110%** CPU cost. [S, extrapolated from +64.71%] That is worse than today's fault cost for most titles.
- The runtime can instead **re-implement the tactics in-process at load time** (in memory, never writing a modified file), patching only selected sites. [S]

#### 1.2 Reassembly-based rewriters (Ddisasm/GTIRB, RetroWrite, Egalito, Zipr, Multiverse, McSema/Remill/rev.ng)

These recover a relocatable program, insert *inline* instrumentation, and re-emit the binary. Inlined store barriers are much cheaper per store than trampolines, but the rewrite must be correct for the whole binary.
- **Ddisasm (GrammaTech):** Datalog-based disassembler producing GTIRB, "accurate enough for the resulting assembly code to be reassembled". The README lists PE (Windows) and x86_64. [C] https://raw.githubusercontent.com/GrammaTech/ddisasm/main/README.md
  - The paper reports rewriting "thousands of x64 binaries" more accurately than Ramblr. [R] https://arxiv.org/pdf/1906.03969v3
  - I found no documentation of PE x64 *reassembly* (MASM/ml64 output) or its limits. The gtirb-pprinter README mentions only Windows build dependencies. [C] https://raw.githubusercontent.com/GrammaTech/gtirb-pprinter/master/README.md
  - Treat PE reassembly of a large MSVC/Clang-built game as **unproven**. [S]
- **RetroWrite (HexHive):** x64 requires position-independent, unstripped binaries; C++ is "WIP"; ELF only, no Windows. [C] https://raw.githubusercontent.com/HexHive/retrowrite/master/README.md Not applicable.
- **Egalito (ASPLOS 2020) and Zipr:** Linux ELF rewriters; Egalito requires position-independent ELF. [S, from memory; not re-verified] Not applicable to PE.
- **Multiverse (superset disassembly, NDSS 2018):** heuristic-free, rewrites "Intel CISC binaries". [C] https://github.com/utds3lab/multiverse Overhead about +60% (empty instrumentation) per E9Patch's comparison. [C] Linux/ELF 32-bit-era prototype. [S]
- **PEBIL:** about +62% for basic-block counting (via E9Patch). [C] Linux only. [S]
- **Dyninst:** "Windows 64-bit mode is not yet supported" and "Windows rewriter mode is not yet supported". [C] https://raw.githubusercontent.com/dyninst/dyninst/master/README.md Not usable here.
- **BOLT (LLVM):** "operates on X86-64 and AArch64 ELF binaries". It wants `--emit-relocs`, and has an `-instrument` mode for profiling. [C] https://raw.githubusercontent.com/llvm/llvm-project/main/bolt/README.md ELF only, so not applicable.
- **McSema/Remill (lift to LLVM, recompile):** the README claims 64-bit Windows PE lifting, but the Windows build is "Experimental, may not work", and control-flow recovery needs IDA Pro 7.5+. [C] https://raw.githubusercontent.com/lifting-bits/mcsema/master/README.md The repository is **archived** (last push 2022-04-26). [C] https://api.github.com/repos/lifting-bits/mcsema
  - Remill (the instruction semantics library) remains, but whole-program lift-and-recompile of a AAA game is a research project with no published success on targets that size. [S]
- **rev.ng:** QEMU-TCG-based static lifter to LLVM; Linux ELF focus. [S, not re-verified]

**Static-rewriting overhead if done well (inline barriers) [C/S]:**
- Compiler-level store-only instrumentation is the best case. **AddressSanitizer: "when only writes are instrumented: the average slowdown is 26%"**, versus 73% for reads and writes (SPEC CPU2006). [C] https://usenix.org/system/files/conference/atc12/atc12-final39.pdf
  - ASan's store check is a shadow load, compare and branch, which is heavier than a dirty-bit store.
- **GC write barriers:** Blackburn and Hosking (ISMM 2004) report a generational write barrier average of "less than 2%", worst case "less than 6%". [R] https://openresearch-repository.anu.edu.au/items/ee0cb5c0-34e0-478a-abf5-3c201bd8b65e
  - Those barriers are compiler-inserted and only on *pointer* stores. A barrier on *every* store is much more frequent. [S]
- **LMC (Lightweight Memory Checkpointing, DSN 2015):** the closest academic analogue to "software dirty bits instead of page faults". It is an LLVM pass that hooks every store and keeps a tagmap. [C] https://download.vusec.net/papers/dsn-2015.pdf
  - Instrumentation-only cost on SPEC CPU2006 C programs: **"between 17% and 206%"** (call-based store hook).
  - Its optimisations removed 29-72% of store hooks: redundant, transient and aggregated stores.
  - In the headline server benchmark (checkpoint every request), LMC cost **15.0%** versus **55.5% for mprotect-based** and **88.5% for fork-based** page-granular tracking.
  - **This is the key data point:** at high sync frequency, instrumentation beats page protection by about 3.7x. That frequency resembles per-frame or per-submit sync in a game. [C numbers; S on transfer to games]
  - The paper also treats soft-dirty-bit tracking as a page-granular alternative. [C]

**Verdict on section 1:** whole-binary static rewriting of the title is **high effort and high risk on PE**. There is no mature PE x64 reassembler, MSVC-generated code has jump tables and data in `.text`, and `.pdata`/`.xdata` unwind info must be kept consistent. A whole-binary store-instrumentation cost of +25-65% would also likely exceed today's 10-20 ms/frame unless barriers are inlined *and* pruned. [S]

---

### 2. Hot-patching only the store sites that fault (fault-guided backpatching)

This is the emulator idiom, and the most promising direction.

#### 2.1 Prior art

- **Dolphin (GameCube/Wii JIT) fastmem backpatching [C].** Source: https://raw.githubusercontent.com/dolphin-emu/dolphin/master/Source/Core/Core/PowerPC/Jit64/Jit.cpp
  - JIT code accesses guest memory directly ("fastmem"). If the host faults (MMIO or unmapped memory), `HandleFault` → `BackPatch(ctx)` looks up the faulting host RIP in `m_back_patch_info` (`lower_bound` on the code pointer, then the entry whose `[start, start+len)` contains it).
  - It generates a slow-path trampoline (`trampolines.GenerateTrampoline(entry)`), overwrites the fast access with `JMP(trampoline)`, and pads the remainder with `INT3`.
  - It undoes partially applied side effects (re-byteswaps a source register; subtracts an offset already added to the address register), then sets `ctx->CTX_PC = trampoline` and resumes.
  - Each site faults **at most once**. Comments: "Only instructions that access I/O will get these, and there won't be that many of them in a typical program/game", and "This generates some fairly heavy trampolines, but it doesn't really hurt."
  - Dolphin owns the JIT, so it reserves fixed-length patchable regions. A native title gives no such guarantee, which is why E9Patch-style tactics are needed. [S]
- **Xenia (Xbox 360) MMIO handler [C].** Source: https://raw.githubusercontent.com/xenia-project/xenia/master/src/xenia/cpu/mmio_handler.cc
  - Instead of patching, it **decodes and emulates the faulting x64 instruction in the exception handler** (`TryDecodeLoadStore`: MOVBE, `MOV r/m32` forms, `MOV m32, imm32`), performs the MMIO callback, writes the destination register, and advances RIP. RIP-relative and some rbp forms are "not supported".
  - For *write watches* (GPU cache invalidation) it rechecks protection under a global lock to handle "race condition – another thread clears the watch we just hit", then forwards to `access_violation_callback_`. Comment: "Access violations are pretty rare, so we can do a linear search here."
  - **Lesson:** emulate-in-handler avoids the separate unprotect/re-protect step, but still pays one exception per access. That is fine for rare MMIO and wrong for frequent GPU-buffer stores.
- **Ryujinx (ARMeilleure JIT) software page table [C].** Source: https://git.dawidpotocki.com/mirror/ryujinx/plain/src/ARMeilleure/Instructions/InstEmitMemoryHelper.cs?h=1.1.1365
  - In software-page-table mode, every guest load and store walks a 64-bit PTE whose top bits are tracking flags. Bit 63 gates writes and bit 62 gates reads.
  - Emitted code does `if (pte <= 0) goto slow` for writes (or shifts left 1 first for reads), then masks `0xffffffffffff`. The slow path calls `NativeInterface.SignalMemoryTracking(address, size, write)`.
  - This is precisely an **inline software read/write barrier** used for GPU-cache coherence: a compare and branch per access instead of page faults.
  - Ryujinx's host-mapped modes instead rely on host page protection and signal handlers. The host-tracked manager notes it needs fault-address patching "to emulate 4KB granularity protection on systems with larger page size". [C] https://git.dawidpotocki.com/mirror/ryujinx/plain/src/Ryujinx.Cpu/Jit/MemoryManagerHostTracked.cs?h=1.1.1365
- **yuzu/dynarmic fastmem.**
  - Moving from a software page-table walk (about 10 x64 instructions and two memory latencies) to host-MMU fastmem (about 3+1 instructions, one latency) gave "15-60%" gains in demanding areas. One title's select screen went from 10-20 FPS to 60, attributed to "removal of many exceptions". [C] https://yuzu-mirror.github.io/entry/yuzu-fastmem
  - Windows support needed the 1803 "placeholder" APIs. [C] same URL.
  - This gives the **price of an inline software check per access, about 10 instructions**, as the alternative to MMU tricks. [C]
- **VMware's early binary translator ("adaptive binary translation"; Adams & Agesen, ASPLOS 2006, DOI 10.1145/1168857.1168860).**
  - Guest page-table pages were write-protected ("traces"). Instructions that frequently took trace faults were detected and *retranslated* to emulate the write without faulting.
  - The paper argued that a trace fault costs thousands of cycles while a translated access is cheap.
  - This is the direct ancestor of "patch the store sites that fault". [S: recalled, PDF not reachable in this session]
- **Microsoft Detours and MinHook (trampoline mechanics).**
  - Detours "replaces the first few instructions of the target function with an unconditional jump". The trampoline holds the removed instructions plus a jump back. It copies whole instructions until at least 5 bytes are covered, aborts if the target is shorter, and calls `FlushInstructionCache`. [C] https://github.com/microsoft/Detours/wiki/OverviewInterception
  - `DetourCopyInstruction` adjusts IP-relative operands when relocating. [R] (copy of the Detours header)
  - On x64, an E9 rel32 jump reaches only ±2 GB, so far targets need an `FF 25 [rip+0]` absolute jump, which is 14 bytes with an inline 8-byte address. [R] https://www.codeproject.com/Articles/44326/MinHook-The-Minimalistic-x-x-APIHooking-Libra
  - Raymond Chen documents a real bug class: copying `jmp [rip+X]` without re-basing the RIP-relative operand. [R] https://devblogs.microsoft.com/oldnewthing/20220613-00/?p=106746
  - **Function-entry hooking is easy. Mid-function *store-site* patching is the hard case**, because the following bytes may be a jump target. Detours does not solve that, and E9Patch does. [C/S]
- **int3 patching.** A 1-byte `INT3` always fits, but every execution is another exception, so it is no cheaper than the page fault it replaces. It is only useful as a last-resort fallback or for discovery. [S]
  - MSVC `/hotpatch` guarantees only a 2-byte first instruction at function entry, which is irrelevant for store sites. [S]

#### 2.2 How this would work for the runtime: fault-guided store-site patching with an alias view

The key observation is that the fault handler **already knows the faulting RIP**, as in Dolphin. The proposal: [S, design]

1. **Dual mapping.** Back each GPU-visible title region with a section (pagefile-backed `CreateFileMapping` plus `MapViewOfFile3` into placeholders, as yuzu does). Map it twice:
   - the **title view** at the title's addresses, kept `PAGE_READONLY` permanently (for GPU-written regions, `PAGE_NOACCESS` until synced);
   - a **runtime alias view** at title address + Δ, always read-write.
2. **Discovery.** Any store to the title view faults. The VEH decodes the instruction at RIP with a full x64 decoder (Zydis, as E9Tool uses), and checks the site against a blocklist (self-modifying or punned regions). It then:
   - generates a trampoline: compute the effective address with `lea` into a scratch register; range-check it against the tracked arena; if inside, add Δ, set a dirty bit or byte in a bitmap (per 4 KB page, or finer, such as per 256 B), and perform the store through the alias; if outside, perform the original store;
   - patches the site with E9Patch tactics (B1 → B2 → T1 → T2 → T3), falling back to emulate-in-handler (the Xenia approach) when patching fails.
3. **Steady state.** Patched sites never fault, and *unpatched* sites still fault, so **nothing is missed**: any new store site is discovered on its first execution. There is **no per-frame `VirtualProtect`, no `ResetWriteWatch`, and no TLB shootdowns**. Per-frame cost is a scan-and-clear of a small bitmap.
   - Contrast: with today's approach, pages are opened on first write and must be re-armed every frame. Here the title view is never opened.
4. **Persistence.** Log `(image hash, RVA, decoded form)` for each patched site and pre-apply the set at load on later runs, so warm-up faults vanish. That gives profile-guided static patching without shipping modified binaries. [S]

**Engineering hazards [S unless marked]:**
- **Flags and scratch registers.** The trampoline's range check clobbers RFLAGS. Save and restore with `pushfq`/`popfq` (slow, about 20+ cycles), or use `lahf`/`seto` as DynamoRIO does (Bruening and Zhao describe lahf/seto as "the fastest available method … to preserve the eflags"). [C] https://www.cl.cam.ac.uk/research/srg/netos/vee_2012/papers/p133.pdf
  - Better still, do a flags-liveness scan forward from the site, plus a per-thread TLS spill slot for the scratch register.
  - Avoid the check entirely when the site has only ever stored into the arena: emit "unconditional alias + dirty-mark" and keep a guard so an out-of-arena address is caught. For example, make the alias offset land in a reserved no-access hole for non-arena addresses, so the fault path handles mispredicted sites. [S]
- **Instruction forms to support:**
  - plain `mov`, SSE/AVX stores including `movnt*` non-temporal stores;
  - masked stores (`vmaskmov`, AVX-512 masked forms);
  - `rep movs`/`rep stos` (range = RCX × width; patch to a call that marks the whole range and executes through the alias);
  - `lock` read-modify-write and `xchg`, `cmpxchg16b`, `xsave`/`fxsave`, `push` to a GPU-visible stack (unlikely).
  - Non-temporal stores into write-combined memory stay non-temporal through the alias. [S]
- **Partially executed instructions.** If a fault happens mid-instruction (`rep movs` after some iterations), resume semantics must be right. Windows reports the fault at the instruction with RCX and RSI/RDI already advanced, so re-executing via the trampoline is correct. [S]
- **Unwinding.** Trampolines without `.pdata` coverage will break SEH and C++ exception unwinding if a fault or exception occurs inside them (it will, by design, for out-of-arena guard hits). Register them with `RtlAddFunctionTable` or `RtlInstallFunctionTableCallback`. TinyInst needed a `-generate_unwind` option for the same reason. [C] https://raw.githubusercontent.com/googleprojectzero/TinyInst/master/README.md
- **Concurrency.** Patching code that other threads are executing needs atomic 8-byte aligned writes, or a "write int3 first, then the body, then the first byte" protocol, plus `FlushInstructionCache`. Dolphin patches only its own JIT code. [S]
- **Coverage.** E9Patch shows near-100% patchability *without* control-flow knowledge. [C] At runtime the trampoline region can be placed with ample free space within ±2 GB because the runtime picks the image base. [S]
- **Kernel or shim writes.** Writes made by the runtime's own shims (file I/O into title buffers, API out-parameters) bypass user-mode instrumentation. They must mark dirty explicitly; the runtime controls all imports, so this is tractable. GMAC hit the same problem and solved it by interposing I/O calls (section 4). [C]

**Expected overhead [S]:**
- Per patched-store execution: about 2 well-predicted jumps plus lea, cmp/jcc, a byte store and an add, so roughly **3-8 cycles**. E9Patch's empty A2 trampoline costs +64.71% on SPEC only because *every* heap store took it. [C]
- If a title performs, say, 1-3 M CPU stores per frame into GPU-visible memory (about 16-48 MB at 16 B/store), that is about 3-25 M cycles, or **≈1-7 ms of CPU summed across threads**, *without* per-frame reprotect and TLB-shootdown costs.
- If most bulk traffic goes through memcpy-like routines (section 3), per-store cost collapses to per-call cost.
- Measure: count faults per site with the existing handler for a few frames and multiply by store executions per frame (from PEBS or a sampling counter) to get the number for a specific title.

---

### 3. Recognising and hooking memcpy/memset and streaming-store routines

**Prior art:**
- **GMAC interposes bulk operations [C].** "We use library interposition in GMAC to overload bulk memory operations (i.e. memset() and memcpy()). The overloaded implementations check if the memory affected by bulk memory operations involve shared objects and they use the accelerator-specific calls (e.g. cudaMemset() and cudaMemcpy())", which "avoids unnecessary intermediate copies to system memory and avoids triggering page faults on bulk memory operations". It also overloads I/O calls to work in block-sized chunks because a fault mid-`read()` cannot be restarted. [C] UPC copy of the ADSM paper, https://upcommons.upc.edu/handle/2117/8032
- **PIX's `TrackWrite`** is the same idea pushed to the application: report (resource, range) after CPU writes. [C]
- **RenderDoc and apitrace** wrap API-level Map/Unmap and Flush. They do not hook memcpy; they diff or protect. [C]
- **GFXReconstruct `assisted` mode** trusts `vkFlushMappedMemoryRanges`, an API-visible range report. [C]

**How it applies here [S]:**
- Many GDK titles import the CRT (`vcruntime140*.dll` / `ucrtbase.dll`) dynamically. If so, `memcpy`, `memmove` and `memset` imports already resolve to the runtime's shims. Marking `[dst, dst+n)` dirty there costs **one range check per call**, and the shim can write through the alias view (section 2.2) so the title view never faults.
  - Verify per title by inspecting the import table. Static CRT linkage removes this easy path.
- **Statically linked CRT or engine-private copy routines:**
  1. Signature-match known MSVC/Clang `memcpy` variants (FLIRT-style byte patterns with wildcards).
  2. Better: let section 2's fault profiler find them. A routine whose single site produces most faults, with a `rep movsb` or an unrolled `vmovntdq` loop, is a copy routine. Hook it at function entry Detours-style, reading `rcx/rdx/r8` (Windows x64 ABI: dst, src, n), instead of patching each store inside it.
- **Limits:**
  - Compilers inline small fixed-size `memcpy` as `mov`/`movups` sequences or `rep movsb`, so those sites still need store-site patching.
  - Engine "write into mapped ring buffer" code often writes fields individually (constant buffers, vertex streams), with no memcpy at all.
  - Range hooks are therefore a **large partial** win, not complete coverage. [S]
- **The console API layer is a better hook point than memcpy.** The runtime already shims the title's D3D12.X and memory-allocation imports, so it knows which allocations are GPU-visible from their allocation attributes. Command-list recording calls reveal *when* the GPU will consume which resources. That supports GMAC-style acquire/release: sync dirty blocks of a resource at `ExecuteCommandLists`, not every frame for all memory. [S]

---

### 4. Static and semantic classification of GPU-visible writes; software coherence literature

#### 4.1 GMAC / ADSM (Gelado et al., ASPLOS 2010): directly relevant [C]

Full text read from the UPC repository copy (https://upcommons.upc.edu/handle/2117/8032; DOI 10.1145/1736020.1736059).
- **Model:** *Asymmetric* DSM. The CPU can access accelerator-hosted objects through one shared address space, but not the reverse. All coherence actions therefore run on the CPU, and "page faults [are] triggered only by CPU code".
- **Consistency:** release consistency, with implicit acquire/release at accelerator call (`adsmCall`) and return (`adsmSync`).
- **Batch-update:** "a pure write-invalidate protocol". On a kernel call all shared objects are invalidated or flushed to the GPU; on return all are copied back. There is no fault tracking. It produced slowdowns "up to 65.18X in pns and 18.64X in rpes" versus CUDA.
- **Lazy-update:** detects "CPU modifications to objects in read-only state and any CPU read or write access to objects in invalid state" using `mprotect()` and the POSIX signal handler.
  - Objects start read-only.
  - A write marks the object dirty and opens it.
  - At a kernel call, dirty objects go to the GPU and *all* objects become invalid.
  - After return, nothing is copied until the CPU touches an object; the access faults and the object is fetched. A read leaves it read-only and a write leaves it dirty.
  - Granularity is the **whole data object**.
- **Rolling-update:** "a hybrid write-update/write-invalidate protocol" at **fixed-size block** granularity.
  - Only a fixed number of blocks (the "rolling size") may be dirty. When exceeded, "the oldest block is asynchronously transferred … and the block is marked as read-only".
  - Data thus streams to the GPU *while the CPU is still producing it*, overlapping transfer with compute.
  - The rolling size grows adaptively by 2 blocks per allocation.
  - Reads of invalid data fetch only the containing block.
- **Results:**
  - Lazy and rolling "achieve performance equal to the original CUDA implementation".
  - "the overhead due to signal handling to detect accesses to non-present and read-only memory blocks is negligible, always below 2% of the total execution time" on Parboil.
  - Block-size study: going from 4 KB to 16 KB blocks cuts execution time substantially because "small memory block sizes produce many page faults", and the block lookup is an O(log n) balanced tree. Transfer bandwidth peaks at 32 MB blocks, and **64 KB** showed the best eager-overlap behaviour in the vector-add microbenchmark.
  - Small rolling sizes caused pathologies (tpacf). Conclusion: "it is more beneficial to allow a higher number of blocks in dirty state than providing a large block granularity".
- **Lessons for this runtime [S]:**
  1. GMAC's *protocol* is the right mental model: CPU-only coherence actions, acquire/release at submit and fence, lazy pull on CPU read of GPU-written data, and eager rolling push of CPU-dirty blocks.
  2. GMAC's fault overhead was negligible because Parboil touches shared data rarely from the CPU. A game writes GPU-visible memory constantly, which is why the runtime sees 10-20 ms. **Rolling-update's eager eviction of old dirty blocks is directly applicable:** push and re-protect dirty blocks on a background thread during the frame, instead of all at once at submit, to spread cost and overlap copies.
  3. Use larger tracking blocks (64 KB) for streaming regions and 4 KB for sparse ones, ideally chosen per allocation from observed fault patterns.

#### 4.2 Other heterogeneous-coherence work

- **NVIDIA/UT Austin, "Towards High Performance Paged Memory for GPUs" (HPCA 2016) [C]:** https://www.cs.utexas.edu/~skeckler/pubs/HPCA_2016_Paged_Memory.pdf
  - A software-serviced GPU far-fault costs "as much as 50 microseconds to as little as 20 microseconds".
  - Even at 20 µs, paged GPU memory gave slowdowns "of up to 15× … with an average slowdown of 6×" versus programmer-directed transfers.
  - With 5 µs faults, it was still nearly 2× slower.
  - This is why the runtime should keep coherence actions **batched at submit boundaries** and never per-GPU-access. It also confirms that fault-driven schemes must amortise faults heavily. [C numbers; S application]
- **NVIDIA states that GMAC is not part of the Unified Memory implementation**, with "some significant differences in programming model". [R] http://www.techenablement.com/inside-nvidias-unified-memory-multi-gpu-limitations-and-the-need-for-a-cudamadvise-api-call/
- **CUDA UVM, Heterogeneous System Coherence (Power et al., MICRO 2013), GPUfs, HMM:** these rely on hardware or driver page faults and migration, or region-level hardware coherence, not on CPU-code instrumentation. They offer no instrumentation-based technique the runtime can borrow beyond GMAC's protocol ideas. [S, not re-verified in this session]

#### 4.3 Static classification of stores (pointer provenance)

- No published tool classifies, in an *arbitrary stripped x64 binary*, which stores target memory from a particular allocator. Static points-to analysis on binaries is imprecise, and E9Patch argues that even control-flow recovery "tends to scale poorly" (a 99.9%-accurate analysis drops to "37% per 1000 indirect jumps"). [C] E9Patch paper.
- **Practical substitute: dynamic classification.** The fault profile from section 2 *is* a precise, observed classification of store sites by target region, and the allocation attributes seen by the runtime's allocator shim label the regions. [S]
- LMC's static optimisations (eliding redundant and transient stores, aggregating stores with spatial locality) removed 29-72% of store hooks. A similar local analysis around each patched site could merge consecutive stores in a basic block into one dirty-mark (for example, one mark per 64 B-aligned run). [C numbers; S application]

---

### 5. Full JIT / x64-to-x64 dynamic recompilation to insert barriers

**Frameworks and published overheads:**
- **DynamoRIO.** Windows and Linux on x86-64, binary packages for both. [C] https://github.com/DynamoRIO/dynamorio
  - On SPEC CPU2006 (64-bit Linux), "The average slowdown of the DynamoRIO base system is merely 11% where Pin has a 21% slowdown." [C] Bruening & Zhao, VEE 2012, https://www.cl.cam.ac.uk/research/srg/netos/vee_2012/papers/p133.pdf
  - The same paper catalogues Windows transparency requirements a game would hit: SEH and unwinding, TLS slots, code on the stack, `NtQueryVirtualMemory` lies, `NtGetContextThread` translation, and "applications … that recover from faults as part of normal execution". It also notes DynamoRIO already write-protects code pages to detect self-modifying code. [C]
  - **drmemtrace** (memory tracing): about "50x overhead while tracing" (design note). [C] https://dynamorio.org/page_multi_trace_window.html
  - **Dr. Memory** (shadow every access, Windows and Linux): roughly 10-20x. "A memory checking tool executes about 15-30 new instructions for each instruction executed by the base system… 95% or more of execution time is spent in these added instructions". [C] https://www.burningcutlery.com/derek/docs/drmem-CGO11.pdf
  - Anecdotally, an empty client can show 2× on some workloads. [R] DynamoRIO users group.
- **Intel Pin (and SDE, which is built on Pin).** [C] https://www.cs.columbia.edu/~junfeng/17sp-e6121/papers/pin.pdf
  - Without instrumentation, "around 60% for integer and within 5% for floating point" on SPEC2000 IA32/EM64T.
  - Basic-block counting: 2.5x integer, 1.4x FP after optimisation.
  - "DynamoRIO is 12% faster than Pin without instrumentation."
  - Pin's dcache tool: 32x. [R] https://www.comp.nus.edu.sg/~wongwf/papers/CGO08.pdf
- **Valgrind:** about 5x base; about 20x for a full memory-access profile. [R] (same CGO'08 source). Not on Windows.
- **TinyInst (Project Zero).** Instruments **only selected modules**: it makes their code non-executable, translates on entry, and places translated code within 2 GB so `[rip+x]` can be re-based.
  - Overhead "around 15% without a client and about 20% with the example coverage-collecting client" on an image-decoding target.
  - It requires no self-modifying code and no data below RSP. `-patch_return_addresses` has "quite a large overhead". Windows x64 is supported. [C] https://raw.githubusercontent.com/googleprojectzero/TinyInst/master/README.md
  - Its per-module selectivity does not help when the title is one huge module. [S]
- **QBDI:** Windows x86-64 "mature", but it "doesn't handle signals, multithreading (it doesn't deal with new threads creation) and C++ exception mechanisms". That is disqualifying for a game. [R] https://qbdi.readthedocs.io/en/latest/intro.html
- **Frida Stalker:** copies and instruments blocks, and supports transformers that inline code. Its author reported a synthetic benchmark improving from about 14000x to "~30x" slowdown after optimisation. [R] https://medium.com/@oleavr/anatomy-of-a-code-tracer-b081aadb0df8 , [C design] https://frida.re/docs/stalker/
- **Pin vs probe-based.** The Pin paper notes that probe-based trampolines (Dyninst, Detours-like) "cannot replace an instruction by a trampoline that occupies more bytes than the instruction itself", and that multi-level branches "can incur a significant performance overhead", which motivates JIT-based tools. [C]
  - E9Patch later solved the first problem for static patching. [C]

**Estimate for a game title [S]:**
- An 11-21% base DBI slowdown on SPEC. Games have far more indirect calls (virtual dispatch, job systems) and many threads. Add inlined store barriers (+25-65% by the ASan and E9Patch analogues) and expect **+40-100% CPU** across all threads.
- Engineering effort is very high: a DynamoRIO-class transparency layer for Windows game code, plus interaction with the runtime's own PE loader, shims and fault handlers.
- Not recommended. Fault-guided patching gets most of the benefit with a far smaller translated surface.

---

### 6. Synthesis: what instrumentation buys over the OS approach

| Property | Page-protection / write-watch (today) | Fault-guided store-site patching + alias view |
|---|---|---|
| Per-frame fixed cost | `ResetWriteWatch`/re-protect, TLB shootdowns, one fault per first-touched page per frame | bitmap scan-and-clear only |
| Per-store cost | 0 (after first fault on page) | about 3-8 cycles at patched sites only [S] |
| Granularity | 4 KB page | any (byte ranges; 64-256 B practical) [S] |
| Misses | kernel-mode writes (write-watch catches them; guard faults make syscalls fail [C GFXR]) | shim/kernel writes must be marked explicitly [S] |
| Read tracking (GPU→CPU) | NOACCESS + fault, then open | same discovery; load sites can be patched to check a "stale" bitmap and pull on demand (GMAC lazy) [S] |
| Warm-up | none | first execution of each site faults once; persisted patch lists remove repeat warm-up [S] |

**Read side.** Loads are about 2x as frequent as stores in typical code. ASan's 73% (reads+writes) versus 26% (writes only) shows the cost asymmetry. [C] For CPU reads of GPU-written data, keep GMAC's lazy/rolling *fault-based* pull on first touch per sync epoch; do not instrument loads globally. Patch only load sites that fault repeatedly every frame (readback rings), where a patched load checks a per-block "stale" bit and calls a pull routine. [S]

---

### 7. Ranked instrumentation-based options for this runtime

Ranked by expected benefit ÷ (effort × risk). Overheads are CPU time summed across threads per frame unless noted. All overhead and effort figures are [S] estimates grounded in the cited data.

1. **Shim-level range tracking (CRT `memcpy`/`memmove`/`memset` imports plus console allocation/graphics API shims) with GMAC-style acquire/release at submit.**
   - What: mark destination ranges dirty in import shims, writing through an alias view so those writes never fault; flush dirty blocks at `ExecuteCommandLists` and fences, and pull GPU-written blocks lazily on first CPU read.
   - Expected overhead: about 0.1 µs per call. It removes every fault caused by bulk copies, which may be a large share of the 10-20 ms if titles stream through memcpy.
   - Effort: **low (days to 2 weeks)**. Risk: low.
   - Caveat: only works where the CRT is imported; inline copies are not covered.
   - Basis: GMAC interposition [C], PIX `TrackWrite` [C].
2. **Fault-guided store-site backpatching with a dual-mapped alias view** (section 2.2).
   - Expected overhead: **≈0.5-7 ms/frame**, depending on store volume (3-8 cycles per patched store). It eliminates per-frame reprotect, ResetWriteWatch and TLB shootdowns. Warm-up faults disappear with persisted per-title patch lists.
   - Effort: **medium-high (1.5-3 months)**: x64 decoder (Zydis), trampoline generator with flags/scratch handling, E9Patch tactics B1-T3 (port from E9Patch source, which already has PE code [C]), unwind registration, atomic cross-thread patching, Xenia-style emulate-in-handler fallback [C].
   - Risk: medium (rare instruction forms, self-checking code).
   - Basis: Dolphin backpatch [C], VMware adaptive BT [S], E9Patch coverage ≈100% [C], LMC instrumentation vs mprotect 15.0% vs 55.5% [C].
3. **Function-level hooking of the title's own hot copy/fill routines found by the fault profiler** (statically linked memcpy, engine ring-buffer writers).
   - What: Detours-style 5- or 14-byte entry hooks that read `rcx/rdx/r8` and mark ranges.
   - Expected overhead: about 50-100 cycles per call.
   - Effort: **low-medium (1-3 weeks)** once option 2's profiler exists, or with FLIRT-like signatures.
   - Basis: Detours [C], GMAC [C].
4. **Cheap improvements to the existing OS path, which pair with the options above.**
   - apitrace's sequential-write range widening (log n faults for n sequential pages) [C].
   - GMAC rolling-update: eager background flush and re-protect of the oldest dirty blocks during the frame, with an adaptive rolling size and 64 KB blocks for streaming regions [C].
   - `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` in a single call [C].
   - Expected: could cut the current 10-20 ms by a meaningful fraction [S]. Effort: **low**. Not instrumentation, but it is the fallback that options 1-3 build on.
5. **Offline static rewriting of the whole executable with E9Patch-PE (store sites only, trampolines).**
   - Expected overhead: **+30-110% CPU** if all stores are instrumented (SPEC A2: +64.71%, `-O2` up to about 2x faster [C]). Lower if restricted to an offline-profiled site list, which converges with option 2's persisted lists.
   - Effort: medium. Risk: medium-high, since PE support is "experimental" [C] and it means distributing or caching modified images.
   - Use only as the offline tool that produces option 2's site lists.
6. **Reassembly-based inline instrumentation (Ddisasm/GTIRB → re-emit with inline barriers).**
   - Expected overhead: **+10-30%** if inline and pruned (ASan writes-only 26% [C]; GC barriers <2-6% [R]).
   - Effort: **very high**, and risk is very high: PE x64 reassembly of AAA binaries is unproven [S], with `.pdata`/jump-table/data-in-code correctness at stake. Research-grade.
7. **Lift-to-LLVM and recompile (McSema/Remill/rev.ng).**
   - Expected overhead: unknown, potentially near-native with barriers optimised.
   - Effort: **extreme**. McSema is archived [C] and its Windows build is "experimental" [C]. Not viable.
8. **Full x64→x64 DBI (DynamoRIO/Pin-style, or a custom JIT) of the whole title to insert barriers.**
   - Expected overhead: base 11-21% [C, SPEC] plus barriers, likely **+40-100%** on game code [S]. Memory-tracing clients run about 50x [C].
   - Effort: **very high**, with Windows transparency issues catalogued by Bruening & Zhao [C]. QBDI lacks thread and exception support [R]; TinyInst's selectivity doesn't help with a monolithic title [S].
   - Not recommended except as a diagnostic: run a short session under DynamoRIO to enumerate store sites and feed option 2's lists.

**Bottom line [S].** The best path is a hybrid: (1) shim-level range tracking, (4) cheap OS-path tuning, then (2) fault-guided store-site patching through a dual-mapped alias view, with patch sites persisted per title. Together these attack the 10-20 ms/frame cost where it actually comes from (repeat faults, per-frame re-protection and TLB shootdowns) while keeping the title native, and need no whole-binary rewriter.

---

## Appendix G. Driver and platform avenues for GPU VA == CPU VA (research pass 7)

*Original title: R7 — Driver- and platform-level avenues for "GPU VA == CPU VA" on PC*

Scope: new low-level and platform-specific options for emulating Xbox Series unified memory (GPU VA of a buffer equals its CPU VA) when running an x64 Xbox title on PC. The basics are already known and are not repeated here: no general public D3D12/Vulkan API to choose a GPU VA; VK_EXT_map_memory_placed availability; OpenExistingHeapFromAddress / VK_EXT_external_memory_host for in-place host pages.

Date of research: 2026-12-02. Legend:
- **[C] confirmed**: read in primary source (spec, header, source code, vendor doc).
- **[R] reported**: secondary source (news, blog, mailing-list RFC not merged, wiki summary).
- **[S] speculative**: my inference; needs a prototype to verify.

Research limits: the shared web-search budget ran out partway through. Sections 4 and 5 (APU reporting, Xbox news) rely more on directly fetched pages and less on broad searching, and some items there are marked "not verified". Some sites (theverge.com, ign.com, gitlab.winehq.org behind Anubis, news.xbox.com JSON) refused automated fetches.

---

### 0. Headline findings (read this first)

1. **D3D12 already has a public, retail API for choosing a GPU VA: "Recreate At GPUVA"** (`ID3D12DeviceTools::SetNextAllocationAddress`, `ID3D12Tools1::ReserveGPUVARangesAtCreate`, `D3D12_FEATURE_D3D12_OPTIONS20.RecreateAtTier`). It shipped in the Agility SDK 1.716 preview in Jan 2025 and moved to retail in 1.618 (Sept 2025). It is meant for PIX-style capture/replay tools, but nothing in the spec stops other uses. It covers **heaps and buffers** (not textures), and support depends on the driver: Intel from 32.0.101.6557, NVIDIA "full support", AMD in a developer preview at announcement, Qualcomm planned. Of everything found, this is the most direct Windows route to "GPU VA = a chosen number" (for example, the title's CPU VA). [C] Sources below.
2. **On Linux, every open-source Mesa Vulkan driver picks GPU VAs in user space.** amdgpu `DRM_AMDGPU_GEM_VA.va_address`, nouveau `VM_BIND addr`, xe `VM_BIND`, asahi `VM_BIND addr` all take the address from user space. So a **patched RADV/NVK/ANV** (or a new Mesa extension) can map device memory at the same VA as a `VK_EXT_map_memory_placed` CPU mapping. That gives true GPU VA == CPU VA for VRAM or GTT buffers with no kernel changes. RADV already passes a caller-supplied address through `opaqueCaptureAddress` to `ac_drm_va_range_alloc(... replay_address ...)`, but it always allocates in the **high** VA range (`AMDGPU_VA_RANGE_HIGH`), so a CPU (low-canonical) address is rejected unless that one flag is changed. [C] for the code, [S] for "a one-flag patch works".
3. **Kernel SVM/HMM (GPU reads `malloc` memory at the same VA) exists, but only for compute contexts.** Intel xe `DRM_XE_VM_BIND_FLAG_CPU_ADDR_MIRROR` merged for 6.15 (requires FAULT_MODE + LR_MODE VMs, which forbid syncobj out-fences, so it does not fit graphics or present today). NVIDIA HMM requires CUDA and the open kernel modules. An amdgpu DRM-level SVM (on drm_gpusvm) is at v9, phase 1, "Compute VMs only", XNACK on, Kconfig off by default, and tested on MI300X/MI60. No Vulkan extension for SVM exists or has been publicly proposed. [C]/[R]
4. **WDDM itself allows a UMD to make GPU VA == CPU VA**: "A UMD can decide to keep them the same in both address spaces". D3DKMTReserveGpuVirtualAddress / MapGpuVirtualAddress take a caller-chosen BaseAddress, are exported from gdi32, and are reachable from user mode (WSL's /dev/dxg forwards them as ioctls). Using them *behind* a vendor D3D12 UMD is an unsupported hack. Recreate At GPUVA is the sanctioned version of the same idea. [C] for the docs, [S] for the hack.
5. **Xbox/Microsoft:** the next Xbox ("Project Helix", AMD partnership, "Xbox-PC hybrid") is expected to run both Xbox and Windows games. No public statement describes a console-binary compatibility layer for ordinary Windows PCs. [R]

---

### 1. Linux + Mesa + kernel: can a Vulkan app get GPU VA == CPU VA?

#### 1.1 amdgpu / RADV

**User space owns the GPU VA on amdgpu. [C]**
- `struct drm_amdgpu_gem_va` has `__u64 va_address; /** va address to assign. Must be correctly aligned. */`, plus `offset_in_bo` and `map_size`. The UMD chooses the GPU VA when it maps a BO into its VM. — https://raw.githubusercontent.com/torvalds/linux/master/include/uapi/drm/amdgpu_drm.h
- `drm_amdgpu_info_device` reports `virtual_address_offset` ("Starting virtual address for UMDs"), `virtual_address_max`, `high_va_offset` ("Starting high virtual address for UMDs") and `high_va_max`. These are two user-allocatable windows, low and high. — same header.
- The kernel reserves only small regions: `AMDGPU_VA_RESERVED_BOTTOM (1ULL << 16)` (64 KiB at the bottom), and CSA (2 MiB) + SEQ64 (2 MiB) + TRAP (64 KiB) at the top of the VA space ("Reserve space at top/bottom of address space for kernel use"). — https://raw.githubusercontent.com/torvalds/linux/master/drivers/gpu/drm/amd/amdgpu/amdgpu_vm.h
- [R from memory, not re-fetched] On GFX9+ the GPU VM is 48-bit with a sign-extension hole (0x0000_8000_0000_0000 .. 0xFFFF_8000_0000_0000). The **low window covers the same range as x86-64 Linux user space (below 0x8000_0000_0000)**, so any user CPU VA is a valid GPU VA in the low window. That is how ROCm/KFD gets GPU VA == CPU VA.

**RADV code paths (Mesa main, Fuchsia mirror). [C]**
- `radv_device_memory.c`: if `VkMemoryOpaqueCaptureAddressAllocateInfo.opaqueCaptureAddress` is non-zero, it becomes `replay_address` and goes to `radv_bo_create(..., replay_address, ...)`. `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` sets `RADEON_FLAG_REPLAYABLE`. `VK_MEMORY_MAP_PLACED_BIT_EXT` → `buffer_map(ws, bo, use_fixed_address, fixed_address)`. A host-pointer import calls `radv_bo_from_ptr` (userptr). — https://fuchsia.googlesource.com/third_party/mesa/+/main/src/amd/vulkan/radv_device_memory.c
- `radv_amdgpu_bo.c` (winsys):
  - `va_flags = AMDGPU_VA_RANGE_HIGH | (32BIT ? AMDGPU_VA_RANGE_32_BIT : 0) | (REPLAYABLE ? AMDGPU_VA_RANGE_REPLAYABLE : 0)` followed by `ac_drm_va_range_alloc(ws->dev, amdgpu_gpu_va_range_general, size, virt_alignment, replay_address, &va, &va_handle, va_flags)`. On failure with a replay address set, it returns `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`.
  - userptr import: `ac_drm_create_bo_from_user_mem(ws->dev, pointer, size, ...)` then a VA allocated with `AMDGPU_VA_RANGE_HIGH` and **no** requested address. So an imported host pointer gets a GPU VA different from its CPU VA.
  - CPU map: `mmap(fixed_addr, size, PROT_READ|PROT_WRITE, MAP_SHARED | (use_fixed_addr ? MAP_FIXED : 0), ...)`. This is the map_memory_placed implementation; RADV supports it.
  - — https://fuchsia.googlesource.com/third_party/mesa/+/main/src/amd/vulkan/winsys/amdgpu/radv_amdgpu_bo.c
- libdrm `amdgpu_va_range_alloc(..., base_required, ...)`: if `base_required` is set, the allocator returns only a hole that contains exactly that base, or fails (-EINVAL in newer versions). `AMDGPU_VA_RANGE_REPLAYABLE` changes the search direction. — https://android.googlesource.com/platform/external/libdrm/+/2d533abe/amdgpu/amdgpu_vamgr.c and https://nxr.netbsd.org/xref/xsrc/external/mit/libdrm/dist/amdgpu/amdgpu_vamgr.c?r=02fa736b

**What this means [S]:**
- Stock RADV: an app *can* ask for a specific GPU VA via capture/replay, but only inside the HIGH window (0xFFFF8000_xxxx_xxxx). A CPU address like 0x0000_0200_0000_0000 is outside that window, so the request fails with `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`. Stock RADV cannot do GPU VA == CPU VA.
- Small RADV fork: for allocations flagged with a new private flag (or a new `VK_MESA_placed_device_address`-style pNext), drop `AMDGPU_VA_RANGE_HIGH` and pass the CPU address as `base_required`. Pair it with `VK_EXT_map_memory_placed` at the same address. The result is a BO whose GPU VA and CPU VA are the same number, backed by VRAM (CPU-visible through ReBAR) or GTT. Do the same in `buffer_from_ptr` for userptr imports, so host memory is GPU-visible at its own address. The code changes are tens of lines. Risks: RADV-internal assumptions that VAs are high, such as 32-bit descriptor address tricks; RADV uses a separate 32-bit range for those. The app must also reserve the CPU range (mmap PROT_NONE) so nothing else lands there.
- The physical memory side is already solved on Linux: on APUs, GTT is the same DRAM, and dGPU ReBAR maps VRAM into the CPU.
- Mesa drm MR !348 (Feb 2024, draft) extended the amdgpu CPU map function to take an address and flags "for later use in RADV with VK_EXT_map_memory_placed". The extension is in RADV now, as shown above. — https://gitlab.freedesktop.org/mesa/drm/-/merge_requests/348 [R]

**amdgpu "userptr" BOs [C]:** `DRM_AMDGPU_GEM_USERPTR` (flags READONLY, ANONONLY, VALIDATE, REGISTER). The header itself warns: "This is not a reliable API and you should expect it to fail for any number of reasons". It uses an MMU notifier, so on CPU-side invalidation (fork/COW, migration, munmap) the GPU mapping is revalidated at the next submit. It works for graphics (RADV uses it for VK_EXT_external_memory_host), and user space can bind it at any VA through GEM_VA, including VA == pointer. — amdgpu_drm.h above.

#### 1.2 amdgpu SVM / HMM (KFD and the new DRM path)

- **KFD SVM (ROCm), existing [C/R]:** `kfd_svm.c` manages svm_ranges where GPU VA == CPU VA, migrates between RAM and VRAM through HMM/device-private pages, and uses XNACK retry faults where available. The libhsakmt SVM aperture covers the whole process address space, so an anonymous mmap address handed to KFD becomes the same GPU VA (Chinese-language walkthrough of fmm.c: https://blog.csdn.net/denglin12315/article/details/121630949 [R]). Kernel comments on "system unified address (SUA)" via ATC/IOMMU: https://sources.debian.org/src/linux/6.1.4-1/drivers/gpu/drm/amd/amdkfd/kfd_flat_memory.c [C]. This path is **compute only (KFD queues), not usable by RADV graphics queues**.
- **New amdgpu DRM SVM on drm_gpusvm:**
  - RFC v4 (Honglei Huang, AMD, 29 Apr 2026): adds `DRM_AMDGPU_GEM_SVM` with access modes INACCESSIBLE / IN_PLACE / ALLOW_MIGRATE. XNACK required (returns -EOPNOTSUPP when XNACK is off). Tested only on MI300X (gfx943) and MI60 (gfx906). — https://lwn.net/Articles/1070272/ [R]
  - v9 phase 1 (Huang Rui et al., 4 Aug 2026): render-node ioctl `DRM_IOCTL_AMDGPU_GEM_SVM` (SET_ATTR/GET_ATTR/RESET_ATTR over a CPU VA interval), "**Compute VMs only (amdgpu_vm_make_compute()), matching the KFD SVM use case**", `CONFIG_DRM_AMDGPU_SVM` default off. Phase 2 = XNACK-off, phase 3 = multi-GPU. The only user space named is a ROCm UMD adaptation. — https://lwn.net/Articles/1087111/ [R: posted, not confirmed merged]
  - A separate May 2026 RFC adds XNACK-off support with the xe-userptr invalidate/restore pattern and mentions gfx1100 (W7900, RDNA3) XNACK-on testing. — summarized from the lwn.net / dri-devel search results (https://lwn.net/Articles/1071940/, https://go.mail-archive.com/dri-devel@lists.freedesktop.org/msg595348.html) [R]
- **XNACK on RDNA [R/S]:** `amdgpu.noretry`: "Disable XNACK retry in the SQ by default on GFXv9 hardware … (0 = retry enabled, 1 = retry disabled, -1 auto)" — https://docs.kernel.org/gpu/amdgpu/module-parameters.html [C]. Consumer RDNA ships with retry faults off for graphics. Graphics pipelines (fixed-function units, color/depth, texture units) generally cannot replay faults, so fault-driven SVM is a compute-shader feature even where the hardware supports XNACK. **Conclusion: SVM from RADV graphics is not available and not planned. A compute-only emulation path could in principle use it on Linux.** [S]

#### 1.3 Strix Halo / Phoenix APUs on Linux
- ROCm Ryzen docs: the shared GPU pool defaults to half of system RAM. AMD recommends setting the BIOS dedicated VRAM to the minimum (0.5 GB) and raising the TTM limit through `/sys/module/ttm/parameters/pages_limit` (tool `amd-ttm --set <GB>`). Example: 125.65 GB total RAM → TTM limit 62.82 GB, raised to 100 GB = 26,214,400 pages. — https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/native_linux/install-ryzen.html [C]
- `amdgpu.gttsize` is now "deprecated and will be removed in the future". — https://docs.kernel.org/gpu/amdgpu/module-parameters.html [C]
- **Implication [S]:** on a Linux APU almost all "GPU memory" is GTT, meaning ordinary system pages in the same DRAM. RADV can CPU-map GTT memory as cached (coherent on APUs) or WC. A patched RADV with GPU VA == CPU VA (1.1) on Strix Halo gives close to console-like unified memory at full DRAM bandwidth. This is the best-fit platform overall.

#### 1.4 Intel xe: SVM / system allocator
- **Merged:** drm_gpusvm + xe_svm landed in the 6.15 cycle (last drm-xe-next pull for 6.15, 7 Mar 2025; drm_gpusvm.c ≈2,236 lines, xe_svm.c ≈946 lines). — https://lwn.net/Articles/1011790/, https://docs.kernel.org/6.15/gpu/rfc/gpusvm.html [C]
- **uAPI (current xe_drm.h)** [C] — https://raw.githubusercontent.com/torvalds/linux/master/include/uapi/drm/xe_drm.h :
  - `DRM_XE_VM_BIND_FLAG_CPU_ADDR_MIRROR`: "no mappings are created rather the range is reserved for CPU address mirroring which will be populated on GPU page faults or prefetches. Only valid on VMs with DRM_XE_VM_CREATE_FLAG_FAULT_MODE set."
  - `FAULT_MODE` "Requires also DRM_XE_VM_CREATE_FLAG_LR_MODE".
  - `LR_MODE`: exec submissions "don't allow any of the sync types DRM_XE_SYNC_TYPE_SYNCOBJ, DRM_XE_SYNC_TYPE_TIMELINE_SYNCOBJ, used as out-syncobjs". That rules out the dma-fence/syncobj model that Vulkan WSI, present and cross-process sync use.
  - `cpu_addr_mirror_offset`: "MBZ … (e.g. 1 to 1 mapping between GPU and CPU mappings only supported)". GPU VA == CPU VA is the only supported layout.
- Intended use (Matthew Brost): "bind the entire virtual address space upon program load" with CPU_ADDR_MIRROR; buffers that need explicit GPU mappings go at `mmap(PROT_NONE)` CPU addresses and are bound normally. — https://lists.freedesktop.org/archives/intel-xe/2025-February/067968.html [C]
- Follow-ups: multi-device SVM / dynamic drm_pagemap in Linux 7.0 (Phoronix, 11 Feb 2026 — https://phoronix.com/news/linux-7.0-graphics-drivers [R]). THP for device pages in 7.1 (https://www.linux.org/threads/phoronix-intel-xe-driver-in-linux-7-1-enabling-thp-for-device-pages-as-a-big-svm-win.64360/post-301436 [R]). Compression disabled on SVM VMAs (Jul/Aug 2025 patches — https://lists.freedesktop.org/archives/intel-xe/2025-July/088784.html [C]).
- Fault and dma-fence mixing: the 2024 hw_engine_group series lets dma-fence jobs and faulting long-running jobs share an engine group by preempting the LR job ("If a long running job is executing when a dma fence job is submitted, the long running job is preempted …"). — https://lists.freedesktop.org/archives/intel-xe/2024-July/042461.html [C]. That is time-sharing between VMs; one VM still cannot be both fault-mode and dma-fence.
- **No ANV/Vulkan consumer found** (search found nothing). Intel compute-runtime (Level Zero/OpenCL) is the consumer. [R]
- **Feasibility [S]:** a hybrid is possible, with compute work on a fault-mode xe VM (GPU VA == CPU VA for free) and graphics on a normal VM. Data is still shared through pointers, but the two VMs are separate address spaces, so graphics shaders could not dereference SVM pointers. Not useful for a graphics title unless all VA-dependent shaders are compute. Even then, ANV would need a fork to create a fault-mode VM and give up syncobjs.
- **Better Intel option:** ANV, like RADV, chooses GPU VAs itself under xe VM_BIND (user space picks addresses; the i915 VM_BIND design doc says the same — https://www.kernel.org/doc/html/latest/gpu/rfc/i915_vm_bind.html [C]). A patched ANV can place BOs at GPU VA == CPU VA in a normal (dma-fence) VM. Same approach as 1.1.

#### 1.5 drm_gpusvm common framework
- "GPU SVM … manage shared virtual memory between the CPU and GPU". Ranges are created on GPU fault and destroyed on MMU UNMAP; no range splitting ("invalidate and destroy the entire range"); migration is best effort; "the current user (Xe)". AMD's DRM SVM series is the second prospective user. — https://docs.kernel.org/gpu/rfc/gpusvm.html [C]

#### 1.6 Nouveau / NVK / NVIDIA open modules
- nouveau still exposes the 2019 SVM ioctls `DRM_NOUVEAU_SVM_INIT` (with `unmanaged_addr/unmanaged_size`) and `DRM_NOUVEAU_SVM_BIND` (migrate to VRAM). nouveau VM_BIND takes a user-chosen `addr` ("the address the VA space region or (memory backed) mapping should be mapped to"), and VM_INIT defines only a small kernel-managed region. — https://raw.githubusercontent.com/torvalds/linux/master/include/uapi/drm/nouveau_drm.h [C]
- **NVK therefore chooses GPU VAs itself [C for the uAPI, S for the patch].** A patched NVK could do GPU VA == CPU VA the same way as RADV. The nouveau SVM ioctls exist, but no Mesa graphics user is known (the old Gallium SVM-migrate interface: https://lists.freedesktop.org/archives/mesa-commit/2021-February/113619.html [C]).
- NVIDIA proprietary/open kernel modules + HMM: CUDA 12.2+, r535+ **open** modules, kernel 6.1.24+, Turing+, x86_64; "all application threads (GPU or CPU) can directly access all of the application's system allocated memory"; 4 KB migration granularity. **CUDA only**, nothing for Vulkan. — https://developer.nvidia.com/blog/simplifying-gpu-application-development-with-heterogeneous-memory-management/ [C]. [S] CUDA-Vulkan interop does not carry SVM pointers into Vulkan shaders.

#### 1.7 Asahi (Apple GPU, Linux, true UMA)
- asahi uAPI: `vm_start` defines "the window of valid GPU VAs … Userspace is expected to subdivide VAs out of this window". User space also carves out the kernel range: "Allowing userspace to choose the VA range for the kernel, rather than … can assist in implementing SVM". — https://raw.githubusercontent.com/torvalds/linux/master/include/uapi/drm/asahi_drm.h [C]
- [S] Hardware is UMA and the uAPI was explicitly designed so GPU VA == CPU VA can be arranged. However, the AGX VA window is narrower than 47 bits (not verified), Apple Silicon runs ARM64 (an x64 title would need FEX/box64 translation on top), and Asahi does not support M3+. Interesting as a design precedent, not as a target.

#### 1.8 Khronos / Mesa: any Vulkan SVM extension?
- No registered or publicly proposed Vulkan SVM / unified-memory extension was found. Searches turned up only VK_EXT_map_memory_placed (Turnip MR — https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/28928) and the old Gallium SVM. [R: absence of evidence]
- VK_EXT_map_memory_placed proposal motivation: "emulation environments when the application under emulation is 32-bit" — CPU placement only, no GPU-VA control. — https://docs.vulkan.org/features/latest/features/proposals/VK_EXT_map_memory_placed.html [C]
- `opaqueCaptureAddress`: "If not zero, it **should** be an address retrieved from vkGetDeviceMemoryOpaqueCaptureAddress on an identically created memory allocation … not a strict requirement … it is likely that VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS errors will occur". — https://docs.vulkan.org/refpages/latest/refpages/source/VkMemoryOpaqueCaptureAddressAllocateInfo.html [C]. **Practical note [S]:** on drivers where the opaque capture address *is* the device address (RADV, confirmed above; NVIDIA commonly, not verified), capture/replay acts as a "request this GPU VA" API, limited to whatever VA window the driver allocates from. Worth probing on NVIDIA Windows: allocate with the CAPTURE_REPLAY bit and an arbitrary low-canonical opaque address, then check whether `vkGetBufferDeviceAddress` returns it.

---

### 2. vkd3d-proton / Proton

- **OpenExistingHeapFrom\*** → `D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER` → `VK_EXT_external_memory_host`. heap.c: "OpenExistingHeapFrom* maps to D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, which in turn maps to VK_EXT_external_memory_host"; it errors with "D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER is not supported" when the extension is missing. memory.c `vkd3d_import_host_memory` uses `VkImportMemoryHostPointerInfoEXT` and "D3D12 expects us to forward the host pointer as-is." — https://raw.githubusercontent.com/HansKristian-Work/vkd3d-proton/master/libs/vkd3d/heap.c, https://raw.githubusercontent.com/HansKristian-Work/vkd3d-proton/master/libs/vkd3d/memory.c [C]
- **No use of map_memory_placed, opaqueCaptureAddress or RecreateAt** in heap.c/memory.c. Heap GPU VA = `vkGetBufferDeviceAddress` of a global buffer ("D3D12 does not guarantee BDA alignment beyond 64k"). [C] So vkd3d-proton almost certainly reports `RecreateAtTier = NOT_SUPPORTED` (not directly verified in device.c). [S]
- Wine's own WoW64 Vulkan path prefers VK_EXT_map_memory_placed and falls back to external_memory_host ("when VK_EXT_map_memory_placed is available (which is the case for all recent drivers), this code path is not used"). — https://list.winehq.org/mailman3/hyperkitty/list/wine-gitlab@winehq.org/message/UFD25X5FZYHEWCCEIQ5K7KGJMEAWUDKY [R]
- Memory config: `VKD3D_CONFIG=no_upload_hvv` ("Blocks any attempt to use host-visible VRAM (large/resizable BAR) for the UPLOAD heap") and `force_host_cached`. vkd3d-proton auto-promotes UPLOAD to ReBAR within a budget ("Budgets only apply to PCI-e BAR"). — https://raw.githubusercontent.com/HansKristian-Work/vkd3d-proton/master/README.md [C]
- **What Linux allows that Windows does not [S]:** (a) a VA-placing driver fork (section 1), (b) vkd3d-proton could implement D3D12 RecreateAtGpuva on top of capture/replay BDA, which would hand a D3D12-targeting emulator the same "SetNextAllocationAddress" semantics on Linux, (c) APU GTT sized nearly to all of RAM (1.3). On Strix Halo, DXVK/vkd3d-proton see a UMA device: RADV exposes DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT memory types. Strix Halo-specific vkd3d-proton benchmarks were not found before the search budget ran out.

---

### 3. Windows driver level (WDDM)

#### 3.1 GpuMmu vs IoMmu
- **GpuMmu** (all current dGPUs and most iGPUs): "Each process has separate CPU and GPU virtual address spaces that use distinct page tables." VidMm manages page tables but "doesn't automatically assign GPU virtual addresses to allocations. This responsibility falls on the user-mode driver." The UMD "can decide to either assign a specific GPU virtual address to an allocation, or let VidMm automatically pick". **"In this model, the CPU and GPU virtual addresses assigned to an allocation are independent. A UMD can decide to keep them the same in both address spaces or keep them independent."** — https://learn.microsoft.com/en-us/windows-hardware/drivers/display/gpummu-model [C]
- **IoMmu model** (WDDM 2.0): "each process has a single virtual address space that is shared between the CPU and GPU and managed by the OS memory manager". The GPU sends (VA, PASID) to the IOMMU, which walks the shared CPU page table. KMD opts in with `DXGK_VIDMMCAPS::IoMmuSupported`. The UMD still allocates through VidMm. — https://learn.microsoft.com/en-us/windows-hardware/drivers/display/iommu-model [C]. Which shipping GPUs use the IoMmu model: **not found in public docs**. I'm not aware of a mainstream PC GPU that uses it for D3D12 (all of AMD/NVIDIA/Intel use GpuMmu), and Qualcomm Adreno's model is unconfirmed. [S] The later "IOMMU-based GPU isolation" and "IOMMU DMA remapping" (WDDM 2.x/3.0) features are about physical DMA protection, not SVM. [C, same page's links]

#### 3.2 D3DKMT GPU-VA thunks
- `D3DKMTReserveGpuVirtualAddress`: "reserves an address range in the current process GPU virtual address space … The driver may choose the base GPU virtual address … by specifying a non-NULL value for BaseAddress … If the range intersects with an existing range, the operation will fail." DLL: Gdi32.dll / api-ms-win-dx-d3dkmt-l1-1-*. — https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/nf-d3dkmthk-d3dkmtreservegpuvirtualaddress [C]
- `D3DDDI_RESERVEGPUVIRTUALADDRESS`: `hAdapter`, `BaseAddress` (64 KB aligned), `Min/MaximumAddress`, `Size` (multiple of 64 KB), out `VirtualAddress`. — https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dukmdt/ns-d3dukmdt-d3dddi_reservegpuvirtualaddress [C]
- `D3DDDI_MAPGPUVIRTUALADDRESS`: `hPagingQueue`, optional `BaseAddress` ("If the range … isn't free, it must belong to a range previously obtained by calling pfnReserveGpuVirtualAddressCb or pfnMapGpuVirtualAddressCb"), `hAllocation`, `OffsetInPages`, `SizeInPages`, `Protection`, `DriverProtection` (driver-specific PTE bits), out `PagingFenceValue` (must be waited on before GPU access). — https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dukmdt/ns-d3dukmdt-d3dddi_mapgpuvirtualaddress [C]
- **They are user-mode callable.** The Linux dxgkrnl (WSL/GPU-P) driver forwards LX_DXRESERVEGPUVIRTUALADDRESS / MAPGPUVIRTUALADDRESS ioctls from Linux user space to the host. — https://lkml.iu.edu/hypermail/linux/kernel/2202.0/05076.html [C]
- **Coexisting with a vendor D3D12 UMD [S]:** the GPU VA space is per process (per adapter), so a range the app reserves through D3DKMT is also unavailable to the UMD, and a mapping the app makes is visible to any GPU context of that process. A hack: create a D3D12 heap with `D3D12_HEAP_FLAG_SHARED` → `CreateSharedHandle` → `D3DKMTOpenResourceFromNtHandle` on the app's own D3DKMT device → `D3DKMTMapGpuVirtualAddress` at BaseAddress = CPU VA, with the vendor's `DriverProtection` set to 0 → `D3DKMTMakeResident`. Shaders that receive raw VAs (root CBV/SRV/UAV, BDA-like loads) would then hit that alias. Problems: the vendor UMD's PTE flags (compression, MTYPE, cacheability) are unknown, residency is outside the UMD's tracking, and the UMD may validate VAs. Unsupported and fragile, but it is a fallback where RecreateAt is not exposed.

#### 3.3 Recreate At GPUVA (the sanctioned API) — **top Windows finding**
- Spec: `D3D12_FEATURE_D3D12_OPTIONS20 { BOOL ComputeOnlyWriteWatchSupported; D3D12_RECREATE_AT_TIER RecreateAtTier; }`, TIER_1 = supported.
  - Record: `ID3D12PageableTools::GetAllocation(D3D12_GPU_VIRTUAL_ADDRESS_RANGE*)`.
  - Replay: `ID3D12DeviceTools::SetNextAllocationAddress(UINT64)` — "The assignment is per-thread and is cleared after the object is created."
  - `ID3D12Tools1::ReserveGPUVARangesAtCreate(D3D12_GPU_VIRTUAL_ADDRESS_RANGE*, UINT)` via `ID3D12DeviceFactory::GetConfigurationInterface(CLSID_D3D12Tools)`; ranges "must be reserved immediately after KM device creation and before D3D device initialization."
  - "The expected required address range must be reserved by the application before resource creation."
  - Covers heaps and buffers only; textures are excluded and validated by the debug layer. Placed resources: the heap is created at the VA and HeapOffset must match.
  - DDI: `D3D12DDIARG_CREATERESOURCE_0109.CreateAtVirtualAddress`, `D3D12DDIARG_CREATEDEVICE_0109.pReserveRanges`, gated at DDI 0111. If the driver cannot honour the address it "must return an error code and not fault or trigger a TDR."
  - — https://microsoft.github.io/DirectX-Specs/d3d/RecreateAtGpuva-public.html [C]
- Blog (23 Jan 2025): "mostly intended to be used by tooling developers, such as PIX". Initially developer-mode only. **Update at the top of the post: "now supported in retail as of the 1.618 Agility SDK."** Vendors: Intel driver 32.0.101.6557+; NVIDIA "will fully support"; AMD via a developer-preview driver; Qualcomm "planned". — https://devblogs.microsoft.com/directx/agility-sdk-1-716-0-preview-recreate-at-gpuva/ [C]. 1.618 (25 Sept 2025) "promotes our 1.716 features out of preview". — https://devblogs.microsoft.com/directx/agility-sdk-1-618/ [C]. The GDC 2026 tooling article lists "RecreateAtGpuva" as enabled by default for PIX capture/replay. — https://developer.microsoft.com/en-us/games/articles/2026/03/gdc-2026-directx-bringing-console-level-gpu-tools-to-windows/ [C]
- **How an emulator would use it [S]:**
  1. Reserve the CPU VA layout of the Xbox title with VirtualAlloc2/placeholders.
  2. Create the D3D12 device through ID3D12DeviceFactory after `ReserveGPUVARangesAtCreate(<same ranges>)`, so the UMD keeps its own allocations out of them.
  3. For each title memory region that the GPU uses, call `SetNextAllocationAddress(cpuVA)` and then `CreateHeap` / `CreateCommittedResource(buffer)`. GPU VA == title CPU VA, so every pointer the title writes into GPU-visible data (descriptors, indirect args, constant buffers containing addresses) is valid on the GPU without patching.
  4. CPU coherence options:
     - (a) UPLOAD/GPU_UPLOAD/CUSTOM heaps: the CPU maps through `Map()` at a driver-chosen address, so the title still sees its own CPU copy at cpuVA. Sync with copies or write-watch (`ComputeOnlyWriteWatchSupported` sits in the same OPTIONS20 struct, which hints at the intended capture use).
     - (b) Untested combination: `SetNextAllocationAddress(X)` + `OpenExistingHeapFromFileMapping`/`OpenExistingHeapFromAddress1` on memory mapped at CPU X. If the runtime honours it for opened heaps, that gives true GPU VA == CPU VA over the same physical pages, which is PCIe-bound on a dGPU and native-speed on an APU. The spec does not say whether the OpenExisting path goes through CreateAtVirtualAddress; **test this first.**
  5. Limits to check: whether drivers accept low-canonical addresses (any GPU VA ≤ GPU VA width; AMD/Intel 48-bit and NVIDIA 49-bit+ cover x64's 47-bit user space [S]); textures cannot be placed (buffers only), so texture pointers in title descriptors still need translation; per-driver tier support; whether retail still needs developer mode (the blog says retail supported; DeviceFactory configuration interfaces sometimes require developer mode — **verify**).

#### 3.4 WDDM 3.x items
- **User-mode work submission** (WDDM 3.2, Win11 24H2, "still under development"): doorbells via `D3DKMTCreateDoorbell/ConnectDoorbell/NotifyWorkSubmission`, limited to render-only/compute (present stays on kernel-mode submission). — https://learn.microsoft.com/windows-hardware/drivers/display/user-mode-work-submission [C]
- **Native GPU fences** (WDDM 3.2): GPU-side waits on monitored fences without a CPU round trip. — https://learn.microsoft.com/windows-hardware/drivers/display/native-gpu-fence-objects [C]
- Neither gives app-level VA control. Both are console-like plumbing that only the UMD can use. [S]
- GPU-P / WSL: the guest-side dxgkrnl exposes the full D3DKMT VA API to Linux user space (3.2). It is still the Windows vendor UMD model, so no improvement. [C/S]

#### 3.5 Other DirectX 2025-2026 items checked
- GPU Upload Heaps (retail since 1.613; on UMA "L0 memory", no ReBAR needed; "When UMA is true and CacheCoherentUMA is false, upload heaps are still write-combined", write-back on CacheCoherentUMA). — https://microsoft.github.io/DirectX-Specs/d3d/D3D12GPUUploadHeaps.html, https://devblogs.microsoft.com/directx/preview-agility-sdk-1-710-0/ [C]
- Tight Alignment (1.716 → retail) reduces buffer alignment waste. — https://devblogs.microsoft.com/directx/agility-sdk-1-716-0-preview-tight-alignment/ [C]
- 2026 DirectX blog posts (Dump Files, Partial Graphics Programs, LinAlg/SM 6.10, Advanced Shader Delivery, DirectStorage 1.4, WARP redistributable, Auto SR on ROG Xbox Ally): none covers GPU-VA or unified-memory API changes. — https://devblogs.microsoft.com/directx/2026/ [C]

---

### 4. APU-specific Windows paths

- **D3D12 semantics on UMA [C]:** with UMA, only memory pool L0 exists; "attempting to use [L1] will cause the CreateHeap call to fail". DEFAULT heaps on UMA "map to L0 with no CPU access" and are "still going to be located in SysRAM"; UPLOAD is WC unless CacheCoherentUMA, then WB. — https://therealmjp.github.io/posts/gpu-memory-pool ; D3D12 UMA optimizations (CPU-accessible textures, standard swizzle): https://learn.microsoft.com/en-us/windows/win32/direct3d12/default-texture-mapping
- **Strix Halo [C, Chips and Cheese]:**
  - 256-bit LPDDR5X-8000, "up to 256GB/s shared between all of the components"; "the CPU does not have access to the 32MB of Infinity Cache"; each CCD link is 32 B/cycle read at about 2 GHz FCLK, so about 64 GB/s per CCD read and about 43 GB/s write; 16 cores reach 124 GB/s read and >175 GB/s read-modify-add. — https://chipsandcheese.com/p/amds-chiplet-apu-an-overview-of-strix
  - Zero-copy `CL_MEM_ALLOC_HOST_PTR` buffers "do not use Infinity Cache". Host-memory latency stays unchanged on Strix Halo, while it rises to about 1 µs on an RX 9070. A 256 MB OpenCL fine-grained SVM test showed low latency consistent with zero-copy. CPU accesses look up (but do not fill) Infinity Cache, probably for coherence. Under GPU gaming load, CPU latency rises from about 140 ns to about 200 ns (peaks >300 ns). Tests on Windows. — https://chipsandcheese.com/p/strix-halos-memory-subsystem-tackling
  - [S] Implication: on Strix Halo, host-pointer/OpenExistingHeap memory is nearly free for the GPU (same DRAM), apart from missing Infinity Cache residency. So "GPU reads host pages in place" (already known) is close to full speed on this APU, unlike on a dGPU.
- **D3D12_FEATURE_ARCHITECTURE1 values** reported by Strix Halo, Lunar Lake and Arc iGPUs: **not verified** (search budget exhausted). From general knowledge [S]: AMD and Intel iGPUs report UMA=TRUE, Intel iGPUs report CacheCoherentUMA=TRUE, and AMD APUs historically report CacheCoherentUMA=FALSE. Check with a one-line CheckFeatureSupport on the target machines.
- **AMD Variable Graphics Memory (Windows)**: a BIOS/Adrenalin carveout setting (Strix Halo up to 96 GB dedicated). The carveout shows as "dedicated" VRAM and the rest as shared. Not re-verified this session. [R from general knowledge]
- **NVIDIA N1X / "RTX Spark" Windows-on-Arm, Apple D3DMetal (GPTK/CrossOver)**: not researched (search budget exhausted). [S] Apple M-series is true UMA. D3DMetal translates D3D12 → Metal and Metal has its own GPU addresses (`MTLBuffer.gpuAddress`), so it offers no GPU VA == CPU VA control and is useful only as a performance-model reference.

---

### 5. Xbox-on-PC hints

- **AMD partnership (Xbox Wire, 19 Jun 2025):** "a strategic, multi-year partnership with AMD to co-engineer silicon across a portfolio of devices"; "console, handheld, PC, cloud"; platform "not locked to a single store or tied to one device"; "Windows is the number one platform for gaming". — https://news.xbox.com/en-us/2025/06/19/xbox-amd-next-generation-xbox/ [C]. PC Gamer headline: "… portfolio of next-gen Xbox devices, all with backwards compatibility with existing games". — https://www.pcgamer.com/hardware/handheld-gaming-pcs/microsoft-announces-new-dream-team-partnership-with-amd-on-a-portfolio-of-next-gen-xbox-devices-all-with-backwards-compatibility-with-existing-games/ [R]
- **Project Helix:** codename revealed March 2026; Windows Central calls it an "Xbox-PC hybrid" (https://www.windowscentral.com/gaming/xbox/xboxs-next-console-project-helix-codename-revealed-ceo-asha-sharma-re-affirms-new-xbox-is-on-the-way). Wikipedia summary: "expected to support both Xbox and Windows games"; no release date announced; AMD hinted 2027 (The Verge, 3 Feb 2026 — https://www.theverge.com/news/873490/microsoft-next-gen-xbox-console-2027-date-amd); a June 2026 memo pointed to holiday 2027 (IGN — https://www.ign.com/articles/new-xbox-memo-holiday-2027-project-helix-rumors). — https://en.wikipedia.org/wiki/Xbox [R]
- "Magnus" APU name and specs (large unified GDDR7 pool, chiplets) are leaker-sourced and **not confirmed** by any fetched source. [S/R-unverified]
- **ROG Xbox Ally / Ally X** (released 16 Oct 2025): Windows 11 with "Xbox mode" (full-screen experience, extended to all Win11 PCs in April 2026); runs PC games and PC storefronts. No console-binary compatibility. — https://en.wikipedia.org/wiki/ROG_Xbox_Ally [R]
- Current Xbox OS is Windows-based (Wikipedia). [R] No public statement was found about running Series console builds (GDKX/"scarlett" binaries) on ordinary PCs, or about a Windows "console compatibility layer". xCloud Series X blades are not described publicly in ways that matter here. [R: absence of evidence]
- [S] If Helix is a Windows PC with AMD unified memory that also runs the existing Xbox library, Microsoft must have an internal way to run Series-targeted titles on a Windows-plus-AMD-driver stack. That layer would face this same GPU VA == CPU VA problem and would likely be solved inside the AMD UMD/KMD, perhaps through IoMmu/PASID or a private GPU VA == CPU VA convention. Nothing public confirms this. Watch Helix technical disclosures (Hot Chips 2027, GDC 2027).

---

### 6. Ranked options (platform/driver level)

| # | Option | Platform | GPU VA == CPU VA? | Requirements | Feasibility / risk |
|---|---|---|---|---|---|
| 1 | **D3D12 Recreate At GPUVA** (`ReserveGPUVARangesAtCreate` + `SetNextAllocationAddress`) for heaps/buffers at the title's CPU VA | Windows, D3D12 Agility SDK ≥1.618 | GPU VA chosen = CPU VA number. Physical memory is separate unless combined with OpenExistingHeap (untested) | `RecreateAtTier >= TIER_1` (Intel ≥32.0.101.6557, NVIDIA, AMD per-driver); check developer-mode needs; buffers/heaps only | **High.** Public, retail, documented, error-safe ("must return an error code and not fault"). Prototype now: (1) does it accept low-canonical VAs? (2) does it combine with OpenExistingHeapFromFileMapping? (3) AMD retail driver support? |
| 2 | **Patched Mesa driver (RADV first; NVK/ANV same approach)**: allocate GPU VA = requested CPU VA in the low window + VK_EXT_map_memory_placed at the same address; same for userptr imports | Linux (Proton/native), any amdgpu GPU; best on Strix Halo APU (GTT = DRAM) | **Yes, true identity** for VRAM, GTT and host memory | Ship a custom Mesa build (or upstream a `VK_MESA_*`/`VK_EXT_*` "placed device address" extension); title VA ranges inside [virtual_address_offset, virtual_address_max) | **High technically, medium for distribution.** Tens of lines in radv_amdgpu_bo.c (drop `AMDGPU_VA_RANGE_HIGH`, pass base_required). Upstreaming needs a Khronos/Mesa extension proposal; capture/replay is precedent |
| 3 | **Stock RADV capture/replay** (opaqueCaptureAddress) to pick GPU VA | Linux, RADV | No: only HIGH-window addresses, so a constant offset (0xFFFF8000_0000_0000 + x) instead of identity | None beyond stock | Medium: gives a *fixed linear* GPU = CPU + K mapping. That helps only if the emulator can rewrite pointers with a constant add, which the user says it cannot avoid today |
| 4 | **vkd3d-proton implementing RecreateAtGpuva on capture/replay BDA** (option 1 semantics on Linux) | Linux | Same as #1 / #3 depending on the driver | vkd3d-proton patch; driver must accept addresses | Medium. Natural if the emulator targets D3D12 on both OSes |
| 5 | **D3DKMT side-mapping hack** (shared heap → D3DKMTOpenResourceFromNtHandle → D3DKMTMapGpuVirtualAddress at BaseAddress = CPU VA) | Windows, any WDDM2 GpuMmu GPU | GPU VA aliased at CPU VA number | gdi32 D3DKMT exports; vendor PTE `DriverProtection` unknown; manual residency | Low–medium. Unsupported, vendor-fragile. Use only where #1 is not exposed |
| 6 | **Kernel SVM compute path** (xe CPU_ADDR_MIRROR; amdgpu DRM SVM when merged; KFD/HIP; CUDA HMM) | Linux, compute only | Yes (HMM mirror) | Fault-mode/LR VMs (no syncobj out-fences), XNACK for AMD (MI-class tested), custom ANV/compute runtime | Low for a graphics title: graphics queues cannot use it, and interop is by copy, not by pointer |
| 7 | **IoMmu-model WDDM GPU** (PASID shared page tables) | Windows | Yes by design | A GPU/KMD with `IoMmuSupported`. None identified among mainstream PC GPUs | Very low: no known hardware target |
| 8 | **Wait for Microsoft (Helix/Xbox-PC)** | Windows on future AMD hardware | Unknown | Microsoft first-party only | Speculative; no public compat-layer statement |

**Recommended next steps:**
- (a) Write a 100-line D3D12 probe on Intel, NVIDIA and AMD: query OPTIONS20, reserve [0x0000_0100_0000_0000, +4 GiB), create a buffer and heap at an exact low address, and check `GetGPUVirtualAddress()`. Then try the same with `OpenExistingHeapFromFileMapping`.
- (b) Prototype the RADV patch on Strix Halo/Linux: low-window `base_required` + placed map. Measure CPU and GPU bandwidth on GTT with WB vs WC mappings.
- (c) Probe Vulkan capture/replay on NVIDIA Windows with an arbitrary opaque address, to see whether NVIDIA treats it as a raw GPU VA.

---

## Appendix H. GPU-side uploads and read-backs (research pass 8)

*Original title: R8: Making GPU-side sync cheaper: uploading CPU-dirty bytes and reading back GPU-written bytes*

Target setup: an Xbox Series title running on Windows with a discrete GPU (RTX 5070 Ti, PCIe 5.0 x16, ReBAR). The runtime keeps GPU-side copies of title memory. Each frame:
- (a) it uploads about 50 MB of CPU-dirty data, spread over thousands of small runs;
- (b) it hashes 64 KiB and 4 KiB pieces on the GPU, then reads back about 13.5 MB in about 360 pieces. Step (b) costs about 9 ms per frame on a relay thread.

Basic D3D12 heap types, GPU upload heaps and write watch are not re-researched here (per the brief).

**Evidence tags:**
- **[confirmed]**: the cited source states it directly, or I read the source code.
- **[reported]**: a secondary or forum source, a different API (e.g. CUDA), or different hardware.
- **[speculative]**: my own inference or arithmetic.

**Method note (honest scope):** the session's shared web-search budget ran out after 8 searches. All later work used direct page fetches (about 45 pages, papers and source files). PDFs were text-extracted locally. Some topics are thinner than intended because of this:
- PCIe 5.0 measured numbers on a 50-series card;
- per-submit µs on WDDM;
- GMAC full text;
- GDC/SIGGRAPH PC-port readback talks.

Where a figure could not be found, I say so and give an estimate tagged [speculative].

---

### 0. First-order arithmetic: where the 9 ms probably is not

- **PCIe 5.0 x16 peak:** 63.0 GB/s per direction (PCIe 4.0: 31.5; PCIe 3.0: 15.75) [confirmed] https://en.wikipedia.org/wiki/PCI_Express
- **RTX 5070 Ti:** 896 GB/s GDDR7, 256-bit, 28 Gbps, 70 SMs, 43.9 FP32 TFLOPS, PCIe 5.0 x16 [confirmed] https://en.wikipedia.org/wiki/GeForce_RTX_50_series ; PCIe Gen 5 and 16 GB GDDR7 / 256-bit are also on https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/
- **Achievable share of peak:** the measured copy-engine figures below are 79-83% of link peak (12.5 of 15.75 GB/s on Gen3 per MJP; about 26 of 31.5 GB/s in the nvbandwidth sample output, platform unstated). I could not find a published measured PCIe 5.0 host-to-device number for a 50-series card (search budget). Assuming the same 80-85% gives roughly 50-53 GB/s [speculative].
- **(b) transfer time:** 13.5 MB at about 50 GB/s is about 0.27 ms. Even at a Gen4-class 26 GB/s it is about 0.52 ms [speculative arithmetic]. **So, of the 9 ms in (b), at most about 0.5 ms is wire time.** The rest has to be one or more of:
  - waiting on fences (GPU latency plus OS wake-up);
  - the hash pass itself;
  - per-piece command or record overhead;
  - the CPU memcpy from the readback heap into title memory;
  - compare work on the CPU.
  
  This is the main finding: (b) should be attacked through latency and pipelining, and through how much work the GPU has to scan, not through PCIe bandwidth.
- **(a) transfer time:** 50 MB at about 50 GB/s is about 1.0 ms of DMA. On top of that, (a) has a CPU cost: memcpy into an upload buffer at about 15.5 GB/s per core (MJP measured on a 5900X, below) is about 3.2 ms of one core, plus per-run recording [speculative arithmetic, using MJP's measured CPU write rate].

---

### 1. PCIe transfer engineering

#### 1.1 Copy engine vs compute/graphics engine copies: latency and size crossover

The best public low-level data is a 2026 paper that reverse-engineered NVIDIA driver command streams. It used an A40 (Ampere) on PCIe Gen4 x16, with CUDA 11.8 and 13.0. Source: https://arxiv.org/html/2604.26889 [confirmed for that platform; reported for D3D12/RTX 50]
- **Two DMA paths.** The driver uses an "inline DMA" on the compute engine below 24 KiB, and the dedicated copy engine from 24 KiB up.
- **Startup latency:** about 24 ns on the compute engine versus about 500 ns on the copy engine.
- **Saturation:** the compute-engine path saturates at about 17.5 GiB/s at 8 KiB. The copy engine saturates at about 22 GiB/s around 1 MiB. The compute-engine path refused transfers above 31 KiB.
- **Raw copy-engine time by size:**

  | Size | Raw time |
  |---|---|
  | 32 KiB | 1.90 µs |
  | 128 KiB | 5.95 µs |
  | 512 KiB | 22.06 µs |
  | 2 MiB | 87.11 µs |
  | 8 MiB | 346.9 µs |
  | 32 MiB | 1385 µs |

  Below about 128 KiB, fixed overhead dominates.
- **Profiler time vs raw engine time.** What Nsight reports as the copy time is much larger than the raw engine time for small copies. Compute engine: about 468 ns reported versus 24 ns raw at 8 B, and 1.92 µs versus 0.45 µs at 8 KiB. Copy engine at 32 KiB: 3.78 µs versus 1.90 µs.
- **Implication for (a)** [speculative]: if thousands of runs are each issued as a separate copy-engine copy of about 1-30 KiB, the engine spends about 0.5-2 µs per region before bandwidth matters. 5,000 regions × about 1 µs is about 5 ms of engine time, which is more than the about 1 ms of payload time. Whether consecutive CopyBufferRegion calls pipeline on the RTX copy engine (overlapping each other's startup) is not documented for D3D12. NVK, the open driver, marks consecutive buffer copies `DATA_TRANSFER_TYPE_PIPELINED` (see 1.3), which suggests the hardware can overlap some of it.
- **Break-even gap for merging runs** [speculative]: per-command overhead × bandwidth = 0.5 µs × 50 GB/s ≈ 25 KB. Two dirty runs separated by a clean gap of less than about 16-32 KiB are cheaper to send as one region that includes the clean bytes, because uploading clean bytes is harmless. Xenia applies the same reasoning: its invalidation callback says it's "a lot cheaper to upload some excess data than to catch" access violations [confirmed] https://github.com/xenia-project/xenia/blob/master/src/xenia/gpu/shared_memory.cc

CUDA forum reports (NVIDIA engineer "Greg") [reported]:
- "Consumer graphics card historically only enable 1 copy engine."
- "A single copy engine cannot simultaneously support H2D and D2H."
- Small host-to-device copies generally don't use the copy engine (inline front-end copy instead).
- With pinned memory, "a copy kernel is an efficient way to get parallel copies."

Sources: https://forums.developer.nvidia.com/t/about-async-copy-engines/346710 ; https://forums.developer.nvidia.com/t/three-concurrent-cudamemcpyasync-htod-calls-still-serialized-on-h100-h20-even-when-asyncenginecount-3/365145 (also: "Copy engines are designed to saturate PCIe/C2C", and engines are assigned per direction). Another CUDA thread reports about 1.125 µs per-transfer overhead on Gen3 x16 and says peak throughput "often" needs transfers of 4 MB or more [reported, via the search summary of https://forums.developer.nvidia.com/t/the-change-of-speed-when-copying-data-between-host-and-device/176003].

**Relevance:** on GeForce, (a) uploads and (b) readbacks may share or contend for a single copy engine. MJP saw two Vulkan transfer queues on NVIDIA and AMD dedicated cards (1.4). Whether those are distinct hardware engines on a 5070 Ti is unverified [speculative].

#### 1.2 Vendor guidance on queues

**NVIDIA "Advanced API Performance: Async Copy"** [confirmed] https://developer.nvidia.com/blog/advanced-api-performance-async-copy
- Async copy runs on the dedicated copy engine, which is "generally built to saturate PCIE bandwidth".
- Don't put work on the copy queue whose result is needed right away. It runs serially with graphics and adds engine-switch overhead.
- Don't move local VRAM-to-VRAM copies to the copy queue.
- If fence sync is too complex, convert the copy to async compute instead.
- Ranking: full parallelism (async copy) > async compute > serial > a "negative scaling" case.

**AMD GDC 2016 "D3D12 Right On Queue"** [confirmed, text extracted from the PDF] https://gpuopen.com/download/GDC_2016_D3D12_Right_On_Queue_final.pdf
- The copy queue is "Optimized for PCIe transfers" and "Does not steal shader resources". Use the compute queue for local/local copies.
- "Keep number of fences/frame in single digit range"; "Each signal stalls the frontend and flushes the pipeline".

**AMD RDNA performance guide** [confirmed] https://gpuopen.com/learn/rdna-performance-guide/
- Copy queues "map to special DMA engines" and are "marginally faster than the other queues" for PCIe transfers.
- Use compute or graphics queues for copies only when local-to-local and "the result is needed immediately or the queue is otherwise idle."
- Consider reading upload memory directly with no copy if "each byte is accessed at most once by the GPU with a high degree of spatial locality."
- With ReBAR, the whole of VRAM is CPU-writable and "perform[s] well when good access pattern is used."

**AMD "Concurrent execution / async queues"** [confirmed] https://gpuopen.com/learn/concurrent-execution-asynchronous-queues/
- A shipped game gained nothing from a copy queue until the uploaded data was double-buffered. After that, the upload ran during the previous frame and saved "almost 10% of the total frame time".
- System-memory traffic from graphics or compute queues slows DMA queues, and the reverse is also true.

**AMD SDMA command cost** [confirmed from Mesa RADV source] https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/amd/vulkan/radv_sdma.c
- A buffer copy on SDMA is a loop of `ac_emit_sdma_copy_linear` packets. Each reserves 8 dwords (32 bytes) of command space.
- Per-region command bytes are therefore tiny (5,000 regions ≈ 160 KB). The per-region cost is engine latency and CPU recording, not command-buffer size [speculative inference].
- The kernel docs describe SDMA as "a multi-purpose DMA engine" that the kernel also uses "for paging and GPU page table updates" [confirmed] https://docs.kernel.org/gpu/amdgpu/driver-core.html. Count per ASIC is not stated there.

#### 1.3 Per-region overhead of CopyBufferRegion / vkCmdCopyBuffer with many regions

- **The specs** say nothing about per-region cost. Vulkan only requires that the source and destination unions not overlap [confirmed] https://docs.vulkan.org/spec/latest/chapters/copies.html
- **NVK (Mesa NVIDIA driver):** each copy rectangle is a push of up to 31 dwords (`nvk_cmd_buffer_push(cmd, 31)`). Consecutive copies use `NV90B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_PIPELINED`, and a copy that must wait uses `NON_PIPELINED` [confirmed from source] https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/nouveau/vulkan/nvk_cmd_copy.c. So the NVIDIA copy engine (class 90B5) can pipeline back-to-back independent copies. Per region you pay about 124 bytes of pushbuffer plus a launch. NVIDIA's proprietary D3D12 driver is closed, so it is unknown whether it does the same [speculative].
- **Mesa v3dv (Broadcom):** batching many region copies into fewer jobs cut CPU recording from about 3.0 s to 0.16 s in one test [reported, search summary of the Mesa v3dv source] https://gitlab.freedesktop.org/mesa/mesa/-/blob/ca44b3edd7fa3d507170fffab2e922e104f97d75/src/broadcom/vulkan/v3dv_meta_copy.c. This shows that CPU recording cost per region is real and driver-specific.
- **GPU-sourced region lists:** `VK_KHR_copy_memory_indirect` (`vkCmdCopyMemoryIndirectKHR`) reads the copy count and a strided array of {src, dst, size} commands from GPU memory, on queues listed in `supportedQueues` (transfer included where supported) [confirmed] https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdCopyMemoryIndirectKHR.html.
  - This lets a GPU-generated dirty list drive the readback copy with no CPU round trip.
  - D3D12 has no indirect copy. The D3D12 equivalent is an ExecuteIndirect compute dispatch that gathers [speculative].
- **WriteBufferImmediate** writes N 32-bit values into a COPY_DEST buffer straight from the command stream [confirmed] https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist2-writebufferimmediate. It could carry tiny dirty runs (≤ a few dwords) without staging, but it is only efficient for very few dwords [speculative].

#### 1.4 Measured D3D12 copy-queue behaviour (MJP, "GPU Memory Pools in D3D12")

Source [confirmed for an RTX 2080, PCIe 3.0, Ryzen 9 5900X, DDR4-3600]: https://therealmjp.github.io/posts/gpu-memory-pool/

- **CPU writes (single core, 16 MB):** about 15.5 GB/s to system RAM, about 11.6 GB/s to CPU-visible VRAM via NVAPI.
- **GPU reads of an upload heap (system RAM) vs VRAM:**
  - 64 MB contiguous: about 32× slower.
  - Non-coalesced reads: 3-4× slower again.
  - Working sets of 5 MB and up flatten at about 12.5 GB/s, close to the Gen3 link rate.
  - Below the L2 size (4 MB), system RAM is about 10× slower than VRAM. At 64 KB the gap is almost zero because of caching.
- **Copy queue vs direct queue:** a 16 MB per-frame upload on a COPY queue instead of DIRECT made the frame about 1.2 ms shorter.
- **Contention:** sharing PCIe with background streaming roughly doubled a critical 16 MB upload (1.2 to 2.43 ms). A second COPY queue let the critical upload go first. This works on NVIDIA and AMD dedicated cards, which expose two transfer queues in Vulkan.

**Implication** [speculative]: (a) and (b) contend for the same link and possibly the same engine. Upload and readback are opposite directions, so PCIe itself is full-duplex. However, on GeForce one copy engine cannot do H2D and D2H at once (1.1). That argues for doing readback with shader writes or compute instead of the copy engine (2.3), so the two directions really overlap.

#### 1.5 Compute-shader scatter/gather uploads (engine practice)

- **Unreal FScatterUploadBuffer / FRDGScatterUploadBuffer / FRDGAsyncScatterUploadBuffer / FRDGScatterUploadBuilder** (RenderCore, UnifiedBuffer.h/.cpp) [confirmed API existence] https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/RenderCore/FScatterUploadBuffer ; https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/RenderCore/FRDGScatterUploadBuilder
  - The CPU packs (destination index, payload) pairs into an upload byte-address buffer, and one compute dispatch scatters them into the GPU buffer. It is used for GPUScene primitive and instance data.
  - `InitPreSized` lets producers fill scatter slots in parallel. The builder's `AddPass` has a bulk-copy path for pre-existing destination indices.
  - A forum user reports the shader permutation is picked by upload block size (`EByteBufferStructuredSize::Uint8`) [reported] https://forums.unrealengine.com/t/how-to-properly-use-of-frdgasyncscatteruploadbuffer/2690797
- **Unity Entities Graphics SparseUploader:** jobs append operations into a ThreadedSparseUploader, and `EndAndCommit` submits them "as a series of compute shader dispatches". The default upload chunk is 16 MiB [confirmed] https://docs.unity3d.com/Packages/com.unity.entities.graphics@1.2/api/Unity.Rendering.SparseUploader.html
- **Wicked Engine:** uses a separate D3D12 COPY queue on PC for background uploads ("Xbox only has 1 copy queue"). Staging buffers are rounded to a power of two with a 64 KiB minimum and pooled. Non-blocking submits make every other queue `Wait` on the copy fence (GPU-side wait, no CPU stall) [confirmed from source] https://raw.githubusercontent.com/turanszkij/WickedEngine/master/WickedEngine/wiGraphicsDevice_DX12.cpp
- **Not found (search budget):** Sebastian Aaltonen's, The Forge's and id Tech's upload rings. Treat these as unverified.

**Gather vs CopyBufferRegion for (a)** [speculative, grounded in 1.1 and 1.4]:
- A single gather dispatch has one launch cost, about 2-5 µs.
- Its throughput depends on SM reads of system memory over PCIe. Those reach about 80% of the link with coalesced, 128-byte-aligned reads (EMOGI, 2.6, and MJP's 12.5 GB/s on Gen3).
- The dispatch runs on graphics or async compute, competes for SMs (2-3% of a 70-SM GPU for about 1 ms), and does not overlap with the copy engine.
- Use the gather when region count is high (thousands of regions under about 32 KiB). Use CopyBufferRegion on the COPY queue for large runs (≥ 64 KiB). A hybrid split at about 32-64 KiB is reasonable.

#### 1.6 GPU reading host memory directly vs DMA copy

**PCIe DMA-read latency** (host memory, server Xeon, from an FPGA) [confirmed for that platform]: median about 547 ns, minimum 520 ns, 99.9% inside an 80 ns band. Another system had a 1213 ns median and a 5.7 µs 99th percentile. An IOMMU TLB miss adds about 330 ns. Source: Neugebauer et al., SIGCOMM'18 https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf (text extracted)
- PCIe reads are non-posted (MRd + CplD TLPs) and cost bandwidth both ways. Writes are posted.
- About 24 B of framing/DLL/TLP header per memory-write TLP.
- Typical MPS (max payload) is 256-512 B; typical MRRS (max read request) is 512 B.

**EMOGI (VLDB'21, GPU zero-copy reads of host memory)** [confirmed for a V100-class GPU, Gen3/Gen4] https://arxiv.org/pdf/2006.06890 (text extracted)
- The GPU issues 32-128 B PCIe reads.
- GPU-to-host round trip about 1.0-1.6 µs. With 256 outstanding tags, pure 32-byte requests cap at 32 B / (1.0 µs / 256) = 7.63 GB/s, or 4.77 GB/s at 1.6 µs. 32-byte requests also waste at least 36% on headers.
- Aligning warps to 128 B lets requests merge into 128-byte reads and gets near link rate: cudaMemcpy peak about 12.3 GB/s Gen3, about 24 GB/s Gen4.
- Average 2.92× faster than optimized UVM [abstract] https://arxiv.org/abs/2006.06890

**Implication** [speculative]: any compute gather or scatter that touches system memory must use 128-byte-aligned, warp-contiguous accesses, or it will run at a fraction of PCIe speed.

**Importing title memory directly, with no CPU memcpy into staging:**
- D3D12: `ID3D12Device3::OpenExistingHeapFromAddress` creates a heap "in system memory" that "permits CPU access" and "wraps the entire VirtualAlloc region". It can back placed and reserved resources. Docs call it "special-purpose diagnostic" [confirmed] https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device3-openexistingheapfromaddress
- Vulkan: `VK_EXT_external_memory_host` imports a host pointer as VkDeviceMemory. Pointer and size must be multiples of `minImportedHostPointerAlignment` [confirmed] https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_external_memory_host.html
- With either, the copy engine can DMA straight from title pages into the VRAM shadow. This removes the about 3.2 ms per 50 MB CPU memcpy into an upload ring [speculative]. On the console the GPU reads unified memory at execution time anyway, so DMAing from live title pages is arguably more faithful than a snapshot [speculative].
- Caveats [speculative]:
  - write-watch must be reset before the copy is recorded, so writes that race the DMA are re-detected next frame;
  - the region must be one VirtualAlloc allocation;
  - wrapping 10+ GB of guest RAM as a heap may hit residency or budget limits;
  - per-heap GPU VA mapping cost.

#### 1.7 CUDA UVM numbers as a proxy for fault-driven migration

From https://developer.nvidia.com/blog/maximizing-unified-memory-performance-cuda/ [confirmed, Pascal-era PCIe Gen3]:
- On-demand fault migration: 5.4 GB/s, versus 10.9 GB/s for prefetch and 11.4 GB/s for memcpy.
- 64 MB test: 88 fault groups took 5.98 ms in total, about 68 µs per group (my division).
- Minimum migration size is 64 KB.

**Relevance:** fault-driven lazy fetch costs tens of µs per event, so it must be batched or predicted (section 4).

---

### 2. Getting GPU-written data back to the CPU

#### 2.1 Heap and coherence semantics

- **READBACK heap:** "CPU cache behavior is write-back, which is conducive for multiple sub-cache-line CPU reads" [confirmed] https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_type
- **`Map`** "invalidates the CPU cache, when necessary, so that CPU reads to this address reflect any modifications made by the GPU." Pointers to WRITE_COMBINE memory have weaker ordering than WRITE_BACK. Shared memory does not have CPU-level atomics "due to PCIe limitations". "Use fences" [confirmed] https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12resource-map
- **`D3D12_CPU_PAGE_PROPERTY_WRITE_BACK` / `WRITE_COMBINE`:** enum documented only, no coherence text [confirmed] https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_cpu_page_property
- **Snooping** [speculative but standard x86 behaviour]: on x86 the root complex snoops PCIe device writes to write-back system memory, unless the No-Snoop TLP attribute is set. That is why READBACK can be write-back without explicit CPU cache flushes. A CUSTOM heap with `WRITE_BACK` + `L0` on a discrete adapter is the READBACK pool with UAV allowed. A compute shader can write into it directly over PCIe as posted writes.
- **Vulkan side:** HOST_CACHED memory "suits GPU writes with CPU reads", and without HOST_CACHED, host-visible memory is effectively write-combined [confirmed] https://asawicki.info/news_1740_vulkan_memory_types_on_pc_and_how_to_use_them ; zeux: HOST_CACHED is "more appropriate" for readback [confirmed] https://zeux.io/2020/02/27/writing-an-efficient-vulkan-renderer/
- **Bandwidth for GPU-to-host writes:** nvbandwidth's sample output shows CE device-to-host and host-to-device near 26 GB/s per GPU (platform unstated) [confirmed as sample output] https://github.com/NVIDIA/nvbandwidth. I found no published measurement of SM (shader) writes to write-back host memory on RTX 50 [gap].
  - Because writes are posted, SM stores to host memory should stream near link rate if they are 128 B-aligned and full-line [speculative, by analogy to EMOGI reads].
  - Partial-line writes into write-back memory force the root complex into read-modify-write merges and should be avoided [speculative].

#### 2.2 What the CPU readback costs once data lands

- MJP: cached system RAM reads are about 60× faster than uncached. Uncached reads of 16 MB took about 4 ms, and reading CPU-visible VRAM took 26.7 ms [confirmed] https://therealmjp.github.io/posts/gpu-memory-pool/
- **So:** never let the CPU read ReBAR or VRAM directly for (b). Always land readback in write-back system memory.
- Copying 13.5 MB from a write-back readback buffer into title memory costs about 1 ms of one core at about 15 GB/s [speculative arithmetic].
- **Better:** have the GPU write directly into the *title's own* pages, imported as in 1.6. The heap from OpenExistingHeapFromAddress is CPU-accessible system memory, so a UAV over it could let the compute shader store changed bytes straight into guest RAM, with no CPU copy at all [speculative; needs testing for UAV support on that heap, and against the title racing the writes].

#### 2.3 GPU-side change detection, compaction and dirty lists

**Wave-level stream compaction** (official DXC wiki) [confirmed] https://github.com/Microsoft/DirectXShaderCompiler/wiki/Wave-Intrinsics
- `WaveActiveCountBits` gives the per-wave total and `WavePrefixCountBits` the per-lane slot. The first lane does one `InterlockedAdd` and broadcasts it with `WaveReadFirstLane`: "we only issue one atomic for the entire wave, which reduces contention".
- `WavePrefixSum` covers lanes that append more than one item.

**Global scan:** single-pass decoupled look-back scan (CUB). Throughput "approaches that of copy operations" with about 2n data movement, and it supports in-place compaction [confirmed] https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back

**Recommended GPU pipeline for (b)** [speculative design]:
1. **Detect.** A compute pass walks candidate ranges and produces a per-block "changed" bit, with blocks of 128-256 B rather than 4 KiB/64 KiB pieces.
2. **Compact.** Wave intrinsics plus one atomic per wave append (block index) entries to a list, and also write the block payloads into a packed staging buffer. The order does not matter, because the CPU applies by index.
3. **Write the result to the CPU.** Either the compaction pass writes the payload straight into a write-back L0 buffer (CUSTOM heap UAV), with no separate copy, or a single CopyBufferRegion of the packed buffer runs on the copy queue.
4. **Read the count.** The CPU reads a header {count, bytes} and applies only those blocks.

Compared with today's 360 pieces totalling 13.5 MB (average 37.5 KB per piece), 256-byte granularity sends only the bytes that actually changed. Gains depend on how sparse GPU writes are within a 4 KiB page. Shader-written data such as render targets is typically dense, while memexport-style scattered writes are sparse. Expect anywhere from no reduction to about 10× [speculative].

**Xenia Canary memexport readback** [confirmed from source] https://raw.githubusercontent.com/xenia-canary/xenia-canary/canary_experimental/src/xenia/gpu/d3d12/d3d12_command_processor.cc
- Before the draw, it snapshots the export ranges into the first half of a readback buffer and copies the result into the second half after the draw.
- The CPU then compares byte by byte and writes back only differing bytes. The comment explains why: "Copying the whole range back would overwrite anything the CPU wrote there while the draw was in flight, since the ranges are usually much larger than what gets exported."
- **This is the correctness problem the runtime also has.** Write-back must be at the granularity of the GPU's actual writes, or it clobbers concurrent CPU writes. Fine-grained GPU-side diffing (or write tracking, 3.3) solves the volume problem and this correctness problem together.

#### 2.4 How engines treat readback latency (console vs PC)

- **Unreal:** hardware occlusion query visibility "is read back one frame later", which causes popping. Round-robin occlusion adds "an added frame of latency" [confirmed] https://dev.epicgames.com/documentation/en-us/unreal-engine/visibility-and-occlusion-culling-in-unreal-engine
- **Xenia Canary `readback_resolve`:** the fast mode keeps two readback buffers per resolve key and swaps them each frame ("Swap all readback buffers for delayed sync (one frame behind)"). The fast mode returns last frame's data with no wait. Modes other than fast call `AwaitAllQueueOperationsCompletion()` ("Wait for GPU to finish (accurate but slow)"). On a cache miss it falls back to a synchronous wait [confirmed from source, same URL as 2.3].
- **Dolphin "Defer EFB Copies to RAM":** "Waits until the game synchronizes with the emulated GPU before writing the contents of EFB copies to RAM … Reduces the overhead … at the risk of breaking those which do not safely synchronize." Pending copies are flushed by `FlushEFBCopies()` at sync points, savestates and frame end [confirmed from source] https://raw.githubusercontent.com/dolphin-emu/dolphin/master/Source/Core/DolphinQt/Config/Graphics/HacksWidget.cpp ; https://raw.githubusercontent.com/dolphin-emu/dolphin/master/Source/Core/VideoCommon/TextureCacheBase.cpp
- **Not found (search budget):** GDC/SIGGRAPH talks that quantify the "readback is 2-3 frames late on PC" practice. I am confident the practice is widespread (auto-exposure, GPU-driven culling feedback and particle counts all read back with N-frame latency on PC), but I have no fetched citation beyond Unreal's one-frame statement [reported/speculative].

#### 2.5 Fence-wait latency

- NVIDIA: "The OS needs 50-80 microseconds to schedule command lists after the previous call", so GPU work shorter than that leaves bubbles. Aim for "5-10 ExecuteCommandList calls per frame" [confirmed] https://developer.nvidia.com/blog/advanced-api-performance-command-buffers/
- NVIDIA sync guidance: async work under about 0.2 ms is "unlikely to show benefits" because of fence resolution time without hardware scheduling. Use the minimum number of fences [confirmed] https://developer.nvidia.com/blog/advanced-api-performance-synchronization/
- **No published end-to-end "GPU signal to CPU wake" figure for D3D12 on Windows was found [gap].** In practice, measure it with QueryPerformanceCounter around `SetEventOnCompletion` plus `WaitForSingleObject`, against the GPU timestamp of the signal.
- **Estimate** [speculative]: a relay thread that waits synchronously N times per frame pays N × (GPU drain of queued work + about 50-100 µs scheduling/wake-up). Waiting behind a full frame's graphics work can cost whole milliseconds. This is the most likely main component of the 9 ms.

---

### 3. GPU hashing vs compare vs write tracking

#### 3.1 Throughput

- **CPU reference:** XXH3 (AVX2) 59.4 GB/s, XXH64 19.4, XXH32 9.7, Murmur3 3.9, FNV64 1.2 GB/s, versus memcpy-from-RAM 28 GB/s on an i7-9700K [confirmed] https://github.com/Cyan4973/xxHash. Arithmetic-light hashes are faster than DRAM on one CPU core, so on a GPU with 43.9 TFLOPS they are certainly bandwidth-bound [speculative].
- **GPU hash quality/speed study (Jarzynski & Olano, JCGT 2020)** [confirmed, text extracted] https://jcgt.org/published/0009/03/02/
  - Evaluates city, murmur3, xxhash32, pcg, pcg3d/pcg4d and others on the GPU.
  - "pcg is a good default choice in terms of both quality and performance" for 1→1 hashes.
  - "xxhash32 would be a good default" for higher quality multi-input hashing.
  - The extracted text gives no GB/s figures.
- **Bandwidth cost per GB hashed on a 5070 Ti** [speculative arithmetic]:
  - Hash only: read 1 GB at about 80% of 896 GB/s ≈ 1.4 ms.
  - Compare against a shadow copy: read both, about 2.8 ms, plus about 1.4 ms more if the shadow is updated.
  - **Hashing is about 2-3× cheaper than compare-against-copy and needs no shadow memory.**
  - A 64-bit hash collision (a missed change) has probability about 2^-64 per piece, which is negligible.
  - Use wave intrinsics: each lane hashes 16 B with uint4 loads, then the wave combines lanes with a `WaveActive*` reduction and a cheap mixing function. 64-128 B per wave iteration keeps loads coalesced [speculative].
- **Cemu's CPU-side equivalent** [confirmed from source] https://raw.githubusercontent.com/cemu-project/Cemu/main/src/Cafe/HW/Latte/Core/LatteBufferCache.cpp
  - Cemu hashes guest pages at 1 KiB granularity (`CACHE_PAGE_SIZE 0x400`) and uploads only runs of pages whose hash changed.
  - For GPU-written (streamout) pages it uses a **sentinel trick**: it fills the guest memory with a 16-byte signature (`c_streamoutSig0/1`). When re-uploading, it skips 16-byte blocks that still contain the signature, so GPU-only data is never overwritten by stale CPU bytes and never needs a readback. Any CPU write over the signature shows up as a hash change.

#### 3.2 The real saving is not hashing faster but hashing less

The cost of (b) scales with bytes scanned per frame, not with bytes changed. Options, best first [all speculative design]:

1. **Track writes instead of scanning (GPU write watch).**
   - If the runtime translates or controls the title's shaders, instrument UAV/memexport stores. Each store computes its 256 B (or 4 KiB) block index, dedupes within the wave (`WaveActiveAllEqual` / `WaveMatch`-style, or `WaveReadFirstLane` on uniform blocks), and does one `InterlockedOr` into a dirty bitmap.
   - Cost: about one atomic per wave per distinct block, versus a full re-read of every candidate byte. For RTV/DSV/copy outputs, where instrumentation is impossible, the written range is known from the bound view, so mark the whole view dirty without hashing.
   - This removes the hash pass entirely for most writes. Hashing then remains only as a fallback to find which bytes inside a known-dirty block actually changed.
2. **Hash only blocks that may have been written this frame** (bound UAVs/RTVs), not all GPU-resident ranges.
3. **Two-level hashing:** a 64 KiB hash first, and 256 B sub-hashes only inside changed 64 KiB pieces. The runtime already uses 64 KiB/4 KiB, so moving the inner level to 256 B cuts readback volume (2.3).

---

### 4. Speculation, prediction and lazy coherence

#### 4.1 Emulator practice

- **Xenia (master):** GPU-written ranges are marked `valid_and_gpu_written` and are *not* read back in normal operation. Watches fire with "invalidated by GPU" so dependents reload, and `ClearCache()` keeps GPU-written pages. Readback happens only for traces [confirmed] https://github.com/xenia-project/xenia/blob/master/src/xenia/gpu/shared_memory.cc. On D3D12, uploads are one `CopyBufferRegion` per contiguous invalid run, staged through an upload-buffer pool with `RequestPartial` [confirmed] https://github.com/xenia-project/xenia/blob/master/src/xenia/gpu/d3d12/d3d12_shared_memory.cc
- **Xenia Canary:** opt-in `readback_resolve` (fast mode one frame behind, or a synchronous wait) and memexport readback with snapshot diffing (2.3, 2.4).
- **RPCS3 texture cache:** GPU-written surfaces are memory-protected. A CPU fault ("cause.is_read()") triggers flush and unprotect of the overlapping sections, a lazy "flush on access".
  - Regions that keep faulting are promoted to `flush_always`: "A lazy readback is attempted every draw call".
  - A dedicated `texture_cache_predictor` tracks per-surface history with confidence counters to issue *speculative* flushes before the CPU faults. The constants are max_confidence 8, confident_threshold 6, +2 for a correctly guessed flush, +1 for a correctly guessed no-flush, −2 for an incorrect guess, and −4 for a mispredicted speculative flush.
  - Per-frame stats track misses, flushes and speculations.
  - [confirmed from source] https://raw.githubusercontent.com/RPCS3/rpcs3/master/rpcs3/Emu/RSX/Common/texture_cache.h ; https://raw.githubusercontent.com/RPCS3/rpcs3/master/rpcs3/Emu/RSX/Common/texture_cache_predictor.h
- **Dolphin:** defers EFB-to-RAM writes until the guest synchronizes with the GPU (2.4). This is a release-consistency model: data must be visible only at guest-observable sync points.
- **yuzu / Ryujinx** ("download on access" buffer cache): sources were unreachable. The Ryujinx GitHub mirrors return HTTP 451, and I did not use archive services. [gap]

#### 4.2 Lazy coherence in research

- **GMAC/ADSM** (Gelado et al., ASPLOS 2010, https://dl.acm.org/doi/10.1145/1736020.1736059) proposed batch-update, lazy-update and rolling-update protocols for CPU-accelerator shared memory. Rolling-update transfers in fixed-size blocks ahead of use. The full text was not retrievable (ACM 403, author host refused), so this is [reported from prior knowledge; numbers not verified].
- **CUDA UVM** fault-driven migration is about 2× slower than prefetch, at about 68 µs per fault group [confirmed, 1.7]. Fault-only fetching is acceptable only if faults are rare or batched, which is why RPCS3 adds a predictor.

#### 4.3 Proposed protocol for the runtime [speculative design]

1. **Lazy by default.** After the GPU writes a block (per 3.2 tracking), mark its guest page PAGE_NOACCESS, or PAGE_READONLY if CPU writes can be merged, and record "GPU-owns" in the page table. Do *not* read it back this frame.
2. **Fetch on fault.** On a CPU access fault, the fault handler synchronously fetches that page's GPU-written blocks:
   - copy if already resident in a write-back readback ring, otherwise wait on the specific fence plus one small copy;
   - then apply the blocks and unprotect.
   - Cost per fault: about 5-20 µs if the data is already in the ring (VEH round trip plus memcpy), or one fence latency (about 50-100+ µs) if not.
3. **Speculative push** for pages with history. Keep RPCS3-style confidence counters per page or block. Pages with high confidence of being CPU-read every frame (e.g. a CPU-read structured buffer, or a query/counter page) go into the eager readback list and are written by the GPU straight into write-back memory one frame early (2.1, 2.3). Everything else stays lazy.
4. **Sync-point flush (Dolphin model).** When the title waits on a GPU fence or label, or polls a GPU-written memory label, ensure eager-list data for that submission has landed. Do not wait for the full frame.

Expected effect: most of today's 13.5 MB is probably never read by the CPU (render targets, intermediate buffers). If so, only the predicted or faulted subset crosses PCIe, and the relay thread's synchronous waits disappear [speculative; measure with a counter of "GPU-written bytes later read by the CPU"].

---

### 5. Async scheduling and submission overhead

- **NVIDIA:**
  - 5-10 ExecuteCommandLists per frame; 50-80 µs OS scheduling gap between calls [confirmed] https://developer.nvidia.com/blog/advanced-api-performance-command-buffers/
  - Don't use fences inside one queue; don't use fences instead of barriers ("way more expensive"); multiple async compute queues don't overlap without hardware scheduling; async work under 0.2 ms rarely pays [confirmed] https://developer.nvidia.com/blog/advanced-api-performance-synchronization/
- **AMD:**
  - "Each submit has a CPU and GPU cost"; batch command buffers into one submission; "Each fence has a CPU and GPU cost" [confirmed] https://gpuopen.com/learn/rdna-performance-guide/
  - Single-digit fences per frame [confirmed] https://gpuopen.com/download/GDC_2016_D3D12_Right_On_Queue_final.pdf
- **zeux:** fewer than 10 submits per frame, each with ≥ 0.5 ms of GPU work; the cost scales with `VkSubmitInfo` count, not `vkQueueSubmit` calls [confirmed] https://zeux.io/2020/02/27/writing-an-efficient-vulkan-renderer/
- **HAGS:** moves "quanta management and context switching across GPU engines" to a GPU scheduling processor. Microsoft frames the latency/overhead trade-off but gives no numbers [confirmed] https://devblogs.microsoft.com/directx/hardware-accelerated-gpu-scheduling/. NVIDIA notes cross-queue async overlap needs hardware scheduling [confirmed, sync blog above].
- **CUDA submission microbenchmark** (A40) [confirmed, CUDA not D3D12] https://arxiv.org/html/2604.26889
  - Graph launch of 2000 nodes: 209 µs on CUDA 11.8, 5.9 µs on 13.0, because 13.0 writes a single doorbell.
  - Pushbuffer entries are 4 B, GPFIFO entries 8 B.
  - Shows that per-submit cost is dominated by doorbell and driver work, not command size.
- **Recommended shape for the runtime** [speculative]:
  - One COPY-queue submission per frame for (a), double-buffered so it uploads frame N+1 data while graphics runs frame N (AMD's "almost 10%" case). Graphics `Wait`s on the copy fence GPU-side, as Wicked Engine does.
  - (b) detection and compaction appended to the end of the graphics or async-compute submission, with one fence signal.
  - The relay thread waits on that one fence *one frame later* (or lazily, per §4), never inside the frame.
  - Total: about 3 ECLs and 2-3 fences per frame.

---

### 6. Compressing transfers

- **LZ4** (single thread, i7-9700K): 780 MB/s compress, 5,060 MB/s decompress, ratio 2.1. Zstd −1: 512 / 1,570 MB/s [confirmed] https://github.com/lz4/lz4
- **nvCOMP:** "up to 600 GB/s decompression" on Blackwell with the hardware Decompression Engine (datacenter parts; no per-format figures on the page) [confirmed] https://developer.nvidia.com/nvcomp ; formats listed at https://docs.nvidia.com/cuda/nvcomp/index.html
- **DirectStorage GDeflate:** 64 KiB tiles, one GPU thread group per tile, and about 128 MiB staging needed "to fully saturate the IO stack" [confirmed] https://devblogs.microsoft.com/directx/directstorage-1-1-now-available/
- **Verdict for these sizes** [speculative arithmetic]:
  - Upload: compressing 50 MB with LZ4 costs about 64 ms of one core (about 8 ms on 8 cores) to save about 0.5 ms of PCIe time. Not worth it.
  - Readback: GPU-compress plus CPU LZ4 decompress of 13.5 MB costs about 2.7 ms of one core to save about 0.15-0.25 ms of PCIe time. Not worth it.
  - PCIe 5.0 time for these volumes is about 1 ms and about 0.3 ms, so no general-purpose codec wins.
  - The only "compression" worth doing is *semantic*: send fewer bytes through finer-grained dirty tracking (3.2) and sentinel/sparse encodings (Cemu's trick). These are effectively zero-run elimination done on the GPU for free.

---

### 7. Ranked concrete changes for the runtime

Savings are per frame, against today's (a) about 50 MB in thousands of runs and (b) 9 ms on the relay thread. All savings figures are [speculative] estimates unless noted.

1. **Take synchronous fence waits off (b): pipeline readback one frame behind, or to title sync points.**
   - How: Xenia Canary fast-mode pattern (two buffers per key, swap each frame; confirmed in source) plus the Dolphin "flush at guest sync" rule. One fence per frame, waited on the next frame.
   - Expected: removes most of the 9 ms from the critical path. Wire time is only about 0.3-0.5 ms (§0) and fence wake costs about 50-100 µs each (§2.5). **About 6-8 ms off the relay thread's critical path**, at the risk of titles that read GPU results within the same frame (handled by #3).
2. **Replace scan-hashing with GPU write tracking plus 128-256 B GPU-side compaction.**
   - How: instrumented stores do `InterlockedOr` into a dirty bitmap (one atomic per wave per block). Bound RTV/DSV/copy destinations mark whole views. A compaction pass using `WavePrefixCountBits` with one append atomic per wave writes {index, payload} into a write-back L0 UAV buffer (no copy engine).
   - Expected: removes the hash pass (≈ 1.4 ms per GB scanned on a 5070 Ti) and shrinks readback volume from 13.5 MB to the actually-changed bytes (1-10× less). It also fixes the "clobber concurrent CPU writes" hazard that Xenia's snapshot diff exists for. **About 1-3 ms GPU time and 0.1-0.4 ms PCIe.**
3. **Lazy "fetch on CPU fault" plus an RPCS3-style predictor for eager blocks.**
   - How: protect GPU-owned pages, and fetch on fault from the write-back ring (already there if eager) or with a targeted fence and copy. Confidence counters (RPCS3 constants 8/6/+2/+1/−2/−4) decide which blocks are read back eagerly.
   - Expected: if, as is typical, most GPU-written bytes (render targets, scratch) are never CPU-read, **readback volume drops by an order of magnitude**. The cost is about 10-100 µs per mispredicted fault.
4. **Coalesce upload runs and choose the engine by size.**
   - Merge dirty runs whose clean gap is under about 16-32 KiB (break-even = 0.5 µs copy-engine startup × about 50 GB/s).
   - Send runs ≥ 64 KiB as CopyBufferRegion on a dedicated COPY queue.
   - Send the long tail of small runs through one Unreal/Unity-style scatter compute dispatch, with 128 B-aligned, warp-contiguous reads (EMOGI).
   - Expected: thousands of about 1-2 µs engine commands become a few hundred plus one dispatch. **About 1-4 ms of copy-engine time**, plus lower CPU recording cost.
5. **Double-buffer (a) on the async COPY queue, with GPU-side `Wait`s only.**
   - Upload frame N+1 dirty data while graphics runs frame N. Graphics waits on the copy fence on the GPU, never on the CPU.
   - Expected: AMD reports "almost 10% of the total frame time"; MJP measured about 1.2 ms for 16 MB. **About 1-2 ms of overlap for 50 MB.**
6. **Kill the CPU staging memcpy for (a)** by importing title memory (OpenExistingHeapFromAddress / VK_EXT_external_memory_host) so the DMA reads guest pages directly.
   - Expected: **about 3 ms of one CPU core** (50 MB at about 15.5 GB/s, MJP's measured CPU write rate).
   - Risk: the diagnostic-heap semantics, residency of a huge wrapped region, and DMA racing title writes (benign if write-watch is reset before recording).
7. **Write readback results with shaders directly into write-back system memory** (CUSTOM heap, `WRITE_BACK` + `L0`, UAV), or even into imported title pages.
   - Expected: removes one copy-engine pass and the CPU memcpy into title memory. **About 1 ms of CPU time for 13.5 MB**, less after #2 and #3. It also avoids GeForce's single copy engine serializing H2D against D2H (forum-reported).
8. **Submission hygiene.** Keep ≤ about 5-10 ECLs and single-digit fences per frame. Never wait on the CPU inside a frame. Enable or require HAGS for cross-queue overlap.
   - Expected: removes 50-80 µs bubbles per extra ECL. **About 0.1-0.5 ms.**
9. **Do not add general-purpose compression** (LZ4, GDeflate, nvCOMP) to either direction. At ≤ 50 MB/frame over PCIe 5.0 it costs 5-200× more than it saves. Use sentinel or sparse encoding (Cemu streamout signatures) where it fits.

**Measurement checklist before committing:**
- (i) Break the 9 ms into: wait-on-fence, GPU hash time (timestamps), copy time, CPU apply/memcpy.
- (ii) Histogram of upload run sizes and inter-run gaps.
- (iii) Fraction of GPU-written bytes that the CPU reads within 1, 2 or N frames (decides #3).
- (iv) Whether the 5070 Ti exposes one or two hardware copy engines (two concurrent COPY queues, opposite directions; timestamp overlap).
- (v) SM-write bandwidth to a WRITE_BACK L0 UAV, at full-line and partial-line granularity.

**Known gaps (search budget exhausted after 8 queries):**
- measured PCIe 5.0 H2D/D2H on RTX 50;
- D3D12 per-ECL µs and the fence-to-CPU wake distribution;
- Aaltonen/The Forge/id Tech upload-ring writeups;
- GDC/SIGGRAPH PC-port readback-latency talks;
- yuzu/Ryujinx buffer-cache "download on access" internals (mirrors blocked with HTTP 451);
- GMAC full results.

---

## Appendix I. Recreate At GPUVA, write-watch heaps and tile pools: the documents (research pass 9)

*Original title: R9: Public documentation for Recreate-At-GPUVA, ALLOW_WRITE_WATCH / ComputeOnlyWriteWatch, NVIDIA BAR placement and tile mappings*

Research date: 2026-12-02. Public sources only. Raw files were pulled with curl from GitHub (DirectX-Specs master, DirectX-Headers main, MicrosoftDocs/sdk-api, MicrosoftDocs/win32, vkd3d-proton HEAD 55efc53 dated 2026-12-02) and from the devblogs WordPress JSON API, so the quotes below are verbatim.

Labels:
- **CONFIRMED**: the quoted text is in the source.
- **REPORTED**: a vendor or third party says so, but there is no primary spec text.
- **INFERRED**: my own reasoning from the sources plus your measurements.

---

### 1. Recreate At GPUVA spec text (DirectX-Specs `d3d/RecreateAtGpuva-public.md`)

Source: https://github.com/microsoft/DirectX-Specs/blob/master/d3d/RecreateAtGpuva-public.md (raw: https://raw.githubusercontent.com/microsoft/DirectX-Specs/master/d3d/RecreateAtGpuva-public.md). The file has a single commit, "Added tight alignment and recreate specs" (2025-01-30). The last spec-history row is v0.07, 22 Jan 2025, by Roland Shum: "Trimmed documentation for public viewing, while updating the document to reflect progress. Added sample code". The spec is about 13 KB in total. No other DirectX-Specs file mentions RecreateAt, apart from the README index entry.

#### 1.1 Scope and intent (CONFIRMED)
- "This document documents D3D12 functionality that would allow capture/replay tools such as PIX on Windows to capture D3D objects at certain GPU virtual addresses (GPUVAs) in one process and then create ("recreate") functionally equivalent D3D objects at the same GPUVAs in a different process."
- "D3D12 is only able to recreate heaps and buffers."
- "A non-zero value for `CreateAtVirtualAddress` is only valid only for heaps and buffer resources. The debug layer will validate against providing a value for `CreateAtVirtualAddress` for any non-buffer resources."
- Placed resources: "For placed resources, the underlying heap needs to be created with a specified virtual addresss. `HeapOffset` will match the original value passed during recording, and if `CreateAtVirtualAddress` is non-zero, the resource's GPUVA must be `CreateAtVirtualAddress`." This matches your result that placed buffers land at heap VA + offset.

#### 1.2 Failure behaviour when the address cannot be used (CONFIRMED that the spec requires an error code)
- "If `CreateAtVirtualAddress` is non-zero, the resource *must* be created at the specified address. If the resource cannot be created at `CreateAtVirtualAddress`, then `CreateHeapAndResource_0107` *must* return an error code and not fault or trigger a TDR."
- "The expected required address range must be reserved by the application before resource creation."
- **INFERRED:** On driver 621.24, a 4 KiB-aligned address or one at or above 2^44 removes the device with DXGI_ERROR_DRIVER_INTERNAL_ERROR. That breaks the DDI contract above ("must return an error code and not fault or trigger a TDR"). Silently aliasing an address that is already in use also departs from the spec: the spec says the resource "must be created at the specified address" or fail, and it assumes the range was reserved beforehand so that no collision can happen. The spec does not say what happens when the address is not reserved or is already mapped. That case is undefined, not specified to alias.

#### 1.3 Alignment (CONFIRMED: no alignment rule is stated)
- The public spec gives no alignment requirement for `SetNextAllocationAddress`. The only alignment text concerns reserved ranges: "Ranges provided to `CreateDevice` are not processed in any way and may or may not be aligned in offset or size and may or may not overlap, depending on driver behavior during record."
- **INFERRED:** The intended source of the address is a value that the same driver returned earlier (`ID3D12PageableTools::GetAllocation`), so it is aligned however the driver's allocator aligns. On NVIDIA that is at least 64 KiB, which is the D3D12 default placement alignment. The 64 KiB rule and the 2^44 ceiling you measured are therefore implementation limits, not documented ones.

#### 1.4 Must the address come from a capture? (CONFIRMED as the design intent, not as a stated requirement)
- The whole document is framed as record and then replay. Under "Record", `ID3D12PageableTools::GetAllocation` returns a `D3D12_GPU_VIRTUAL_ADDRESS_RANGE`. Under "Replay", the text reads: "GPUVA ranges used during replay must be reserved immediately after KM device creation and before D3D device initialization, for them to be available for the replay process to place resources at."
- No sentence says the address passed to `SetNextAllocationAddress` must have come from `GetAllocation`. The only constraint is the reservation sentence in 1.2.

#### 1.5 SetNextAllocationAddress semantics (CONFIRMED)
- "Queryable from a device object, `ID3D12DeviceTools` provides `SetNextAllocationAddress` to set the virtual address of the next resource or heap created on the caller's thread. Called right before creating a heap or resource, `ID3D12DeviceTools::SetNextAllocationAddress` will assign the VA for that object."
- "The assignment is per-thread and is cleared after the object is created. To assign another allocation on the same thread, call `SetNextAllocationAddress` again."
- The spec says nothing about OpenExistingHeapFromAddress, OpenExistingHeapFromFileMapping or opened shared heaps. **INFERRED:** Those creation paths go through the "open"/existing-heap DDIs rather than the CreateHeapAndResource DDI that carries `CreateAtVirtualAddress`, which would explain why the address is ignored there.

#### 1.6 Developer-mode requirement: where it is actually stated
- In the spec, the only developer-mode text is a sample-code comment on the device-factory/Tools path: "// Get the device factory so that we can have access to Tools and create our own device, note needs developer mode". It sits right before `D3D12GetInterface(CLSID_D3D12DeviceFactory…)` and `GetConfigurationInterface(CLSID_D3D12Tools, … ID3D12Tools1)`. No sentence in the spec says `ID3D12DeviceTools` or `SetNextAllocationAddress` needs developer mode. (CONFIRMED)
- The `ID3D12Tools` reference page says: "Do not use this interface in your application, it's not intended or supported for any scenario other than to enable tooling such as PIX. Developer Mode must be enabled for this interface to respond." (https://learn.microsoft.com/windows/win32/api/d3d12/nn-d3d12-id3d12tools; raw: MicrosoftDocs/sdk-api `nn-d3d12-id3d12tools.md`). (CONFIRMED) `ID3D12Tools1` derives from `ID3D12Tools`, so the gate you hit on `ID3D12Tools1` is the documented one.
- The `D3D12GetInterface` reference page says: "Selects an SDK version at runtime when the system is in Windows Developer Mode. Supports debug, tools, DRED, and SDK configuration interfaces." (MicrosoftDocs/sdk-api `nf-d3d12-d3d12getinterface.md`) (CONFIRMED)
- The 1.716 preview blog, last line of the conclusion, says: "As a reminder, this is only available in developer mode." (https://devblogs.microsoft.com/directx/agility-sdk-1-716-0-preview-recreate-at-gpuva/, posted 2025-01-23). The same post was later edited to add: "UPDATE 9/25/25: This feature is now supported in retail as of the 1.618 Agility SDK." (CONFIRMED) The developer-mode sentence describes the 1.716 preview. No retail (1.618) text restates a developer-mode requirement for `SetNextAllocationAddress`.
- **INFERRED:** Your result fits this documentation. The developer-mode gate is documented and enforced on the Tools configuration interface (`ID3D12Tools`/`ID3D12Tools1`), which is the only way to reserve GPUVA ranges. Since 1.618 retail, `ID3D12DeviceTools::SetNextAllocationAddress` (a QI off the device) is ungated. Without the reservation step, though, nothing guarantees the address is free, which is why you see silent aliasing.

#### 1.7 Header and API details (CONFIRMED, DirectX-Headers `include/directx/d3d12.idl`, https://github.com/microsoft/DirectX-Headers)
- `D3D12_RECREATE_AT_TIER_1` comment: "* Supports retrieving resource and heap allocation information with ID3D12PageableTools::GetAllocationInfo / * Supports setting resource and heap virtual addresses with ID3D12DeviceTools::SetNextAllocation".
- `D3D12_FEATURE_DATA_D3D12_OPTIONS20 { [annotation("_Out_")] BOOL ComputeOnlyWriteWatchSupported; D3D12_RECREATE_AT_TIER RecreateAtTier; }`, with `D3D12_FEATURE_D3D12_OPTIONS20 = 49`.
- The shipping header differs from the spec in a few places. `ID3D12Tools1::ReserveGPUVARangesAtCreate` returns `HRESULT` (the spec shows `void`), and there is an extra `void ClearReservedGPUVARangesList();`. `SetNextAllocationAddress` takes a `D3D12_GPU_VIRTUAL_ADDRESS nextAllocationVirtualAddress` and returns `void`, so it has no way to report an error. `ID3D12DeviceTools1` and `ID3D12DeviceTools2` exist for Application-Specific Driver State and annotation mode.
- `git log -S` on DirectX-Headers shows `ComputeOnlyWriteWatchSupported` and the OPTIONS20 struct first appeared in commit 3b1ebcc ("Update headers", 2023-10-19). `ComputeOnlyCustomHeapSupported` (OPTIONS19) appeared in 6e3bd04 (2023-03-30).
- There is no learn.microsoft.com page for `D3D12_FEATURE_DATA_D3D12_OPTIONS20`, `ID3D12DeviceTools`, `ID3D12PageableTools`, `ID3D12Tools1` or `D3D12_RECREATE_AT_TIER`. The sdk-api raw files return 404, and https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_d3d12_options20 returns HTTP 404. The live `D3D12_FEATURE` enum page (updated 2026-08-21) lists `D3D12_FEATURE_D3D12_OPTIONS20` with no description. (CONFIRMED)

#### 1.8 Debug layer messages (CONFIRMED that the IDs exist; no message text is published)
- `d3d12sdklayers.idl` defines `D3D12_MESSAGE_ID_RECREATEAT_INVALID_TARGET = 1385` and `D3D12_MESSAGE_ID_RECREATEAT_INSUFFICIENT_SUPPORT = 1386`. No public page documents their wording.
- **INFERRED:** INVALID_TARGET is the spec's "debug layer will validate against providing a value for `CreateAtVirtualAddress` for any non-buffer resources". INSUFFICIENT_SUPPORT is a call made when `RecreateAtTier` is NOT_SUPPORTED. Neither ID suggests the debug layer checks alignment or address collisions.

#### 1.9 DDI gating (CONFIRMED)
- "DDI rev 0109 adds `CreateAtVirtualAddress` to resource creation… **Note: While the DDI rev is on 109, RecreateAt functionality is gated behind DDI 0111.**"

#### 1.10 Related older concept in the ResourceHeaps spec (CONFIRMED)
- The ResourceHeaps spec (https://github.com/microsoft/DirectX-Specs/blob/master/d3d/ResourceHeaps.md) already had a "Capture Resource GPU VA" technique, which is different. It reuses an existing buffer's VA through `hReuseBufferGPUVA` + `BufferOffset`. It says: "Such a resource cannot be used with methods that change the page table: `UpdateResourceMappings` and `UpdateTileMappings`." It also notes a BAR1 restriction: "Heaps created against L1 with `WRITE_COMBINE` must create both a heap and resource together… The Capture Resource GPU VA technique is similarly restricted, such that only buffers can be created on top of a buffer created against a BAR1 heap."

---

### 2. D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH and ComputeOnlyWriteWatchSupported

#### 2.1 Microsoft Learn: D3D12_HEAP_FLAGS (CONFIRMED)
Source: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_flags (live page, updated 2024-02-22).
- "`D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH` Value: 0x200. The heap supports MEM_WRITE_WATCH functionality, which causes the system to track the pages that are written to in the committed memory region. This flag can't be combined with the D3D12_HEAP_TYPE_DEFAULT or D3D12_CPU_PAGE_PROPERTY_UNKNOWN flags. Applications are discouraged from using this flag themselves because it prevents tools from using this functionality."
- The page has no text on compute-only devices, no MEMORY_POOL restriction and no READBACK restriction. It does list `D3D12_HEAP_FLAG_TOOLS_USE_MANUAL_WRITE_TRACKING`, but without a value or description.

#### 2.2 ComputeOnlyWriteWatchSupported: no public semantic description (CONFIRMED absence)
- The only public appearances of the name are the OPTIONS20 struct in d3d12.idl, the same struct in the RecreateAtGpuva spec, and vkd3d-proton (which hard-codes FALSE). I found no learn page, no DirectX-Specs paragraph and no devblog post. A devblogs search for "ComputeOnly" returns nothing. The DirectX-Specs README links to an MCDM spec (`..\mcdm\NPU-Video-MCDM-D3D12.md`, referenced from D3D12GUIDTextureLayout.md), but that file is not in the public repo tree.
- **INFERRED:** It sits next to `OPTIONS19.ComputeOnlyCustomHeapSupported` (added 2023-03) and arrived 2023-10, when the D3D12/DirectML on NPU and MCDM compute-only work was going on (see the devblog "windows-directml-with-npus", 2023-12-14). It most likely reports whether ALLOW_WRITE_WATCH heaps can be created on a *compute-only (MCDM / D3D_FEATURE_LEVEL_1_0_CORE or GENERIC) device*. The bit is pessimistic in vkd3d-proton and returns 1 on your NVIDIA driver. Nothing public says it limits or changes behaviour on a full graphics device. Write watch on graphics devices was already allowed through the documented heap-flag rules above. So creating a CUSTOM L0 write-back heap with ALLOW_WRITE_WATCH on a graphics device is documented-legal behaviour that is independent of this bit, not undefined behaviour.
- Nothing public promises GPU writes will be tracked. MEM_WRITE_WATCH is a CPU page-table (OS memory manager) feature. The VirtualAlloc/GetWriteWatch docs describe tracking "the pages that are written to in the committed memory region" through the process's CPU mappings. **INFERRED:** GPU DMA writes bypass the CPU PTE dirty bits and so are not reported, which matches your observation.

#### 2.3 Write watch and memory placement (CONFIRMED, important for item 5)
- PIX blog "PIX and ID3D12ManualWriteTrackingResource" (https://devblogs.microsoft.com/pix/pix-and-id3d12manualwritetrackingresource/, 2023-03-30): "When taking a GPU Capture, PIX (and other graphics debugging tools) often use WRITE_WATCH to automatically detect modifications to CPU-writeable (a.k.a. "mappable") resources such as UPLOAD or GPU_UPLOAD resources. This was a reliable solution, but it poses a problem for GPU_UPLOAD heaps because current versions of Windows* don't allow WRITE_WATCH resources/heaps to live in discrete video memory. (*as-of March 2023)" … "This means that GPU_UPLOAD resources/heaps are forced into system memory when WRITE_WATCH is turned on".
- GPU upload heaps spec (https://github.com/microsoft/DirectX-Specs/blob/master/d3d/D3D12GPUUploadHeaps.md): "GPU upload heaps also fall back to system memory if there is not enough VRAM to use, and in WDDM 3.0 we have a requirement that all CPU visible allocations must have a fallback to system memory. Therefore, we are not supporting VRAM-only lockable surfaces because they are incompatible with WriteWatch requirements." Also: "Write-watch does not detect some writes to GPU upload heaps anyway". It then introduces `D3D12_HEAP_FLAG_TOOLS_USE_MANUAL_WRITE_TRACKING`, gated by `OPTIONS17.ManualWriteTrackingResourceSupported`: "D3D12 sets ManualWriteTrackingResourceSupported to false by default, and tools like Pix will override this value."
- **INFERRED:** An ALLOW_WRITE_WATCH heap should never be placed in BAR/VRAM. Check whether your NVIDIA "first ~1.75 GB of UPLOAD/CUSTOM L0 WC goes to the LOCAL segment" behaviour disappears when ALLOW_WRITE_WATCH is set. If it does, you have a public-doc-backed way to force system-memory placement.

#### 2.4 Native behaviour recorded in vkd3d-proton (REPORTED, from code comments and tests)
- `libs/vkd3d/memory.c` `vkd3d_allocate_write_watch_pointer()`: DEFAULT returns NULL (fails). UPLOAD and GPU_UPLOAD use `PAGE_READWRITE | PAGE_WRITECOMBINE`. READBACK has the comment "/* WRITE_WATCH fails for this type in native D3D12, otherwise it would be PAGE_READWRITE. */" and returns NULL. For CUSTOM, UNKNOWN and NOT_AVAILABLE return NULL, WRITE_COMBINE maps to WC, and WRITE_BACK maps to `PAGE_READWRITE`. It is implemented with `VirtualAlloc(MEM_COMMIT|MEM_RESERVE|MEM_WRITE_WATCH)` and is Win32-only ("WRITE_WATCH not supported on this platform."). Write-watch allocations are never suballocated.
- `tests/d3d12_win32_exclusive.c test_write_watch`: it expects `E_INVALIDARG` for DEFAULT + ALLOW_WRITE_WATCH and S_OK for UPLOAD. It then checks that GetWriteWatch reports exactly the 4 CPU-dirtied 4 KiB pages.
- So according to vkd3d-proton, native D3D12 refuses READBACK + ALLOW_WRITE_WATCH. That restriction is not in the learn text.

---

### 3. Vendor support and PIX

#### 3.1 Microsoft vendor statements (CONFIRMED quotes; vendor claims are REPORTED)
From the 1.716 preview blog (2025-01-23) and repeated in the PIX 2509.25 blog (https://devblogs.microsoft.com/pix/pix-2509-25/, 2025-09-25):
- Intel: "Support for Recreate At GPUVA starts with driver 32.0.101.6557." (101.6557 was a public Arc beta driver released around 2025-01-30, per TechPowerUp. I could not retrieve the release-notes PDF, so I could not check whether Intel's own notes mention RecreateAt.)
- NVIDIA: "NVIDIA will fully support this SDK release, please contact your developer relations representative for specifics." No NVIDIA driver version is given anywhere public. Your 621.24 reports RecreateAtTier and honours the VA, which is the first concrete evidence here.
- AMD: "AMD support for RecreateAtGPUVA is available in the following developer preview" (link below).
- Qualcomm: "Feature support is planned and to be available at a future date."

#### 3.2 AMD (CONFIRMED for the preview driver; retail not found)
- https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-MS-AGILITY-SDK-25-10-07-01.html, "AMD Software: AgilitySDK Developer Preview Edition 25.10.07.01" (Driver Store 32.0.21007.1034). Under Highlights, "AMD Radeon™ RX 7000 and 9000 series graphics products will support: … AppSpecificDriverState + RecreateAtGPUVA". Compatible products: RX 9000, AI PRO R9700, RX 7900/7800/7700/7600.
- A search of Adrenalin retail notes (25.3.1, 25.8.1, 25.9.1, 24.8.1) found no mention of RecreateAtGPUVA. I did not confirm retail Adrenalin support.

#### 3.3 Retail status (CONFIRMED)
- DirectX blog "Agility SDK 1.618" (https://devblogs.microsoft.com/directx/agility-sdk-1-618/, 2025-09-25): "This release promotes our 1.716 features out of preview". The 1.716 Recreate post's 9/25/25 update says "now supported in retail as of the 1.618 Agility SDK". The 1.618 post does not mention developer mode for RecreateAt.

#### 3.4 PIX (CONFIRMED)
- PIX 2501.30-preview (https://devblogs.microsoft.com/pix/pix-2501-30-preview/): "By default, this feature is disabled in PIX. To enable this feature, please go to File -> Settings and check the following option." The post states no developer-mode or driver requirement.
- PIX 2509.25: "Recreate-At-GPUVA: during playback, this feature lets PIX recreate buffers at exactly the same GPUVA as they used at capture time. This means that features that use GPU buffers that contain GPUVAs, such as ExecuteIndirect argument buffers or DXR Shader Tables, can be replayed more easily and accurately." Also: "These features are turned off by default in PIX, but they can be enabled via the Settings page."
- PIX 2610.28 (https://devblogs.microsoft.com/pix/pix-2610-28/, 2026-10-28): "Application-Specific Driver State and Recreate-at-GPUVA are now enabled by default to improve capture correctness and compatibility with applications." The DirectX blog "bringing console-level developer tools to Windows" (2026-03-12) also mentions turning RecreateAtGpuva on by default.
- Developer mode and PIX: no PIX page says Recreate-at-GPUVA needs developer mode. PIX 2611.19 (https://devblogs.microsoft.com/pix/pix-2611-19/) has the fix "Fix vague errors (e.g. "0x8ABC0001") shown instead of actionable errors (e.g. Developer Mode message)", which shows PIX has paths that require developer mode, but it does not name them. **INFERRED:** PIX replay calls `ReserveGPUVARangesAtCreate` through `ID3D12Tools1`, which is documented as developer-mode gated (1.6). Replay with Recreate-at-GPUVA therefore very likely needs developer mode, while capture (only `GetAllocation`) may not.

---

### 4. vkd3d-proton (CONFIRMED from source, HEAD 55efc53, 2026-12-02)
Repo: https://github.com/HansKristian-Work/vkd3d-proton
- `libs/vkd3d/device.c` `d3d12_device_caps_init_feature_options20()`: `options20->ComputeOnlyWriteWatchSupported = FALSE; options20->RecreateAtTier = D3D12_RECREATE_AT_TIER_NOT_SUPPORTED;`. `CheckFeatureSupport(OPTIONS20)` returns these values (traced). OPTIONS19 `ComputeOnlyCustomHeapSupported = FALSE`.
- There is no implementation of `ID3D12DeviceTools`, `ID3D12PageableTools`, `ID3D12Tools1` or `SetNextAllocationAddress`. A grep for RecreateAt, SetNextAllocationAddress, DeviceTools and PageableTools outside the IDL returns nothing. `d3d12_device_QueryInterface` accepts only ID3D12Device..Device15, ID3D12Object, IUnknown, the DeviceExt* and DXVKInterop* interfaces, ID3DLowLatencyDevice and the AMD anti-lag extension.
- `D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH` is implemented on Win32 builds only (see 2.4). On Linux/Proton it fails with an ERR.
- Tile mappings to UPLOAD heaps (see section 6): `tests/d3d12_descriptors.c test_large_buffer_descriptors` maps reserved-buffer tiles to a 128 KiB `D3D12_HEAP_TYPE_UPLOAD` heap with `UpdateTileMappings` and reads them from a compute shader. On NVIDIA it mutes Vulkan VUID 01096 with the comment "NV doesn't expose sparse against UPLOAD heap, but it works anyways?". The result check has a `bug_if(... is_nvidia_windows_device ...)` only for reads beyond 2 GB.

---

### 5. NVIDIA putting UPLOAD / CUSTOM L0 heaps into BAR/VRAM

#### 5.1 What the D3D12 contract says (CONFIRMED)
- ResourceHeaps spec, DDI section: "The runtime will choose CPU access characteristics and location preference of the memory segment. The driver must honor the page & segment request exactly. … `_L0` is required to be in system memory segments. `_L1` is required to be in video memory segments for discrete GPUs".
- Learn D3D12_MEMORY_POOL (MicrosoftDocs/sdk-api `ne-d3d12-d3d12_memory_pool.md`): "L0 is the physical system memory pool. When the adapter is discrete/NUMA, this pool has greater bandwidth for the CPU and less bandwidth for the GPU." Also: "When the adapter is not UMA: D3D12_MEMORY_POOL_L0 and DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL refer to the same memory."
- GPU upload heaps spec: "On discrete GPUs, Upload heaps have D3D12_MEMORY_POOL_L0 as their memory pool while GPU upload heaps have D3D12_MEMORY_POOL_L1".
- **INFERRED:** An NVIDIA driver that puts UPLOAD or CUSTOM-L0-WC heaps in VRAM and counts them in the LOCAL segment departs from the letter of the 2014-era ResourceHeaps DDI text. Microsoft-side docs do tolerate such driver heuristics (5.2), and AMD documents doing exactly this.

#### 5.2 Public statements about driver BAR promotion
- AMD (CONFIRMED, AMD): GPUOpen "Get the most out of Smart Access Memory" (https://gpuopen.com/learn/get-the-most-out-of-smart-access-memory/, 2021-06-15): "the Radeon driver can apply an optimization to place some resources allocated in the UPLOAD heap in the BAR". GPUOpen "Effective use of the new D3D12_HEAP_TYPE_GPU_UPLOAD" (https://gpuopen.com/learn/using-d3d12-heap-type-gpu-upload/) says "our graphics driver could make use of that memory automatically by placing some resources allocated in `UPLOAD` heap in VRAM."
- MJP, "GPU Memory Pools in D3D12" (https://therealmjp.github.io/posts/gpu-memory-pool/, 2022-07-30) (REPORTED): "While the driver can use the small amount of BAR VRAM if it decides it's worthwhile, applications have no direct way of allocating from that special bit of memory. … here is an NVAPI extension that allows you to query and allocate from CPU-accessible VRAM if the device was created on a supported Nvidia GPU. Meanwhile, AMD's driver can automatically promote allocations to CPU-accessible VRAM based on heuristics and ReBAR support." CPU-read data on an RTX 2080: reading 16 MB from uncached SysRAM took ~4 ms, while "As for CPU-visible VRAM, we have officially entered "oh no, what I have done?" territory at a whopping 26.66ms" (~0.6 GB/s; your 0.044 GB/s is worse still).
- NVIDIA (CONFIRMED that the claim is absent): NVIDIA's blog "Optimizing DX12 Resource Uploads to the GPU Using CPU-Visible VRAM" (https://developer.nvidia.com/blog/optimizing-dx12-resource-uploads-to-the-gpu-using-cpu-visible-vram, 2021-08-11, updated 2023-05-19) says the opposite of your observation: "DX12 UPLOAD heaps are allocated in system memory, also known as CPU memory, with WRITE_COMBINE (WC) pages optimized for CPU writes." It describes GPU upload heaps as having "fast CPU write performance, but slow uncached CPU read performance". "Advanced API Performance: Memory and Resources" (2021-10-25) does not cover this. D3D12MemoryAllocator docs (D3D12MemAlloc.h) also say "resources created in the old `D3D12_HEAP_TYPE_UPLOAD` are placed in the system memory."
- Searches of NVIDIA developer forums, Reddit and general web found no public NVIDIA statement that its D3D12 driver silently promotes UPLOAD or CUSTOM L0 heaps to BAR/VRAM. **Result: not publicly documented. Your ~1.75 GB measurement appears to be original evidence.**
- **INFERRED:** Per 2.3, Windows does not allow WRITE_WATCH allocations in discrete VRAM. Setting ALLOW_WRITE_WATCH (or capturing under PIX, which uses write watch) should therefore turn the promotion off. That gives you a testable control.

---

### 6. UpdateTileMappings and heap types for reserved resources

#### 6.1 Microsoft Learn (CONFIRMED)
- UpdateTileMappings (https://learn.microsoft.com/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-updatetilemappings): "Use UpdateTileMappings to map the virtual pages of a reserved resource to the physical pages of a heap. … D3D12 allows a reserved resource to have tiles from multiple heaps." The page states **no restriction on heap type, CPU page property or memory pool.**
- CreateReservedResource remarks: "It creates a resource with virtual memory only, no backing store. You need to map the resource to physical memory (that is, to a heap) using CopyTileMappings and UpdateTileMappings." No heap-type restriction.
- Shared Heaps (https://learn.microsoft.com/windows/win32/direct3d12/shared-heaps): "Cross-adapter sharing does not work with CreateReservedResource." This matches the debug-layer error you saw ("UpdateTileMappings does not work with cross-adapter shared heaps").
- `d3d12sdklayers.idl` has `D3D12_MESSAGE_ID_UPDATETILEMAPPINGS_INVALID_PARAMETER = 493` and `D3D12_MESSAGE_ID_UPDATETILEMAPPINGS_POSSIBLY_MISMATCHING_PROPERTIES = 1154`. Neither has public documentation. **INFERRED:** 1154 is probably a warning for mapping tiles from heaps with properties that differ from other mappings or the resource's expectations. You saw no warning for CUSTOM L0 or GPU_UPLOAD tiles.

#### 6.2 Specs (CONFIRMED)
- ResourceHeaps spec, "Reserved Resources": "Reserved resources are equivalent to D3D11 tiled resources. … The capabilities of such resources are currently unchanged over D3D11, as they can be mapped to a heap at a 64KB tile granularity with `UpdateTileMappings`."
- ResourceHeaps spec, DDI `MISC_FLAG`: "All heaps are required to be used as tile pools, and be shared without explicit driver knowledge." **INFERRED:** At the D3D12 level, any heap, including CPU-visible L0 heaps, is supposed to be usable as tile-mapping backing store. A TDR when the GPU reads tiles mapped from CUSTOM L0 write-back or GPU_UPLOAD heaps is therefore a driver defect, not documented invalid usage.
- However, D3D11.3 functional spec (DirectX-Specs `d3d/archive/D3D11_3_FunctionalSpec.htm`, §5.9.2.4 "Tile Pool Creation Parameters") says: "Supported Resource Usage: D3D11_USAGE_DEFAULT only." The DDI text says TILE_POOL "Must be a Buffer, with usage DEFAULT." Because D3D12 reserved resources are "unchanged over D3D11", a cautious reading is that CPU-visible backing for tiles was never part of the original contract. Drivers and conformance tests may not cover it. (INFERRED)
- ResourceHeaps spec on shared tile pools: "only `L1` heaps on discrete with no CPU access and `L0` heaps on UMA with no CPU access heap can be shared" (as D3D11 tile pools). This also suggests that CPU-visible heaps as tile pools are an edge case.
- ResourceHeaps BAR1 exception (quoted in 1.10): for some tiers, "Heaps created against L1 with `WRITE_COMBINE` must create both a heap and resource together… The heap can only support resource mapping changes, if the resource created with it is a buffer." This is the closest documented restriction to GPU_UPLOAD (L1 + WRITE_COMBINE) tile mapping.
- GPU upload heaps spec: "Nothing needs to be done for reserved/tiled resources, because D3D12 does not allow Map() to be used on reserved/tiled resources." This is about Map on the reserved resource, not about the heap.

#### 6.3 Evidence that UPLOAD-heap tile mapping works on some hardware (REPORTED)
- vkd3d-proton `test_large_buffer_descriptors` (4) maps reserved-buffer tiles to a small UPLOAD heap and reads them in a compute shader, including on native NVIDIA Windows, where the only known bug is for reads past 2 GB. Its NVIDIA Vulkan note ("NV doesn't expose sparse against UPLOAD heap, but it works anyways?") indicates that NVIDIA's Vulkan driver does not advertise host-visible memory types for sparse binding. **INFERRED:** Sparse binding to CPU-visible memory is outside NVIDIA's advertised and tested envelope, which fits your TDR with CUSTOM L0 write-back and GPU_UPLOAD tiles. One more possible difference: that test's 128 KiB UPLOAD heap probably landed in NVIDIA's BAR/VRAM pool (per your ~1.75 GB observation), while your write-back L0 heap is definitely system memory. Sysmem-backed sparse PTEs, especially with a snooped/write-back attribute, are the more likely failure trigger. This is untested speculation.

---

### Gaps and items not found
- No public text for ComputeOnlyWriteWatchSupported semantics. The MCDM/NPU spec is referenced but not public.
- No public alignment rule or in-use-address behaviour for SetNextAllocationAddress, beyond the DDI's "must return an error code and not fault or trigger a TDR" and "must be reserved".
- No NVIDIA driver release note mentioning Recreate-at-GPUVA, OPTIONS20 or automatic BAR placement of UPLOAD heaps.
- No AMD retail Adrenalin note mentioning RecreateAtGPUVA (only the 25.10.07.01 AgilitySDK developer preview).
- No learn.microsoft.com pages for ID3D12DeviceTools, ID3D12PageableTools, ID3D12Tools1 or OPTIONS19/20.

### Source list
- https://github.com/microsoft/DirectX-Specs/blob/master/d3d/RecreateAtGpuva-public.md
- https://github.com/microsoft/DirectX-Specs/blob/master/d3d/ResourceHeaps.md
- https://github.com/microsoft/DirectX-Specs/blob/master/d3d/D3D12GPUUploadHeaps.md
- https://github.com/microsoft/DirectX-Specs/blob/master/d3d/archive/D3D11_3_FunctionalSpec.htm
- https://github.com/microsoft/DirectX-Headers/blob/main/include/directx/d3d12.idl and d3d12sdklayers.idl (commits 3b1ebcc, 6e3bd04)
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_flags
- https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_feature
- https://learn.microsoft.com/windows/win32/api/d3d12/nn-d3d12-id3d12tools
- https://learn.microsoft.com/windows/win32/api/d3d12/nf-d3d12-d3d12getinterface
- https://learn.microsoft.com/windows/win32/api/d3d12/ne-d3d12-d3d12_memory_pool
- https://learn.microsoft.com/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-updatetilemappings
- https://learn.microsoft.com/windows/win32/api/d3d12/nf-d3d12-id3d12device-createreservedresource
- https://learn.microsoft.com/windows/win32/direct3d12/shared-heaps
- https://learn.microsoft.com/windows/win32/api/memoryapi/nf-memoryapi-getwritewatch
- https://devblogs.microsoft.com/directx/agility-sdk-1-716-0-preview-recreate-at-gpuva/
- https://devblogs.microsoft.com/directx/agility-sdk-1-618/
- https://devblogs.microsoft.com/directx/preview-agility-sdk-1-710-0/
- https://devblogs.microsoft.com/directx/directx-bringing-console-level-developer-tools-to-windows/
- https://devblogs.microsoft.com/pix/pix-2501-30-preview/
- https://devblogs.microsoft.com/pix/pix-2509-25/
- https://devblogs.microsoft.com/pix/pix-2610-28/
- https://devblogs.microsoft.com/pix/pix-2611-19/
- https://devblogs.microsoft.com/pix/pix-and-id3d12manualwritetrackingresource/
- https://devblogs.microsoft.com/pix/known-issues/
- https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-MS-AGILITY-SDK-25-10-07-01.html
- https://www.techpowerup.com/331810/intel-releases-arc-gpu-graphics-drivers-101-6557-beta
- https://github.com/HansKristian-Work/vkd3d-proton (libs/vkd3d/device.c, libs/vkd3d/memory.c, tests/d3d12_win32_exclusive.c, tests/d3d12_descriptors.c)
- https://gpuopen.com/learn/get-the-most-out-of-smart-access-memory/
- https://gpuopen.com/learn/using-d3d12-heap-type-gpu-upload/
- https://therealmjp.github.io/posts/gpu-memory-pool/
- https://developer.nvidia.com/blog/optimizing-dx12-resource-uploads-to-the-gpu-using-cpu-visible-vram
- https://developer.nvidia.com/blog/advanced-api-performance-memory-and-resources
- https://github.com/GPUOpen-LibrariesAndSDKs/D3D12MemoryAllocator (include/D3D12MemAlloc.h)

---

## Appendix J. Where this repository translates title GPU addresses today (code survey)

*Original title: R10: Where this repository translates title GPU addresses today (read-only code survey)*

Read-only survey of the repository (excluding `.claude/worktrees`), file:line citations as of 2026-12-02. Two GPU
back ends exist: the Rust D3D12 layer (`d3d12/crates/vexport-gpu` plus the `vexport-shader` translator that emits DXIL)
and the C++ Vulkan device (`runtime/shims/d3d12_vulkan_device.cpp`, `runtime/src/*`). Nothing in the repository uses
`SetNextAllocationAddress` or `ID3D12DeviceTools`. `RecreateAtTier` and `ALLOW_WRITE_WATCH` appear only in the C++
Vulkan device's feature answers and tests.

### 1. Where title GPU addresses become host GPU addresses (Rust D3D12 layer)

**The model.** The title's D3D12 objects are emulated. A resource's "GPU address" is its CPU address
(`d3d12/crates/vexport-gpu/src/resource.rs:1-4`). `GetGPUVirtualAddress` returns `r.data()`, and in diagnostics builds it
warns when the value is above 40 bits (resource.rs:3944-3960). `CreatePlacedResourceX` at device slot 0x428
(`create_at_address`, resource.rs:3611-3640) just makes a view of the title's memory. Fences answer with the address of
their own value (fence.rs:187-190). Descriptor handles are plain addresses (descriptor.rs:1-2). Host copies sit at other
GPU addresses, so every place the host binds memory translates.

**Main lookup tables** (all in `d3d12/crates/vexport-gpu/src/shadow.rs`):
- Title buffers: `BUFFERS: RwLock<BTreeMap<(start, resource), Entry{end, shadow}>>` (7265-7280), filled by
  `register`/`unregister` (7438-7451).
- Memory outside buffer objects ("windows"): `LOOSE: RwLock<Windows>` (8502-8530), keyed by (start, len), with an `own`
  map and a `shared` name map. Windows are 4 MiB, or a finer grid via `VEXPORT_WINDOW_KB` (`WINDOW` 7722, `window()` 7735).
- Exact copies: `EXACT` (8761-8782), one copy per buffer view whose start is not on an element of its buffer's copy.
- Lookup functions: `find`, `find_any`, `peek`, `lookup` (7515-7700). `lookup` checks a per-thread cache first (`FOUND`,
  1024 slots, 7293-7330), then scans up to 64 `BTreeMap` entries under a read lock, then falls back to `loose`.
- The translation itself is linear and per copy: `Shadow::gpu(addr) = self.gpu + (addr - self.start)` (4673-4675);
  `offset()` adds an in-place bias (4740-4742). Module doc: "A title GPU address inside the buffer is the same offset in
  its copy" (shadow.rs:9-10).

**Measured lookup costs (from comments and docs):**
- Before the per-thread cache, `BUFFERS` lookups took 7% of the recording threads' time (shadow.rs:7293-7297).
- The window-answer cache (`VEXPORT_QUICK_FIND_WINDOWS`, off by default) is ported from a fork that saw 540,000 asks a
  frame, 89% answered without a lock, about 14 ms a frame saved (shadow.rs:7336-7348).
- Refreshes run about 8,500 a frame (shadow.rs:30-33); before the dirty-bitmask change 6,400 refreshes cost 21-54 ms on
  the submitting thread (shadow.rs:49).
- `exact` is asked about 3,500 times a frame and makes about 270 copies; an earlier version under one lock took the game
  from 14 fps to 4 (shadow.rs:8792-8800).
- `d3d12/docs/findings.md:19-21`: 36,000 list calls a frame, 400,000 descriptor slots looked at, 40,000 mirrored.

**Translation sites:**
- Root CBV/SRV/UAV: `root_view` uses `find(address,1)` then `gpu()` (draw.rs:2033-2053). A CBV whose host address is not
  256-aligned is copied to scratch (2049-2052). Root views have no size: a CBV is taken as 64 KiB, other views to the
  buffer's end (2025-2032). Root UAVs: draw.rs:3204-3240.
- SRV/UAV/CBV descriptors: the title's descriptor memory holds a 12-byte tag record `("vVIE", i, generation)`, not a real
  descriptor (descriptor.rs:1043-1060, `record` 1603-1611). Records can carry a CBV address (47 bits) or a placed-view
  address (40 bits; "placed memory is title memory, which lies below 1 TiB", descriptor.rs:1053-1060). Host views are built
  in descriptor/host.rs: `buffer_copy` (4016-4031), `buffer_srv_on` (4375-4420), `buffer_uav` (4497-4503),
  `constant_view` (4838-4887, refuses a host address not on 256 bytes at 4864-4869), `make_twinned` (4905-4918), exact
  copies (1849). Title code that copies records as bytes is hooked through `vexport-loader/src/descriptor_sites.rs:1-28`.
- Vertex and index views: `find_any` then `gpu()` and `left()` (draw.rs:2795-2830).
- ExecuteIndirect: argument and count buffers found with `find_any` (draw.rs:5438-5450), clamped by a compute pass into
  scratch (indirect.rs:1-30). Records hold no addresses: only draw, indexed draw, dispatch, mesh and console type 105
  signatures run; "signatures that change root arguments are dropped" (list.rs:2624-2632). Indirect `DispatchMeshX` is
  dropped (list.rs:2470-2487).
- CopyBufferRegion and CopyMemoryToMemoryX: `buffer_range` gives CPU pointers (list.rs:1254-1298, 2050-2075); `place_copy`
  copies between host copies on the card at the destination's offset (host/place.rs:316-360); otherwise a CPU memcpy at
  submission.
- write32/write64 (bottom-of-pipe writes) and query resolves: done by the CPU into title memory after the list runs
  (list.rs:2923-2940, `defer_write` 2997-3009). Queries return plausible values only (list.rs:2096-2140).
- Stream-out: no method in the list table (list.rs:3015-3080).
- Shader-visible title addresses: `USER_VIEW_ADDRESS` (a buffer view's title address, because console code reads
  addresses out of V#s), `USER_ROOT_ADDRESS` (a root view's title address), `USER_VIEW_BIAS` (0-15 byte bias of a raw
  view). Contract `vexport-shader/src/emit/shader.rs:106-131`; host `draw.rs:2645-2700`; translator `lower.rs:4338-4364`.
- Shaders that load 64-bit addresses from memory: the "title memory by address" page directory
  (`vexport-gpu/src/memory.rs:1-66`). `SLOT_MEMORY` (t254) is a directory of `MEMORY_PAGES = 1<<21` entries of two dwords,
  one per 64 KiB of title VA, holding (copy number | read-only bit, byte offset); it covers only title addresses below
  128 GiB. Copy n is heap slot base+n. Pages with no copy are recorded in `SLOT_FAULTS` (u253). Lowering
  (`Lower::memory`, lower.rs:4385-4466): page index = bits 16-39 of the address, clamped; each access costs one 8-byte raw
  load from the directory plus a dynamically indexed heap handle, plus a fault-note store when the page is missing. A BVH
  node costs one directory look, two for a 128-byte box node (emit/intersect.rs:11-13). Used only in compute shaders for
  the reasons in `RAW` (vexport-shader/src/resource.rs:51-57, `by_address` 884-895); other stages fail with a reason. Host
  side: a directory buffer, 64 MiB arenas of 64 KiB pages, at most 4,095 numbered copies and 3 GiB of pages
  (memory.rs:73-110), created with `shadow::by_address` (memory.rs:232-260, shadow.rs:8448-8500).
- Ray tracing: no DXR. The title's BVH builder (52 programs) and traversal run as translated compute through the
  directory (d3d12/docs/fork-ray-tracing.md:17-35, 83-104).
- List upload memory (`AllocateUploadMemory`) comes from arenas in [4 GiB, 2^37) so the directory can reach it
  (upload.rs:1-14, 60-68).
- Tiled page mappings: `CopyPageMappingsBatchX` is done on the CPU by remapping physical-page views (queue.rs:1406-1470,
  then xmem.rs `map_alias` 1545-1600).

**C++ Vulkan path, for comparison.** One rebase: `host = heap_base + console_va` (docs/d3d12_vulkan.md:1617-1660).
Title-chosen addresses go through the `TitleVaAliases` table (runtime/src/title_va_alias.h:1-60), applied to root views,
created views, table V#s, vertex and index views and BVH build addresses. A GPU pass rewrites V#s using range, backed,
key and ask tables (runtime/src/console_heap_gpu.h:1-25).

### 2. What cannot be done, or is done only approximately

- Pointers hidden inside memory: in the D3D12 layer only compute shaders get the directory path; pages are found one
  frame late through fault notes ("a page that is not there when a shader touches it is a lost access", memory.rs:28-32);
  the directory covers only below 128 GiB (emit/shader.rs:97-98). Five shadow-mask trace programs do not translate
  (fork-ray-tracing.md:128-131). Vulkan path: "A pointer the title hides elsewhere … is not seen by the layer and keeps
  the title's VA" (d3d12_vulkan.md:1833-1834).
- Indirect signatures that change root arguments or views are dropped (list.rs:2624-2632); indirect mesh dispatch dropped
  (list.rs:2470-2487).
- Root views have no size, so their length is guessed (draw.rs:2025-2032).
- Views not on an element of their copy need exact copies (shadow.rs:8782-8790).
- Raw views start on 16 bytes, hence the bias word (emit/shader.rs:120-126).
- CBVs not 256-aligned on the host are refused or copied to scratch (descriptor/host.rs:4864-4869, draw.rs:2049-2052).
- Queries are fake (list.rs:2096-2103); stream-out absent.
- Only ranges that draws are known to read are refreshed; buffers reached through directly indexed heaps keep what their
  first use copied (shadow.rs:13-16).
- Docs: "D3D12 cannot place a heap at an address of the title's choosing" (docs/unified_memory.md:50-53); the C++ PC
  proxy: "The PC has no call that puts a resource at a caller's address" (runtime/shims/d3d12_xs_device.cpp:5871-5874).

### 3. Where title CPU memory lives (vexport-hle xmem.rs)

- `address_range` (xmem.rs:74-87): 32-bit memory in [0, 4 GiB); otherwise [4 GiB, 2^40), or up to 2^(47-field) when the
  flags carry a field (up to 2^46, but no measured title call uses a field). Every measured `XMemVirtualAlloc` flag word is
  32-bit except 0x801 (40-bit range) (docs/xmem_exe_calls.md:42-51).
- `XMemVirtualAlloc` (89-205): `VirtualAlloc2` with `MEM_ADDRESS_REQUIREMENTS`. Reservations of 64 KiB pages become
  placeholders; other reservations get `MEM_WRITE_WATCH`; 2 MiB alignment for 2 MiB pages.
- `XMemAllocDefault` (non-32-bit) uses the host heap: "the host heap's addresses lie above 2^40, unlike the console's"
  (342-360); upload.rs:7-8 says the same of the process heap.
- The title's own D3D12 objects: heaps and descriptor heaps come from our allocator; committed resources from the title's
  allocator if one is registered, else ours (resource.rs:1090-1140). Those can lie above 2^40.
- Physical pages: each allocation is a section; pages are 64 KiB slices mapped into placeholders, "at more than one
  address if it likes" (xmem.rs:399-405). Every section also has a whole-section view at an address of ours
  (`Section::window`/`base`, 422-470). `map_alias` maps the same pages at a second address (1545-1600).
- Renderer port 1 maps the 32-bit heap again at an address of ours (port.rs:28-33).
- Vulkan path: stream pools are a CPU view paired with a 16-24 GiB GPU-only alias of the same pages
  (d3d12_vulkan.md:1764; runtime/src/title_window_plan.h:9-11).
- Addresses seen: the 32-bit graphics heap is 185 MB at 0x34310000 in every run, with the title's 174 MB buffer at
  0x34e10000 (port.rs:7-20); a test string uses 0xd9358fce0 (~54 GiB) (copystat.rs:455); the Vulkan port placed xmem
  ranges at [1, 4) GiB and [64, 448) GiB (docs/port_status.md:136-146).
- Against 2^44 and 64 KiB: everything `XMemVirtualAlloc` hands out is below 2^40 and 64 KiB granular. Title buffers
  placed inside need not start on 64 KiB ("a title buffer need not", shadow.rs:420-424). Host-heap blocks
  (`XMemAllocDefault`, our resource and heap memory) are above 2^40, not aligned, and not guaranteed below 2^44.

### 4. How host copies are created, and where a "create at address" hook would go

- `lookup` creation chain (shadow.rs:7590-7700): `port::place_for` or `inplace::place_for`/`one_copy_for` →
  `Shadow::placed` (4747-4760); `ro_bar_for` (1181); `pool::small::card_first_shared` (pool/small.rs:448); `card_for`
  (shadow.rs:959-972), a card side plus the CPU's side (`Card`, 442).
- Windows: `loose` (8582-8758) tries `window_mapped_for` (1403-1450), `ro_windows::alias_in` (shadow/ro_windows.rs:77),
  `card_first_shared_in_block`, and `window_room_for`/`uav_buffer` (~1460).
- By-address arenas: `by_address` (8448-8500).
- All copies funnel through `Shadow::new(buffer, data, gpu, start, len)` (definition 4808; call sites 4750, 7631, 7694,
  8479, 8679, 8742, 8852, ro_windows.rs:110, 331).
- `Create*` calls that would need the hook: host.rs `shared_buffer` CreateCommittedResource at 15709 (small ones placed in
  8 MiB pooled heaps first, 15678-15683); `mapped_card_buffer` (GPU_UPLOAD) 15818; `uav_buffer` (DEFAULT) 15873;
  `upload_buffer` 14102; pool/small.rs CreateHeap 326, CreatePlacedResource 386; placement.rs CreateHeap 148,
  `placed_buffer` CreatePlacedResource 180; inplace.rs `open` (OpenExistingHeapFromAddress/1, FromFileMapping, 299-308)
  and `place` (327-332); reserved textures tiles.rs:1097 and resource.rs:3214.
- What breaks a 1:1 identity mapping: pooled sub-allocation; two-sided copies (only the card side is GPU-visible);
  several overlapping copies of the same title range (a buffer copy, windows, shared or forwarded windows, exact copies,
  arena pages); in-place heaps opened from addresses we do not choose. The `find`/`refresh` lookups exist mainly to sync
  data, so they would remain even with matching addresses.

### 5. What the docs already say

- docs/unified_memory.md:46-53: D3D12 cannot place at title addresses; 63-67 and 487-492: shadPS4's
  `VK_EXT_map_memory_placed` (Vulkan only, "D3D12 has no equivalent").
- docs/port_plan.md:88-98 and 193-198: Vulkan capture-replay device addresses with "imports at heap base + address" and
  a heap base of 512 GiB; proposes "a per-64 KiB page directory of device addresses (or one sparse 2^40 mirror buffer)";
  reports that a 1 TiB sparse buffer was refused and imported memory cannot be sparse-bound. port_plan.md cites
  `L\src\title_memory.h` and port_status.md cites `runtime\src\title_memory.h`; neither file is in this tree or its git
  history.
- docs/d3d12_xs_console_abi.md:295-312: a sibling layer used `OpenExistingHeapFromAddress` (4095 MiB works, 4 GiB refused,
  `SEC_RESERVE` sections refused) and 64 KiB-aligned placed buffers.
- d3d12_vulkan.md:1688-1700 and 1836-1840: why the rebase arena exists: 97.6% of shaders truncate table pointers to 32
  bits; the BVH builder refuses addresses at or above 2^40 (around 1650-1680).
- RecreateAtTier and write-watch heaps: the C++ Vulkan device answers RecreateAtTier = NOT_SUPPORTED and
  ComputeOnlyWriteWatchSupported = FALSE (runtime/shims/d3d12_vulkan_device.cpp:20672-20678; d3d12_feature_compat.h:27-43);
  a test creates a committed buffer with `D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH` (runtime/test/d3d12_vulkan_device_test.cpp:3708-3709).
- docs/page_directory.md is about the RPF `0DRP` archive format, not GPU page tables. The only GPU-side mirror of the
  title's address space is the `SLOT_MEMORY` directory. Port 1 warns: "No tile mapping is ever made into this heap (that
  removes the device)" (port.rs:39-40).

---

