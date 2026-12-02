//! Textures in place (`VEXPORT_INPLACE_TEXTURES`): which ones the decision takes, and, on the software adapter
//! and on the card where there is one, that a texture placed over title-like memory samples the same values as
//! the staged path (staging buffer, the console layout's detiling, a copy into a texture of the card's own),
//! sees the CPU's later writes with no upload, and that a copy into it lands in that memory. Synthetic memory
//! and texels only.

use super::*;
use vexport_formats::texture::{Dimension, Layout, Swizzle, Texture, TextureDesc};
use windows::Win32::Graphics::Dxgi::Common::*;

fn facts() -> TextureFacts {
    TextureFacts {
        two_d: true,
        levels: 1,
        layers: 1,
        samples: 1,
        written: false,
        planes: 1,
        linear: true,
        block: 1,
        depth_format: false,
        aliased: false,
        start: 0x7_0000_0000,
    }
}

/// The subset: one 2D level, one layer, one sample, linear, not compressed, no depth format, no aliasing view,
/// on a 64 KiB line; every other texture keeps its upload.
#[test]
fn only_one_linear_2d_level_is_taken() {
    assert_eq!(texture_shape(&facts()), Ok(()));
    let not = |change: &dyn Fn(&mut TextureFacts)| {
        let mut f = facts();
        change(&mut f);
        texture_shape(&f)
    };
    assert_eq!(not(&|f| f.written = true), Err(NotInPlace::Written));
    assert_eq!(not(&|f| f.two_d = false), Err(NotInPlace::Shape));
    assert_eq!(not(&|f| f.levels = 2), Err(NotInPlace::Shape));
    assert_eq!(
        not(&|f| f.levels = 0),
        Err(NotInPlace::Shape),
        "0 levels: a whole chain"
    );
    assert_eq!(not(&|f| f.layers = 6), Err(NotInPlace::Shape));
    assert_eq!(not(&|f| f.samples = 4), Err(NotInPlace::Shape));
    assert_eq!(not(&|f| f.linear = false), Err(NotInPlace::Tiled));
    assert_eq!(not(&|f| f.planes = 2), Err(NotInPlace::Tiled));
    assert_eq!(
        not(&|f| f.planes = 0),
        Err(NotInPlace::Tiled),
        "no console layout"
    );
    assert_eq!(not(&|f| f.block = 4), Err(NotInPlace::Compressed));
    assert_eq!(
        not(&|f| f.depth_format = true),
        Err(NotInPlace::DepthFormat)
    );
    assert_eq!(not(&|f| f.aliased = true), Err(NotInPlace::Aliased));
    assert_eq!(not(&|f| f.start += 0x1000), Err(NotInPlace::Unaligned));
    assert_eq!(not(&|f| f.start = 0), Err(NotInPlace::Unaligned));
}

/// Rows match only with the same pitch, row bytes and rows, and the host's last byte inside the console's.
#[test]
fn rows_match_only_when_pitch_rows_and_row_bytes_agree() {
    // 100 texels of 4 bytes: 400 bytes a row, a pitch of 512, 37 rows.
    let console = (512, 37, 512 * 37, 400);
    assert!(rows_match(console, (512, 37, 400, 512 * 36 + 400)));
    assert!(
        !rows_match(console, (768, 37, 400, 768 * 36 + 400)),
        "another pitch"
    );
    assert!(
        !rows_match(console, (512, 36, 400, 512 * 35 + 400)),
        "other rows"
    );
    assert!(
        !rows_match(console, (512, 37, 200, 512 * 36 + 200)),
        "another element size, the same pitch"
    );
    assert!(
        !rows_match(console, (512, 37, 400, 512 * 37 + 1)),
        "past the console's bytes"
    );
    assert!(!rows_match((0, 0, 0, 0), (0, 0, 0, 0)), "no console layout");
}

/// With `VEXPORT_INPLACE` unset (as in tests) nothing is placed and nothing counted, whatever the shape: the
/// switch off changes nothing.
#[test]
fn nothing_is_placed_with_inplace_off() {
    assert_eq!(level(), 0, "VEXPORT_INPLACE is not set for tests");
    let before: Vec<u64> = TEXTURES.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    assert!(
        texture_for(
            Ok(()),
            0x7_0000_0000,
            &desc,
            (256, 64, 256 * 64, 256),
            D3D12_RESOURCE_STATE_COMMON
        )
        .is_none()
    );
    assert!(
        texture_for(
            Err(NotInPlace::Tiled),
            0x7_0000_0000,
            &desc,
            (0, 0, 0, 0),
            D3D12_RESOURCE_STATE_COMMON
        )
        .is_none()
    );
    let after: Vec<u64> = TEXTURES.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    assert_eq!(before, after);
}

/// The first adapter that is not the software one: the card. `None` without one.
fn card() -> Option<ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::*;
    // SAFETY: plain DXGI queries and device creation.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let mut i = 0;
        while let Ok(adapter) = factory.EnumAdapters1(i) {
            i += 1;
            let desc = adapter.GetDesc1().ok()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_ok() {
                let name = String::from_utf16_lossy(&desc.Description);
                eprintln!(
                    "textures in place: the card is {}",
                    name.trim_end_matches('\0')
                );
                return device;
            }
        }
        None
    }
}

/// The console's linear layout of one 2D level.
fn console(format: DXGI_FORMAT, width: u32, height: u32) -> Option<Layout> {
    let t = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width,
        height,
        depth_or_array: 1,
        mips: 1,
        format: format.0 as u32,
        samples: 1,
        swizzle: Swizzle::LINEAR,
    })
    .ok()?;
    let [plane] = &t.planes[..] else { return None };
    Some(plane.layout.clone())
}

/// What [`place_texture`] takes of a console layout: pitch and a row of texels in bytes, rows, bytes.
fn console_rows(l: &Layout) -> (u64, u32, u64, u64) {
    let mip = &l.mips[0];
    let e = u64::from(l.desc.element_bytes);
    (
        u64::from(mip.pitch) * e,
        mip.rows,
        l.size,
        u64::from(mip.width) * e,
    )
}

fn texture_desc(format: DXGI_FORMAT, width: u32, height: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    }
}

/// One rounding explains every measured row, or none is taken.
#[test]
fn one_rounding_must_explain_every_row() {
    let rows = |align: u64| {
        [4u64, 132, 256, 400, 1028].map(|row| (row, Some(row.next_multiple_of(align))))
    };
    assert_eq!(alignment_of(&rows(128)), Some(128));
    assert_eq!(alignment_of(&rows(256)), Some(256));
    let mut odd = rows(128).to_vec();
    odd[2].1 = Some(384);
    assert_eq!(alignment_of(&odd), None, "a row 128 would not round so");
    let mut missing = rows(256).to_vec();
    missing[0].1 = None;
    assert_eq!(alignment_of(&missing), None, "a row not measured");
    assert_eq!(alignment_of(&[]), None);
}

/// The console's linear pitch (rows to 256 bytes) is the device's (rows to `align`) for the rows the 256 is
/// what `align` gives: every row at 256, rows of 128 * odd + up to 128 not at 128.
#[test]
fn console_pitch_against_the_devices() {
    let l = console(DXGI_FORMAT_R8_UNORM, 33, 4).unwrap();
    let (pitch, rows, size, row) = console_rows(&l);
    assert_eq!((pitch, rows, row), (256, 4, 33));
    let host = |align: u64| {
        let p = row.next_multiple_of(align);
        (p, rows, row, p * 3 + row)
    };
    assert!(rows_match((pitch, rows, size, row), host(256)));
    assert!(
        !rows_match((pitch, rows, size, row), host(128)),
        "33 bytes: 128 on the software adapter"
    );
    let l = console(DXGI_FORMAT_R8G8B8A8_UNORM, 100, 4).unwrap();
    let (pitch, rows, size, row) = console_rows(&l);
    let p = row.next_multiple_of(128);
    assert!(
        rows_match((pitch, rows, size, row), (p, rows, row, p * 3 + row)),
        "400 bytes: 512 either way"
    );
}

#[test]
fn warp_rows_of_row_major_textures_are_measured() {
    let _turn = crate::indirect::tests::warp_turn();
    let Some(device) = tests::warp() else { return };
    if device.cast::<ID3D12Device13>().is_err() {
        return;
    }
    let align = row_major_alignment(&device);
    eprintln!("textures in place (software adapter): rows rounded up to {align:?} bytes");
    assert!(align.is_some());
}

/// A compute shader that writes, for every texel, what `Load` reads and (for float formats) what a bilinear
/// `SampleLevel` reads between texels, 32 bytes a texel.
struct Sampler {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Sampler {
    fn new(device: &ID3D12Device, uint: bool) -> Sampler {
        let kind = if uint { "uint4" } else { "float4" };
        let sample = if uint {
            "uint4(0, 0, 0, 0)"
        } else {
            "t.SampleLevel(s, (float2(id.xy) + float2(0.3, 0.7)) / float2(W, H), 0)"
        };
        let source = format!(
            "#define RS \"RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0)), UAV(u0), \
             StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)\"\n\
             cbuffer C : register(b0) {{ uint W; uint H; uint P0; uint P1; }};\n\
             Texture2D<{kind}> t : register(t0);\n\
             SamplerState s : register(s0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             [RootSignature(RS)]\n\
             [numthreads(8, 8, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) {{\n\
               if (id.x >= W || id.y >= H) return;\n\
               uint i = (id.y * W + id.x) * 32;\n\
               o.Store4(i, asuint(t.Load(int3(id.xy, 0))));\n\
               o.Store4(i + 16, asuint({sample}));\n\
             }}\n"
        );
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; then the blob's own bytes, which hold the root
        // signature too.
        unsafe {
            let compiled = D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("texture_in_place"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            );
            if compiled.is_err() {
                let text = errors.map(|e| {
                    String::from_utf8_lossy(std::slice::from_raw_parts(
                        e.GetBufferPointer().cast::<u8>(),
                        e.GetBufferSize(),
                    ))
                    .into_owned()
                });
                panic!("the sampling shader does not compile: {text:?}");
            }
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).unwrap();
            let pso = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            Sampler { root, pso }
        }
    }

    /// What the shader reads of `texture` (in `state`, left there), 32 bytes a texel.
    fn read(
        &self,
        rig: &mut Rig,
        texture: &ID3D12Resource,
        state: D3D12_RESOURCE_STATES,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let device = rig.device.clone();
        let size = u64::from(width) * u64::from(height) * 32;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of objects of the test's own; the list names live objects.
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut out,
                )
                .unwrap();
            let out = out.unwrap();
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            device.CreateShaderResourceView(
                texture,
                None,
                views.GetCPUDescriptorHandleForHeapStart(),
            );
            let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            rig.run(|list| {
                list.SetDescriptorHeaps(&[Some(views.clone())]);
                list.SetComputeRootSignature(&self.root);
                list.SetPipelineState(&self.pso);
                list.SetComputeRoot32BitConstants(0, 4, [width, height, 0, 0].as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, views.GetGPUDescriptorHandleForHeapStart());
                list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
                if state != read {
                    list.ResourceBarrier(&[crate::host::transition(texture, state, read)]);
                }
                list.Dispatch(width.div_ceil(8), height.div_ceil(8), 1);
                if state != read {
                    list.ResourceBarrier(&[crate::host::transition(texture, read, state)]);
                }
            })
            .unwrap();
            rig.fetch(&out, 0, size as usize).unwrap()
        }
    }
}

/// The staged path: the memory detiled by its console layout into a staging buffer laid out as the host
/// texture's footprint, copied into a texture of the card's own, left for shaders to read.
fn staged(rig: &mut Rig, l: &Layout, memory: &[u8], desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
    let device = rig.device.clone();
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut total) = (0u32, 0u64);
    // SAFETY: plain creation and a mapping of the test's own; the copy names live objects.
    unsafe {
        device.GetCopyableFootprints(
            desc,
            0,
            1,
            0,
            Some(&mut footprint),
            Some(&mut rows),
            None,
            Some(&mut total),
        );
        let default = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &default,
                D3D12_HEAP_FLAG_NONE,
                desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut texture,
            )
            .unwrap();
        let texture = texture.unwrap();
        let upload = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &upload,
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(total, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buffer,
            )
            .unwrap();
        let buffer = buffer.unwrap();
        let mut data = std::ptr::null_mut();
        buffer.Map(0, None, Some(&mut data)).unwrap();
        let linear = std::slice::from_raw_parts_mut(data.cast::<u8>(), total as usize);
        let pitch = footprint.Footprint.RowPitch as usize;
        // As `Staging::detile`: the last row is not padded to its pitch.
        let len = (pitch * rows as usize).min(total as usize);
        l.detile(
            memory,
            0,
            0,
            &mut linear[..len],
            pitch,
            pitch * rows as usize,
        )
        .unwrap();
        buffer.Unmap(0, None);
        rig.run(|list| {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint,
                },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.ResourceBarrier(&[crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        })
        .unwrap();
        texture
    }
}

/// Title-like memory: private, committed, read-write and write-watched, as `xmem` makes the title's heaps.
struct Memory(*mut u8, usize);

impl Memory {
    fn new(bytes: usize) -> Memory {
        // SAFETY: an allocation of the test's own.
        let at = unsafe {
            mem::VirtualAlloc(
                std::ptr::null(),
                bytes,
                mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH,
                mem::PAGE_READWRITE,
            )
        };
        assert!(!at.is_null());
        Memory(at.cast(), bytes)
    }

    fn bytes(&self) -> &mut [u8] {
        // SAFETY: the allocation, committed whole.
        unsafe { std::slice::from_raw_parts_mut(self.0, self.1) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // The heap lets go of the pages a moment after its last reference (`warp_a_title_buffer_in_place...`).
        for _ in 0..500 {
            // SAFETY: the test's own allocation.
            if unsafe { mem::VirtualFree(self.0.cast(), 0, mem::MEM_RELEASE) } != 0 {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}

/// On `device`: for each format and size, a texture placed over title-like memory filled in the console's
/// linear layout samples (Load, and bilinear SampleLevel for float formats) what the staged path's texture
/// samples; then the CPU writes texels and the placed texture shows them at the next submission with no upload
/// (the staged one, not uploaded again, does not); then a copy into the placed texture lands in the memory.
/// False if the device has no row-major sampling or no `ID3D12Device13` (nothing asserted then).
fn samples_as_staged_on(device: &ID3D12Device, name: &str) -> bool {
    if device.cast::<ID3D12Device13>().is_err() {
        eprintln!(
            "textures in place ({name}): no ID3D12Device13, parts of an allocation cannot be opened"
        );
        return false;
    }
    if !samples_row_major(device) {
        eprintln!(
            "textures in place ({name}): CrossAdapterRowMajorTextureSupported is false: the subset is empty there"
        );
        let memory = Memory::new(4 * K64);
        let l = console(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 16).unwrap();
        let placed = place_texture(
            device,
            memory.0 as u64,
            &texture_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 16),
            console_rows(&l),
            256,
            D3D12_RESOURCE_STATE_COMMON,
        );
        assert!(
            matches!(placed, Err(NotPlaced::Unsupported)),
            "{placed:?}",
            placed = placed.as_ref().err()
        );
        return false;
    }
    let align = row_major_alignment(device)
        .unwrap_or_else(|| panic!("{name}: no one rounding of row-major rows"));
    eprintln!("textures in place ({name}): rows rounded up to {align} bytes");
    let mut rig = Rig::new(device).unwrap();
    let floats = Sampler::new(device, false);
    let uints = Sampler::new(device, true);
    let cases = [
        (DXGI_FORMAT_R8G8B8A8_UNORM, 100, 37, false),
        (DXGI_FORMAT_B8G8R8A8_UNORM, 64, 64, false),
        (DXGI_FORMAT_R8_UNORM, 33, 20, false),
        (DXGI_FORMAT_R8_UNORM, 256, 20, false),
        (DXGI_FORMAT_R16G16_FLOAT, 70, 9, false),
        (DXGI_FORMAT_R16G16_FLOAT, 64, 9, false),
        (DXGI_FORMAT_R32_UINT, 1000, 3, true),
        (DXGI_FORMAT_R32G32B32A32_UINT, 17, 5, true),
        (DXGI_FORMAT_R32G32B32A32_UINT, 16, 5, true),
        (DXGI_FORMAT_R16G16B16A16_UNORM, 257, 2, false),
        (DXGI_FORMAT_R16G16B16A16_UNORM, 32, 4, false),
    ];
    let (mut taken, mut refused) = (0, 0);
    for (format, width, height, uint) in cases {
        let l = console(format, width, height).unwrap();
        let rows = console_rows(&l);
        if rows.3.next_multiple_of(align) != rows.0 {
            // The device's rows are not the console's: turned down, a host copy instead.
            let memory = Memory::new((l.size as usize).next_multiple_of(K64));
            let placed = place_texture(
                device,
                memory.0 as u64,
                &texture_desc(format, width, height),
                rows,
                align,
                D3D12_RESOURCE_STATE_COMMON,
            );
            assert!(
                matches!(placed, Err(NotPlaced::Rows)),
                "{name}: format {} {width}x{height}",
                format.0
            );
            refused += 1;
            continue;
        }
        taken += 1;
        let memory = Memory::new((l.size as usize).next_multiple_of(K64) + K64);
        // Texels of every byte value, padding too (as title memory has it); floats kept finite.
        for (i, b) in memory.bytes().iter_mut().enumerate() {
            *b = (i as u32).wrapping_mul(2_654_435_761).rotate_right(13) as u8;
        }
        if format == DXGI_FORMAT_R16G16_FLOAT {
            for half in memory.bytes().chunks_exact_mut(2) {
                half[1] &= 0x3b;
            }
        }
        let desc = texture_desc(format, width, height);
        let placed = place_texture(
            device,
            memory.0 as u64,
            &desc,
            rows,
            align,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .unwrap_or_else(|e| {
            panic!(
                "{name}: format {} {width}x{height} not placed: {e:?}",
                format.0
            )
        });
        assert!(
            placed.bytes >= l.size.next_multiple_of(K64 as u64)
                && placed.bytes.is_multiple_of(K64 as u64)
        );
        let staged_texture = staged(&mut rig, &l, &memory.bytes()[..l.size as usize], &desc);
        let sampler = if uint { &uints } else { &floats };
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let in_place = sampler.read(
            &mut rig,
            &placed.texture,
            D3D12_RESOURCE_STATE_COMMON,
            width,
            height,
        );
        let from_staging = sampler.read(&mut rig, &staged_texture, read, width, height);
        let differ = in_place
            .chunks_exact(32)
            .zip(from_staging.chunks_exact(32))
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            differ, 0,
            "{name}: format {} {width}x{height}: {differ} texels sample otherwise in place",
            format.0
        );
        // The CPU writes the first and last texels; the next submission sees them in place.
        let element = l.desc.element_bytes as usize;
        let last = (height as usize - 1) * rows.0 as usize + (width as usize - 1) * element;
        let before = (memory.bytes()[0], memory.bytes()[last]);
        for at in [0, last] {
            for b in &mut memory.bytes()[at..at + element] {
                *b ^= 0x15;
            }
        }
        let again = sampler.read(
            &mut rig,
            &placed.texture,
            D3D12_RESOURCE_STATE_COMMON,
            width,
            height,
        );
        let texels = width as usize * height as usize;
        assert_ne!(
            again[..16],
            in_place[..16],
            "{name}: format {}: the CPU's write is not seen in place",
            format.0
        );
        assert_ne!(
            again[(texels - 1) * 32..(texels - 1) * 32 + 16],
            in_place[(texels - 1) * 32..(texels - 1) * 32 + 16]
        );
        let stale = sampler.read(&mut rig, &staged_texture, read, width, height);
        assert_eq!(
            stale[..16],
            from_staging[..16],
            "the staged texture is not uploaded again"
        );
        // And what the staged path shows once it is uploaded again is what the placed one shows now.
        let fresh = staged(&mut rig, &l, &memory.bytes()[..l.size as usize], &desc);
        let fresh = sampler.read(&mut rig, &fresh, read, width, height);
        assert!(
            again
                .chunks_exact(32)
                .zip(fresh.chunks_exact(32))
                .all(|(a, b)| a == b),
            "{name}: format {}",
            format.0
        );
        assert_ne!((memory.bytes()[0], memory.bytes()[last]), before);
        drop(placed);
    }
    // A copy into the placed texture writes the title's memory, in its rows.
    assert!(taken >= 5, "{name}: {taken} taken");
    let (format, width, height) = (DXGI_FORMAT_R8G8B8A8_UNORM, 64, 6);
    let l = console(format, width, height).unwrap();
    let rows = console_rows(&l);
    let memory = Memory::new(K64);
    memory.bytes().fill(0x11);
    let placed = place_texture(
        device,
        memory.0 as u64,
        &texture_desc(format, width, height),
        rows,
        align,
        D3D12_RESOURCE_STATE_COMMON,
    )
    .unwrap();
    let texels: Vec<u8> = (0..rows.0 as usize * height as usize)
        .map(|i| (i % 251) as u8)
        .collect();
    let upload = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: objects and a mapping of the test's own; the copy names live objects.
    unsafe {
        device
            .CreateCommittedResource(
                &upload,
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(texels.len() as u64, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buffer,
            )
            .unwrap();
        let buffer = buffer.unwrap();
        let mut data = std::ptr::null_mut();
        buffer.Map(0, None, Some(&mut data)).unwrap();
        std::ptr::copy_nonoverlapping(texels.as_ptr(), data.cast::<u8>(), texels.len());
        buffer.Unmap(0, None);
        let texture = placed.texture.clone();
        rig.run(|list| {
            list.ResourceBarrier(&[crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: width,
                    Height: height,
                    Depth: 1,
                    RowPitch: rows.0 as u32,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint,
                },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.ResourceBarrier(&[crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        })
        .unwrap();
    }
    let bytes = memory.bytes();
    for y in 0..height as usize {
        let row = &bytes[y * rows.0 as usize..][..rows.3 as usize];
        assert_eq!(
            row,
            &texels[y * rows.0 as usize..][..rows.3 as usize],
            "{name}: row {y} of the copy is not in the memory"
        );
    }
    drop(placed);
    eprintln!(
        "textures in place ({name}): {taken} textures sample alike in place and staged, {refused} turned down by their rows; CPU writes seen; copies land in memory"
    );
    true
}

#[test]
fn warp_a_texture_in_place_samples_as_the_staged_path() {
    let _turn = crate::indirect::tests::warp_turn();
    let Some(device) = tests::warp() else { return };
    samples_as_staged_on(&device, "software adapter");
}

/// The same on the card, where there is one (skipped without): what the subset needs of its driver.
#[test]
fn card_a_texture_in_place_samples_as_the_staged_path() {
    let _turn = crate::indirect::tests::warp_turn();
    let Some(device) = card() else {
        eprintln!("textures in place: no card, skipped");
        return;
    };
    if device.cast::<ID3D12Device13>().is_ok() {
        // Copies out of a row-major texture are allowed whether or not shaders may sample it.
        eprintln!(
            "textures in place (card): rows rounded up to {:?} bytes",
            row_major_alignment(&device)
        );
    }
    samples_as_staged_on(&device, "card");
}
