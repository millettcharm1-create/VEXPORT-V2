//! Vexport: the title's interface drawn smaller (`VEXPORT_UI_SCALE`), each part of it kept by its own edge, nothing
//! of it cut.
//!
//! The title lays its whole interface over the finished frame with one full-screen triangle (`crate::fg`'s
//! interface composite). Asked for on 2026-12-01 at a 1920x1080 output: the HUD, the minimap and the vehicle's name
//! card covered much of the picture, and the title's own UI resolution (its settings file) changed nothing. Drawn
//! into a smaller viewport the interface shrank whole about the middle, and the minimap and the bars came away from
//! their corners; drawn in nine pieces, each toward its own corner, a box across the middle (a loading tip) was cut
//! apart at the lines between the pieces.
//!
//! So, where the composite is drawn ([`scaled`]):
//! 1. the composite is drawn twice into two textures of ours, one cleared to transparent black and one to white:
//!    over black it leaves the interface's colour times its cover, over white that plus what shows through, so the
//!    two give the interface's colour and cover whatever blending the title asks for;
//! 2. `columns` and `rows` mark each column and each row of the picture that holds any of the interface;
//! 3. `place` lays out each side: every pixel shrinks by the scale, and the room that frees goes to the empty
//!    columns (rows) nearest the middle of the picture, so what is at an edge stays at that edge and anything that
//!    lies across the middle shrinks whole, uncut (a column with any of the interface is never stretched);
//! 4. a full-screen pass draws the interface so laid out over the frame, blended as the title's would be.
//!
//! Not measured yet. `VEXPORT_UI_ANCHOR=middle` (one smaller viewport about the middle) or `corners` (the nine
//! pieces) are the earlier ways, drawn in `crate::draw` without this.

use std::sync::Mutex;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::HostList;

const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=2)), RootConstants(num32BitConstants=4, b0), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
Texture2D<float4> black : register(t0);
Texture2D<float4> white : register(t1);
RWStructuredBuffer<uint> used : register(u0);
RWStructuredBuffer<float> edge : register(u1);
cbuffer Sizes : register(b0) { uint W; uint H; float SCALE; uint UNUSED; };
SamplerState smooth_ : register(s0);

// How much of the interface covers a pixel: over white, 1 minus what of the white still shows; or its colour.
float cover(uint2 p) {
    float3 b = black[p].rgb;
    float3 w = white[p].rgb;
    float a = 1.0 - dot(w - b, float3(1.0, 1.0, 1.0) / 3.0);
    return max(a, max(b.r, max(b.g, b.b)));
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void columns(uint3 id : SV_DispatchThreadID) {
    if (id.x >= W) return;
    uint found = 0;
    for (uint y = 0; y < H; y++) {
        if (cover(uint2(id.x, y)) > 0.02) { found = 1; break; }
    }
    used[id.x] = found;
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void rows(uint3 id : SV_DispatchThreadID) {
    if (id.x >= H) return;
    uint found = 0;
    for (uint x = 0; x < W; x++) {
        if (cover(uint2(x, id.x)) > 0.02) { found = 1; break; }
    }
    used[W + id.x] = found;
}

// One side of n pixels, their marks from `at` in `used`: where each of their n + 1 edges lands, from `base` in `edge`.
// Every pixel is SCALE wide; the room that frees goes to the empty pixels nearest the middle, at most MOST more
// each; room none of them could take is split before and after (the whole then shrinks about the middle).
#define MOST 3.0
void side(uint n, uint at, uint base) {
    float room = (1.0 - SCALE) * n;
    for (uint i = 0; i <= n; i++) edge[base + i] = 0.0;
    int middle = int(n / 2);
    for (uint k = 0; k < 2 * n && room > 0.0; k++) {
        int i = middle + ((k & 1) != 0 ? -int((k + 1) / 2) : int(k / 2));
        if (i < 0 || i >= int(n)) continue;
        if (used[at + i] == 0) {
            float give = min(room, MOST);
            edge[base + i + 1] = give;
            room -= give;
        }
    }
    float x = room * 0.5;
    edge[base] = x;
    for (uint j = 0; j < n; j++) {
        x += SCALE + edge[base + j + 1];
        edge[base + j + 1] = x;
    }
}

[RootSignature(RS)]
[numthreads(2, 1, 1)]
void place(uint3 id : SV_DispatchThreadID) {
    if (id.x == 0) side(W, 0, 0);
    else side(H, W, W + 1);
}

// Where on its side, in the interface as the title drew it, the screen's x comes from; -1 outside.
float from(uint n, uint base, float x) {
    if (x < edge[base] || x >= edge[base + n]) return -1.0;
    uint lo = 0;
    uint hi = n;
    while (hi - lo > 1) {
        uint mid = (lo + hi) / 2;
        if (edge[base + mid] <= x) lo = mid; else hi = mid;
    }
    float a = edge[base + lo];
    float b = edge[base + lo + 1];
    return lo + (x - a) / max(b - a, 1e-6);
}

struct V { float4 at : SV_Position; };

[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    float2 uv = float2((id << 1) & 2, id & 2);
    V v;
    v.at = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}

// The interface, premultiplied: blended (one, one minus its cover) over the frame.
[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    float x = from(W, 0, v.at.x);
    float y = from(H, W + 1, v.at.y);
    if (x < 0.0 || y < 0.0) return float4(0, 0, 0, 0);
    float2 uv = float2(x, y) / float2(W, H);
    float3 b = black.SampleLevel(smooth_, uv, 0).rgb;
    float3 w = white.SampleLevel(smooth_, uv, 0).rgb;
    float a = saturate(1.0 - dot(w - b, float3(1.0, 1.0, 1.0) / 3.0));
    return float4(b, a);
}
"#;

/// The passes, and the textures, buffers and views for one size and format of the picture.
struct Scaler {
    root: ID3D12RootSignature,
    columns: ID3D12PipelineState,
    rows: ID3D12PipelineState,
    place: ID3D12PipelineState,
    draw: ID3D12PipelineState,
    size: [u32; 2],
    format: DXGI_FORMAT,
    black: ID3D12Resource,
    white: ID3D12Resource,
    _used: ID3D12Resource,
    _edge: ID3D12Resource,
    views: ID3D12DescriptorHeap,
    /// Whether the two textures are render targets now (else shader resources).
    targets: bool,
}

// SAFETY: D3D12 objects are free-threaded; the scaler is used under its lock.
unsafe impl Send for Scaler {}

/// The scaler for the picture's size and format, and the ones before it, kept a while: a frame in flight may still
/// read them.
static SCALER: Mutex<(Option<Scaler>, Vec<Scaler>)> = Mutex::new((None, Vec::new()));

fn texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
            &mut made,
        )?
    };
    made.ok_or_else(windows::core::Error::empty)
}

fn buffer(device: &ID3D12Device, bytes: u64) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a buffer.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut made,
        )?
    };
    made.ok_or_else(windows::core::Error::empty)
}

impl Scaler {
    fn new(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> windows::core::Result<Scaler> {
        let code = |entry, target| crate::host::compile(SOURCE, entry, target);
        let (columns, rows, place, vs, ps) = (
            code(s!("columns"), s!("cs_5_1"))?,
            code(s!("rows"), s!("cs_5_1"))?,
            code(s!("place"), s!("cs_5_1"))?,
            code(s!("vs"), s!("vs_5_1"))?,
            code(s!("ps"), s!("ps_5_1"))?,
        );
        let bytecode = |b: &Vec<u8>| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
        // SAFETY: the root signature is inside the shaders; plain creations, the code alive through them.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &columns)?;
            let compute = |b: &Vec<u8>| -> windows::core::Result<ID3D12PipelineState> {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: bytecode(b),
                    ..Default::default()
                })
            };
            let (columns, rows, place) = (compute(&columns)?, compute(&rows)?, compute(&place)?);
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: bytecode(&vs),
                PS: bytecode(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            desc.BlendState.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                SrcBlend: D3D12_BLEND_ONE,
                DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOp: D3D12_BLEND_OP_ADD,
                SrcBlendAlpha: D3D12_BLEND_ONE,
                DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOpAlpha: D3D12_BLEND_OP_ADD,
                RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                ..Default::default()
            };
            let draw = device.CreateGraphicsPipelineState(&desc)?;
            let black = texture(device, size, format)?;
            let white = texture(device, size, format)?;
            let sides = u64::from(size[0] + size[1]);
            let used = buffer(device, sides * 4)?;
            let edge = buffer(device, (sides + 2) * 4)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = views.GetCPUDescriptorHandleForHeapStart();
            let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + i * step };
            for (i, t) in [&black, &white].into_iter().enumerate() {
                let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                };
                device.CreateShaderResourceView(Some(t), Some(&srv), at(i));
            }
            for (i, (b, count)) in [(&used, sides), (&edge, sides + 2)].into_iter().enumerate() {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_UNKNOWN,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: count as u32,
                            StructureByteStride: 4,
                            CounterOffsetInBytes: 0,
                            Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                        },
                    },
                };
                device.CreateUnorderedAccessView(Some(b), None::<&ID3D12Resource>, Some(&uav), at(2 + i));
            }
            Ok(Scaler {
                root,
                columns,
                rows,
                place,
                draw,
                size,
                format,
                black,
                white,
                _used: used,
                _edge: edge,
                views,
                targets: true,
            })
        }
    }

    fn transition(&mut self, list: &ID3D12GraphicsCommandList, targets: bool) {
        if self.targets == targets {
            return;
        }
        let shader = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let (before, after) =
            if targets { (shader, D3D12_RESOURCE_STATE_RENDER_TARGET) } else { (D3D12_RESOURCE_STATE_RENDER_TARGET, shader) };
        let barriers = [
            crate::host::transition(&self.black, before, after),
            crate::host::transition(&self.white, before, after),
        ];
        // SAFETY: an open list; live textures in the state named.
        unsafe { list.ResourceBarrier(&barriers) };
        self.targets = targets;
    }
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Draws the interface composite smaller, each part by its own edge (the module's steps). `size` and `format`: the
/// title's target, which is bound with its viewports now, as are the composite's pipeline and arguments;
/// `draw_title` draws the composite as the title asked; `restore` binds the title's targets, viewports and
/// scissors again. False (nothing recorded) when the passes cannot be made: the caller draws the composite as it is.
pub(crate) fn scaled(
    list: &HostList,
    size: [u32; 2],
    format: DXGI_FORMAT,
    scale: f32,
    draw_title: &dyn Fn(),
    restore: &mut dyn FnMut(),
) -> bool {
    let Some(host) = crate::host::host() else { return false };
    let mut held = SCALER.lock().unwrap_or_else(|e| e.into_inner());
    let (now, before) = &mut *held;
    if now.as_ref().is_none_or(|s| s.size != size || s.format != format) {
        match Scaler::new(&host.device, size, format) {
            Ok(made) => {
                tracing::info!(?size, format = format.0, "the interface drawn smaller: passes made (VEXPORT_UI_SCALE)");
                if let Some(old) = now.replace(made) {
                    before.push(old);
                    if before.len() > 2 {
                        before.remove(0);
                    }
                }
            }
            Err(e) => {
                static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !TOLD.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!(error = %e, "the interface drawn smaller: the passes could not be made; it is drawn as it is");
                }
                return false;
            }
        }
    }
    let Some(s) = now.as_mut() else { return false };
    let l = &list.list;
    let full_viewport = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: size[0] as f32,
        Height: size[1] as f32,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let full_rect = RECT { left: 0, top: 0, right: size[0] as i32, bottom: size[1] as i32 };
    let constants: [u32; 4] = [size[0], size[1], scale.to_bits(), 0];
    // 1. The composite over transparent black and over white, with the title's pipeline and arguments as bound.
    s.transition(l, true);
    for (texture, clear) in [(&s.black, [0.0f32, 0.0, 0.0, 0.0]), (&s.white, [1.0f32, 1.0, 1.0, 1.0])] {
        let rtv = host.rtv(Some(texture), None);
        // SAFETY: an open list; our live texture as the one target.
        unsafe {
            l.ClearRenderTargetView(rtv, &clear, None);
            l.OMSetRenderTargets(1, Some(&rtv), false, None);
            l.RSSetViewports(&[full_viewport]);
            l.RSSetScissorRects(&[full_rect]);
        }
        draw_title();
    }
    s.transition(l, false);
    // 2. and 3. Which columns and rows hold any of it, and where each lands.
    // SAFETY: an open list; our own heap, root signature, pipelines and views.
    unsafe {
        let table = s.views.GetGPUDescriptorHandleForHeapStart();
        l.SetDescriptorHeaps(&[Some(s.views.clone())]);
        l.SetComputeRootSignature(&s.root);
        l.SetComputeRootDescriptorTable(0, table);
        l.SetComputeRoot32BitConstants(1, 4, constants.as_ptr().cast(), 0);
        l.SetPipelineState(&s.columns);
        l.Dispatch(size[0].div_ceil(64), 1, 1);
        l.SetPipelineState(&s.rows);
        l.Dispatch(size[1].div_ceil(64), 1, 1);
    }
    uav_barrier(l);
    // SAFETY: as above.
    unsafe {
        l.SetPipelineState(&s.place);
        l.Dispatch(1, 1, 1);
    }
    uav_barrier(l);
    // 4. Over the frame: the title's target bound again, then our pass.
    restore();
    // SAFETY: as above; the title's target is bound.
    unsafe {
        l.SetDescriptorHeaps(&[Some(s.views.clone())]);
        l.SetGraphicsRootSignature(&s.root);
        l.SetGraphicsRootDescriptorTable(0, s.views.GetGPUDescriptorHandleForHeapStart());
        l.SetGraphicsRoot32BitConstants(1, 4, constants.as_ptr().cast(), 0);
        l.SetPipelineState(&s.draw);
        l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        l.RSSetViewports(&[full_viewport]);
        l.RSSetScissorRects(&[full_rect]);
        l.DrawInstanced(3, 1, 0, 0);
    }
    true
}

#[cfg(test)]
mod tests {
    use windows::core::s;

    /// Every pass compiles with the compiler the runtime uses: a mistake would only show in the game, as the
    /// interface drawn as it is.
    #[test]
    fn the_passes_compile() {
        for (entry, target) in [
            (s!("columns"), s!("cs_5_1")),
            (s!("rows"), s!("cs_5_1")),
            (s!("place"), s!("cs_5_1")),
            (s!("vs"), s!("vs_5_1")),
            (s!("ps"), s!("ps_5_1")),
        ] {
            use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
            use windows::Win32::Graphics::Direct3D::ID3DBlob;
            let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
            // SAFETY: the source and names live through the call; the out pointers are ours.
            let made = unsafe {
                D3DCompile(
                    super::SOURCE.as_ptr().cast(),
                    super::SOURCE.len(),
                    s!("ui_scale"),
                    None,
                    None,
                    entry,
                    target,
                    0,
                    0,
                    &mut code,
                    Some(&mut errors),
                )
            };
            // SAFETY: a blob's own bytes; the names are NUL-terminated literals.
            let said = errors.map(|e| unsafe {
                String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize()))
                    .into_owned()
            });
            let name = unsafe { entry.to_string() }.unwrap_or_default();
            assert!(made.is_ok() && code.is_some(), "{name}: {}", said.unwrap_or_default());
        }
    }
}
