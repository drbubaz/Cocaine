//! Internal D3D12 compute combiner for `DLSS.Input.Bias.Current.Color.Mask` from the title's
//! `reactive` (`0xD8`) and/or `transparency_and_composition` (`0x108`) in
//! `FfxApiDispatchDescUpscale`. Writes the DLSS Programming Guide §3.15 binary mask
//! (`max(reactive, transparency_and_composition) >= 0.5 ? 1.0 : 0.0`) into a
//! pooled ring of `R8_UNORM` textures with proper `NON_PIXEL_SHADER_RESOURCE <-> UNORDERED_ACCESS`
//! barriers (zero `larp-shader` edits).
//!
//! Adapted from larp-more-better v0.7.0 (`crates/larp-gpu/src/dlss/mask_combine.rs`,
//! commit 862f596), GPL-3.0-or-later. Tequila runs it only when the title hands a
//! distinct transparency/composition mask; a reactive mask alone is bound as before.
//! `LARP_DLSS_MASK_COMBINE=0` (or `off`, `false`, `no`) binds the raw reactive mask.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

const GROUP: u32 = 8;
const RING: usize = 3;
const HEAPS: usize = 8;
const VIEWS: u32 = 3;
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const TRANSPARENCY_ALPHA: u32 = 1;
const NO_REACTIVE: u32 = 2;
const NO_TRANSPARENCY: u32 = 4;

const ROOT: &str = "RootConstants(num32BitConstants=7, b0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=1))";

const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint r_max_x;
    uint r_max_y;
    uint t_max_x;
    uint t_max_y;
    uint flags;
};
static const uint TRANSPARENCY_ALPHA = 1u;
static const uint NO_REACTIVE = 2u;
static const uint NO_TRANSPARENCY = 4u;
Texture2D<float4> reactive_in : register(t0);
Texture2D<float4> transparency_in : register(t1);
RWTexture2D<unorm float> mask_out : register(u0);

float clean_mask(float v)
{
    return isfinite(v) ? saturate(v) : 0.0;
}

[RootSignature(LARP_MASK_ROOT)]
[numthreads(8, 8, 1)]
void larp_dlss_mask_combine(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;
    uint2 rq = min(id.xy, uint2(r_max_x, r_max_y));
    uint2 tq = min(id.xy, uint2(t_max_x, t_max_y));
    float r = (flags & NO_REACTIVE) != 0u ? 0.0 : clean_mask(reactive_in.Load(int3(rq, 0)).x);
    float4 ts = transparency_in.Load(int3(tq, 0));
    float t = (flags & NO_TRANSPARENCY) != 0u ? 0.0 : clean_mask(ts.x);
    if ((flags & (TRANSPARENCY_ALPHA | NO_TRANSPARENCY)) == TRANSPARENCY_ALPHA)
        t = max(t, clean_mask(ts.w));
    mask_out[id.xy] = max(r, t) >= 0.5 ? 1.0 : 0.0;
}
"#;

/// Whether the combiner may run (`LARP_DLSS_MASK_COMBINE`, default on).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::renderopt::enabled_by_default("LARP_DLSS_MASK_COMBINE"))
}

pub(super) fn source() -> String {
    format!("#define LARP_MASK_ROOT \"{ROOT}\"\n{SOURCE}")
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

static MADE: OnceLock<Option<Pass>> = OnceLock::new();

struct RingPool {
    size: [u32; 2],
    next: usize,
    textures: [ID3D12Resource; RING],
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for RingPool {}
// SAFETY: as above.
unsafe impl Sync for RingPool {}

static POOL: Mutex<Option<Arc<RingPool>>> = Mutex::new(None);
struct Heaps(Vec<ID3D12DescriptorHeap>);
// SAFETY: D3D12 descriptor heaps are free-threaded when indexed round-robin.
unsafe impl Send for Heaps {}
static HEAP_LIST: Mutex<Heaps> = Mutex::new(Heaps(Vec::new()));
static NEXT_HEAP: AtomicUsize = AtomicUsize::new(0);

/// Retires pooled `R8_UNORM` mask textures via the host GPU fence when the last upscaler context goes.
pub(super) fn clear() {
    if let Some(old) = POOL.lock().unwrap_or_else(|e| e.into_inner()).take() {
        crate::host::retire(old);
    }
}

fn make_for_device(device: &ID3D12Device) -> Option<Pass> {
    let code = match crate::host::compile(&source(), s!("larp_dlss_mask_combine"), s!("cs_5_1")) {
        Ok(code) => code,
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: reactive/transparency mask combiner shader did not compile");
            return None;
        }
    };
    // SAFETY: bytecode contains embedded root signature.
    let made = unsafe {
        device
            .CreateRootSignature::<ID3D12RootSignature>(0, &code)
            .and_then(|root| {
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                };
                let pso = device.CreateComputePipelineState::<ID3D12PipelineState>(&desc)?;
                Ok(Pass { root, pso })
            })
    };
    match made {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: reactive/transparency mask combiner PSO was not made");
            None
        }
    }
}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    MADE.get_or_init(|| make_for_device(device)).as_ref()
}

/// Maps a mask texture's `DXGI_FORMAT` to `(srv_format, has_alpha_channel)`.
pub(super) fn srv_format_and_alpha(format: DXGI_FORMAT) -> Option<(DXGI_FORMAT, bool)> {
    Some(match format {
        DXGI_FORMAT_R8_TYPELESS | DXGI_FORMAT_R8_UNORM => (DXGI_FORMAT_R8_UNORM, false),
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_FLOAT => (DXGI_FORMAT_R16_FLOAT, false),
        DXGI_FORMAT_R16_UNORM => (DXGI_FORMAT_R16_UNORM, false),
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => (DXGI_FORMAT_R32_FLOAT, false),
        DXGI_FORMAT_R8G8_TYPELESS | DXGI_FORMAT_R8G8_UNORM => (DXGI_FORMAT_R8G8_UNORM, false),
        DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => (DXGI_FORMAT_R16G16_FLOAT, false),
        DXGI_FORMAT_R16G16_UNORM => (DXGI_FORMAT_R16G16_UNORM, false),
        DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => (DXGI_FORMAT_R32G32_FLOAT, false),
        DXGI_FORMAT_R11G11B10_FLOAT => (DXGI_FORMAT_R11G11B10_FLOAT, false),
        DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => (DXGI_FORMAT_R8G8B8A8_UNORM, true),
        DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => (DXGI_FORMAT_B8G8R8A8_UNORM, true),
        DXGI_FORMAT_R10G10B10A2_TYPELESS | DXGI_FORMAT_R10G10B10A2_UNORM => {
            (DXGI_FORMAT_R10G10B10A2_UNORM, true)
        }
        DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => {
            (DXGI_FORMAT_R16G16B16A16_FLOAT, true)
        }
        DXGI_FORMAT_R16G16B16A16_UNORM => (DXGI_FORMAT_R16G16B16A16_UNORM, true),
        DXGI_FORMAT_R32G32B32A32_TYPELESS | DXGI_FORMAT_R32G32B32A32_FLOAT => {
            (DXGI_FORMAT_R32G32B32A32_FLOAT, true)
        }
        _ => return None,
    })
}

fn valid_mask_desc(desc: &D3D12_RESOURCE_DESC) -> Option<(DXGI_FORMAT, bool, [u32; 2])> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize == 0
        || desc.SampleDesc.Count != 1
        || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
        || desc.Width == 0
        || desc.Width > u64::from(u32::MAX)
        || desc.Height == 0
    {
        return None;
    }
    let (fmt, has_alpha) = srv_format_and_alpha(desc.Format)?;
    Some((fmt, has_alpha, [desc.Width as u32, desc.Height]))
}

fn make_mask_texture(device: &ID3D12Device, size: [u32; 2], track_hostmem: bool) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    let _zone = larp_tracy::zone!("driver: mask texture made");
    // SAFETY: plain committed resource creation in REST (`NON_PIXEL_SHADER_RESOURCE`).
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, REST, None, &mut made) }.ok()?;
    let made = made?;
    if track_hostmem {
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
    }
    Some(made)
}

fn acquire_output(device: &ID3D12Device, alloc_size: [u32; 2]) -> Option<(ID3D12Resource, Option<Arc<RingPool>>)> {
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.as_mut()
        && existing.size[0] >= alloc_size[0]
        && existing.size[1] >= alloc_size[1]
    {
        let idx = existing.next % RING;
        if let Some(inner) = Arc::get_mut(existing) {
            inner.next = inner.next.wrapping_add(1);
            return Some((inner.textures[idx].clone(), None));
        }
        let tex = existing.textures[idx].clone();
        let next_idx = existing.next.wrapping_add(1);
        let updated = Arc::new(RingPool {
            size: existing.size,
            next: next_idx,
            textures: existing.textures.clone(),
        });
        *guard = Some(updated);
        return Some((tex, None));
    }
    drop(guard);

    let t0 = make_mask_texture(device, alloc_size, true)?;
    let t1 = make_mask_texture(device, alloc_size, true)?;
    let t2 = make_mask_texture(device, alloc_size, true)?;
    let fresh = Arc::new(RingPool {
        size: alloc_size,
        next: 1,
        textures: [t0.clone(), t1, t2],
    });
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let retired = guard.replace(fresh);
    Some((t0, retired))
}

fn acquire_heap(device: &ID3D12Device) -> Option<ID3D12DescriptorHeap> {
    let mut heaps = HEAP_LIST.lock().unwrap_or_else(|e| e.into_inner());
    while heaps.0.len() < HEAPS {
        // SAFETY: plain shader-visible CBV/SRV/UAV descriptor heap creation.
        let made = unsafe {
            device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .ok()?;
        crate::hostmem::descriptor_heap(device, &made);
        heaps.0.push(made);
    }
    Some(heaps.0[NEXT_HEAP.fetch_add(1, Ordering::Relaxed) % HEAPS].clone())
}

/// Dispatches the binary `max(reactive, transparency) >= 0.5` mask onto `raw_list` into `out_tex`
/// (assumed in `REST` on entry and returned to `REST` via UAV->SRV barrier on exit).
unsafe fn dispatch_into(
    device: &ID3D12Device,
    raw_list: &ID3D12GraphicsCommandList,
    pass: &Pass,
    heap: &ID3D12DescriptorHeap,
    reactive: Option<&ID3D12Resource>,
    transparency: Option<&ID3D12Resource>,
    out_tex: &ID3D12Resource,
    render: [u32; 2],
) -> bool {
    if render[0] == 0 || render[1] == 0 {
        return false;
    }
    let Some(present) = reactive.or(transparency) else { return false };
    let (reactive_in, transparency_in) = (reactive.unwrap_or(present), transparency.unwrap_or(present));
    // SAFETY: live D3D12 resources provided by caller.
    let (r_desc, t_desc) = unsafe { (reactive_in.GetDesc(), transparency_in.GetDesc()) };
    let Some((r_fmt, _, r_size)) = valid_mask_desc(&r_desc) else { return false };
    let Some((t_fmt, t_has_alpha, t_size)) = valid_mask_desc(&t_desc) else { return false };
    let flags = if t_has_alpha { TRANSPARENCY_ALPHA } else { 0 }
        | if reactive.is_none() { NO_REACTIVE } else { 0 }
        | if transparency.is_none() { NO_TRANSPARENCY } else { 0 };

    let words: [u32; 7] = [
        render[0],
        render[1],
        r_size[0] - 1,
        r_size[1] - 1,
        t_size[0] - 1,
        t_size[1] - 1,
        flags,
    ];

    // SAFETY: writing views into an exclusive round-robin descriptor heap slot and recording CS + barriers.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + i * step };
        let srv_desc = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        device.CreateShaderResourceView(Some(reactive_in), Some(&srv_desc(r_fmt)), at(0));
        device.CreateShaderResourceView(Some(transparency_in), Some(&srv_desc(t_fmt)), at(1));
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R8_UNORM,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        device.CreateUnorderedAccessView(Some(out_tex), None::<&ID3D12Resource>, Some(&uav_desc), at(2));

        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        raw_list.ResourceBarrier(&[crate::host::transition(out_tex, REST, uav)]);
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        raw_list.SetComputeRootSignature(&pass.root);
        raw_list.SetPipelineState(&pass.pso);
        raw_list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        raw_list.Dispatch(render[0].div_ceil(GROUP), render[1].div_ceil(GROUP), 1);
        raw_list.ResourceBarrier(&[crate::host::transition(out_tex, uav, REST)]);
    }
    true
}

/// Combines `reactive` (`0xD8`) and/or `transparency` (`0x108`) into a pooled binary `R8_UNORM` mask
/// texture on `list`, flushing any queued enhanced barriers on the inputs before dispatch, restoring
/// title recording state afterwards, and keeping the texture & heap alive on `list`.
pub(super) fn record(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    reactive: Option<&ID3D12Resource>,
    transparency: Option<&ID3D12Resource>,
    render: [u32; 2],
    alloc_render: [u32; 2],
) -> Option<*mut c_void> {
    if render[0] == 0 || render[1] == 0 || (reactive.is_none() && transparency.is_none()) {
        return None;
    }
    let host = crate::host::host()?;
    let device = &host.device;
    let pass = pass(device)?;
    let alloc_size = [alloc_render[0].max(render[0]), alloc_render[1].max(render[1])];
    let (out_tex, retired) = acquire_output(device, alloc_size)?;
    if let Some(old) = retired {
        crate::host::retire(old);
    }
    let heap = acquire_heap(device)?;
    crate::cardzones::own(list, "layer: DLSS reactive/transparency mask combine");
    // Flush queued input transitions (`title_transition`) before dispatching the
    // compute shader so release builds never sample inputs in their prior UAV/RT state.
    list.flush_pending_barriers();
    // SAFETY: `list` is open; `reactive` and `transparency` are now flushed into `NON_PIXEL_SHADER_RESOURCE`.
    let ok = unsafe { dispatch_into(device, &list.list, pass, &heap, reactive, transparency, &out_tex, render) };
    state.after_foreign(list);
    if !ok {
        return None;
    }
    let raw = out_tex.as_raw();
    list.keep(&out_tex);
    list.keep(&heap);
    Some(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_combiner_shader_compiles_and_maps_formats() {
        if let Err(e) = crate::host::compile(&source(), s!("larp_dlss_mask_combine"), s!("cs_5_1")) {
            panic!("mask combiner compile failed: {e}");
        }
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R8_UNORM), Some((DXGI_FORMAT_R8_UNORM, false)));
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R8_TYPELESS), Some((DXGI_FORMAT_R8_UNORM, false)));
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R16_FLOAT), Some((DXGI_FORMAT_R16_FLOAT, false)));
        assert_eq!(
            srv_format_and_alpha(DXGI_FORMAT_R8G8B8A8_TYPELESS),
            Some((DXGI_FORMAT_R8G8B8A8_UNORM, true))
        );
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_UNKNOWN), None);
    }

    #[test]
    fn mask_combiner_writes_a_binary_mask_from_one_or_both_inputs_on_d3d12() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap() };
        let device = device.unwrap();
        let pass = make_for_device(&device).expect("mask combiner PSO");

        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();
            let heaps: [ID3D12DescriptorHeap; 3] = std::array::from_fn(|_| {
                device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: VIEWS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .unwrap()
            });

            let make_tex = |fmt: DXGI_FORMAT, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut tex: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 4,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut tex,
                    )
                    .unwrap();
                tex.unwrap()
            };
            let reactive = make_tex(DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
            let transparency = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
            let outs: [ID3D12Resource; 3] = std::array::from_fn(|_| make_mask_texture(&device, [4, 1], false).unwrap());

            let make_buf = |heap_type: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut buf: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: size,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut buf,
                    )
                    .unwrap();
                buf.unwrap()
            };
            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, 1024, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback = make_buf(D3D12_HEAP_TYPE_READBACK, 2048, D3D12_RESOURCE_STATE_COPY_DEST);

            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
            slice.fill(0);
            slice[0..4].copy_from_slice(&[127, 200, 50, 128]);
            slice[512..528].copy_from_slice(&[
                100, 0, 0, 0,
                80, 0, 0, 40,
                10, 0, 0, 180,
                0, 0, 0, 0,
            ]);
            upload.Unmap(0, None);

            let copy_row = |dst: &ID3D12Resource, fmt: DXGI_FORMAT, offset: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(dst),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: offset,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: fmt,
                                Width: 4,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };
            copy_row(&reactive, DXGI_FORMAT_R8_UNORM, 0);
            copy_row(&transparency, DXGI_FORMAT_R8G8B8A8_UNORM, 512);
            list.ResourceBarrier(&[
                crate::host::transition(&reactive, D3D12_RESOURCE_STATE_COPY_DEST, REST),
                crate::host::transition(&transparency, D3D12_RESOURCE_STATE_COPY_DEST, REST),
            ]);

            let inputs = [
                (Some(&reactive), Some(&transparency)),
                (Some(&reactive), None),
                (None, Some(&transparency)),
            ];
            for (((r, t), heap), out_tex) in inputs.into_iter().zip(&heaps).zip(&outs) {
                assert!(dispatch_into(&device, &list, &pass, heap, r, t, out_tex, [4, 1]));
            }
            assert!(!dispatch_into(&device, &list, &pass, &heaps[0], None, None, &outs[0], [4, 1]));

            for (row, out_tex) in outs.iter().enumerate() {
                list.ResourceBarrier(&[crate::host::transition(out_tex, REST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let rb_dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: row as u64 * 512,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8_UNORM,
                                Width: 4,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let rb_src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(out_tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&rb_dst, 0, 0, 0, &rb_src, None);
            }
            list.Close().unwrap();

            let cmd: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }

            let mut out_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut out_ptr)).unwrap();
            let got = std::slice::from_raw_parts(out_ptr.cast::<u8>(), 2048);
            assert_eq!(&got[0..4], &[0, 255, 255, 255], "max(reactive, transparency r/a) thresholded at 0.5");
            assert_eq!(&got[512..516], &[0, 255, 0, 255], "reactive alone is thresholded too");
            assert_eq!(&got[1024..1028], &[0, 0, 255, 0], "transparency alone keeps its alpha and is thresholded");
            readback.Unmap(0, None);
        }
    }
}
