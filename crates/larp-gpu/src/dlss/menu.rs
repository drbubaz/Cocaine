//! Bilinear pass for stale RR guides, adapted from VODKA #4251 (GPL-3.0-or-later).
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{Interface, s};

use super::sanitize;
use crate::host::HostList;

fn plain_for(on: bool, gap: Option<u64>) -> bool {
    on && gap.is_some_and(|age| age <= 3600)
}

pub(super) fn enabled(gap: Option<u64>) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    plain_for(*ON.get_or_init(|| crate::renderopt::enabled_by_default("LARP_RR_MENU_PLAIN")), gap)
}

const UPSCALE_SOURCE: &str = r#"
cbuffer Params : register(b0) {
    uint g_width;
    uint g_height;
    uint g_src_width;
    uint g_src_height;
};

Texture2D<float4> g_src : register(t0);
RWTexture2D<float4> g_dst : register(u0);

float4 at(int2 p) {
    int2 q = clamp(p, int2(0, 0), int2((int)g_src_width - 1, (int)g_src_height - 1));
    float4 c = g_src.Load(int3(q, 0));
    // A NaN or infinity stays out of the picture.
    return float4(
        (c.r > 0.0) ? min(c.r, 65000.0) : 0.0,
        (c.g > 0.0) ? min(c.g, 65000.0) : 0.0,
        (c.b > 0.0) ? min(c.b, 65000.0) : 0.0,
        saturate(c.a));
}

[RootSignature("RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0), UAV(u0))")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_width || tid.y >= g_height) {
        return;
    }
    float2 p = (float2(tid.xy) + 0.5) * float2(g_src_width, g_src_height) / float2(g_width, g_height) - 0.5;
    int2 i = int2(floor(p));
    float2 f = p - float2(i);
    float4 top = lerp(at(i), at(i + int2(1, 0)), f.x);
    float4 bottom = lerp(at(i + int2(0, 1)), at(i + int2(1, 1)), f.x);
    g_dst[tid.xy] = lerp(top, bottom, f.y);
}
"#;

static PASS: OnceLock<Option<sanitize::Pass>> = OnceLock::new();

fn pass(device: &ID3D12Device) -> Option<&'static sanitize::Pass> {
    PASS.get_or_init(|| {
        let code = crate::host::compile(UPSCALE_SOURCE, s!("main"), s!("cs_5_1"))
            .map_err(|e| tracing::warn!(%e, "DLSS menu shader compilation failed")).ok()?;
        sanitize::make_pass(device, &code)
    }).as_ref()
}

/// `LARP_RR_PLAIN_AHEAD` (default on): makes the pass on a thread of its own
/// at the title's upscaler context. The first frame that needed it, one of a
/// camera cut or a menu's end, held its recording for 11 ms to make it.
pub(super) fn make_ahead() {
    static ASKED: AtomicBool = AtomicBool::new(false);
    if !crate::rr::asked()
        || !crate::renderopt::enabled_by_default("LARP_RR_PLAIN_AHEAD")
        || ASKED.swap(true, Relaxed)
    {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    let device = host.device.clone();
    // Without the thread the first frame that needs the pass makes it.
    _ = crate::pipeline::worker_builder().name("larp-rr-plain".into()).spawn(move || _ = pass(&device));
}

/// Records [`UPSCALE_SOURCE`] from `color`'s `render` corner (viewed as
/// `color_format`) into `output`'s `upscale` corner. Whether it was
/// recorded; the caller restores the title's bindings after it.
pub(super) fn plain_upscale(
    list: &HostList,
    color: &ID3D12Resource,
    color_format: DXGI_FORMAT,
    output: *mut c_void,
    render: [u32; 2],
    upscale: [u32; 2],
) -> bool {
    if render.contains(&0) || upscale.contains(&0) {
        return false;
    }
    // SAFETY: the host texture of the title's output, alive through this call.
    let Some(output) = (unsafe { ID3D12Resource::from_raw_borrowed(&output) }) else { return false };
    let Some(host) = crate::host::host() else { return false };
    let Some(pass) = pass(&host.device) else { return false };
    // SAFETY: a live resource.
    let (src, dst) = unsafe { (color.GetDesc(), output.GetDesc()) };
    let out_format = dst.Format;
    let fits = |desc: &D3D12_RESOURCE_DESC, size: [u32; 2]| {
        desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.DepthOrArraySize == 1
            && desc.SampleDesc.Count == 1 && desc.Width >= u64::from(size[0]) && desc.Height >= size[1]
    };
    if !fits(&src, render) || !fits(&dst, upscale)
        || src.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        || !dst.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        || crate::rr::typeless(out_format.0 as u32) || crate::rr::typeless(color_format.0 as u32)
        || !usable(&host.device, out_format, true)
        || !usable(&host.device, color_format, false)
    {
        return false;
    }
    let params: [u32; 4] = [upscale[0], upscale[1], render[0], render[1]];
    // The list owns this pair through completion. Do not overwrite views
    // still referenced by a previously submitted or concurrently recorded list.
    // SAFETY: ordinary creation of a two-entry shader-visible heap.
    let Ok(heap) = (unsafe {
        host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }) else { return false };
    crate::hostmem::descriptor_heap(&host.device, &heap);
    list.keep(&heap);
    // SAFETY: live heap and device.
    let (start, step) = unsafe {
        (heap.GetCPUDescriptorHandleForHeapStart().ptr,
            host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize)
    };
    let cpu = |at: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + at * step };
    let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: color_format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let write = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: out_format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    list.flush_pending_barriers();
    list.note_gpu_work();
    crate::cardzones::own(list, "layer: plain upscale of a frame Ray Reconstruction cannot take");
    let l = &list.list;
    // SAFETY: an open list; slots of our heap; the title's colour and output
    // live through the list, in the states the upscalers read and write them
    // in; the list pins the heap and the pass owns the pipeline.
    unsafe {
        host.device.CreateShaderResourceView(color, Some(&read), cpu(0));
        host.device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&write), cpu(1));
        l.SetDescriptorHeaps(&[Some(heap.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pso);
        l.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        l.Dispatch(upscale[0].div_ceil(8), upscale[1].div_ceil(8), 1);
    }
    true
}

fn usable(device: &ID3D12Device, format: DXGI_FORMAT, write: bool) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: plain format support query with the matching structure.
    if unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32)
    }.is_err() {
        return false;
    }
    if write {
        support.Support1.contains(D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW)
            && support.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
    } else {
        support.Support1.contains(D3D12_FORMAT_SUPPORT1_SHADER_LOAD)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rr_menu_requires_a_short_stale_gap() {
        assert!(plain_for(true, Some(5)));
        assert!(plain_for(true, Some(3600)));
        assert!(!plain_for(true, Some(3601)));
        assert!(!plain_for(true, None));
        assert!(!plain_for(false, Some(5)));
    }

    #[test]
    fn rr_menu_bilinear_shader_compiles() {
        let code = crate::host::compile(UPSCALE_SOURCE, s!("main"), s!("cs_5_1")).unwrap();
        assert!(code.len() > 64);
    }
}
