//! NVIDIA CPU-visible VRAM heaps for devices without native GPU_UPLOAD.
//! Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! LARP_CVV=1 opts in. Both query and creation are gated before loading NVAPI.

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
    D3D12_RANGE, D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATE_COMMON, ID3D12Device, ID3D12Heap, ID3D12Resource,
};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
use windows::core::{GUID, Interface, PCSTR, w};

/// Function IDs from NVIDIA's `nvapi_interface.h`.
const ID_INITIALIZE: u32 = 0x0150_E828;
const ID_QUERY_CPU_VISIBLE_VIDMEM: u32 = 0x2632_2BC3;
const ID_CREATE_HEAP2: u32 = 0x924B_E9D6;

/// `NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM` from `nvapi.h`.
const NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM: u32 = 1;

/// Stock non-ReBAR RTX 20/30 cards report 200-256 MiB of CVV; only treat CVV as a
/// Resizable-BAR-class mapped VRAM pool when the aperture exceeds 256 MiB.
pub(crate) const MIN_EXPANDED_BAR_BYTES: u64 = 256 << 20;

/// `NV_HEAP_PARAMS_V1` from `nvapi.h`.
#[repr(C)]
struct NvHeapParams {
    version: u32,
    nv_heap_flags: u32,
}

/// `MAKE_NVAPI_VERSION(NV_HEAP_PARAMS_V1, 1)`.
const NV_HEAP_PARAMS_VER1: u32 = (size_of::<NvHeapParams>() as u32) | (1 << 16);

const _: () = assert!(size_of::<NvHeapParams>() == 8);
const _: () = assert!(NV_HEAP_PARAMS_VER1 == 0x0001_0008);

type QueryInterfaceFn = unsafe extern "C" fn(u32) -> *mut c_void;
type InitializeFn = unsafe extern "C" fn() -> i32;
type QueryCvvFn = unsafe extern "C" fn(*mut c_void, *mut u64, *mut u64) -> i32;
type CreateHeap2Fn = unsafe extern "C" fn(
    *mut c_void,
    *const D3D12_HEAP_DESC,
    *const NvHeapParams,
    *const GUID,
    *mut *mut c_void,
) -> i32;

struct NvApi {
    query_cvv: QueryCvvFn,
    create_heap2: CreateHeap2Fn,
}

fn parse_env_bool(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

pub(crate) fn cvv_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_CVV").ok().as_deref().and_then(parse_env_bool) == Some(true))
}

/// Dynamically load `nvapi64.dll` from `System32`, initialise NVAPI once, and resolve the CVV
/// entry points. The module handle is intentionally kept loaded for the lifetime of the process.
fn api() -> Option<&'static NvApi> {
    static API: OnceLock<Option<NvApi>> = OnceLock::new();
    if !cvv_asked() {
        return None;
    }
    API.get_or_init(|| {
        // SAFETY: `LoadLibraryExW` with `LOAD_LIBRARY_SEARCH_SYSTEM32` and a NUL-terminated static
        // wide literal; `GetProcAddress` with a NUL-terminated ASCII literal. Function pointers are
        // checked for null before transmuting to the exact signatures published in `nvapi.h`.
        unsafe {
            let dll = LoadLibraryExW(w!("nvapi64.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
            let qi_raw = GetProcAddress(dll, PCSTR::from_raw(c"nvapi_QueryInterface".as_ptr().cast()))?;
            let qi = std::mem::transmute::<unsafe extern "system" fn() -> isize, QueryInterfaceFn>(qi_raw);

            let init_raw = qi(ID_INITIALIZE);
            let query_raw = qi(ID_QUERY_CPU_VISIBLE_VIDMEM);
            let heap2_raw = qi(ID_CREATE_HEAP2);
            if init_raw.is_null() || query_raw.is_null() || heap2_raw.is_null() {
                tracing::warn!("nvapi64.dll is missing required CVV entry points");
                return None;
            }
            let init = std::mem::transmute::<*mut c_void, InitializeFn>(init_raw);
            let init_status = init();
            if init_status != 0 {
                tracing::warn!(status = init_status, "NvAPI_Initialize failed");
                return None;
            }
            Some(NvApi {
                query_cvv: std::mem::transmute::<*mut c_void, QueryCvvFn>(query_raw),
                create_heap2: std::mem::transmute::<*mut c_void, CreateHeap2Fn>(heap2_raw),
            })
        }
    })
    .as_ref()
}

/// Align a requested byte size up to D3D12's 64 KiB placement alignment (at least one alignment unit).
fn heap_size_bytes(size: u64) -> Option<u64> {
    let align = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    size.max(1).checked_next_multiple_of(align)
}

/// Whether a reported CVV total represents an expanded BAR1 aperture (> 256 MiB).
pub(crate) fn has_expanded_bar(total: u64) -> bool {
    total > MIN_EXPANDED_BAR_BYTES
}

// Placement check adapted from larp-more-better v0.8.0 (GPL-3.0-or-later).
const CVV_VERIFY_PROBE_BYTES: u64 = 4 << 20;
const MIN_BAR1_RESERVE_BYTES: u64 = 32 << 20;

fn query_cvv(device: &ID3D12Device) -> Option<(u64, u64)> {
    let api = api()?;
    let (mut total, mut free) = (0, 0);
    // SAFETY: live device and two writable u64 out-parameters.
    let status = unsafe { (api.query_cvv)(device.as_raw(), &raw mut total, &raw mut free) };
    (status == 0 && total != 0).then_some((total, free))
}

/// Pure predicate verifying that an NVAPI CVV heap allocation of `alloc_bytes` genuinely landed in
/// local VRAM rather than being silently demoted to system memory (`NON_LOCAL`) by the driver.
pub(crate) fn verify_cvv_local_placement(
    alloc_bytes: u64,
    cvv_free_delta: Option<u64>,
    local_usage_delta: Option<i64>,
    nonlocal_usage_delta: Option<i64>,
) -> bool {
    let threshold = (alloc_bytes / 2).max(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT));
    let threshold_i64 = i64::try_from(threshold).unwrap_or(i64::MAX);
    let sysmem_spill = nonlocal_usage_delta.is_some_and(|nl| nl >= threshold_i64)
        && local_usage_delta.unwrap_or(0) < threshold_i64;
    let proven_local = cvv_free_delta.is_some_and(|d| d >= threshold)
        || local_usage_delta.is_some_and(|d| d >= threshold_i64);
    proven_local && !sysmem_spill
}

/// Confirm placement while the mapped UAV still owns its heap. A successful
/// custom L0 allocation alone does not establish that it landed in VRAM.
fn verify_cvv_heap_local_vram(device: &ID3D12Device, free: u64) -> Option<()> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    if free < MIN_BAR1_RESERVE_BYTES + CVV_VERIFY_PROBE_BYTES {
        return None;
    }
    let usage = || crate::host::host().filter(|h| h.device == *device).and_then(|h| h.video_memory());
    let before = usage();
    let heap = create_cpu_visible_heap(device, CVV_VERIFY_PROBE_BYTES).ok()?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: CVV_VERIFY_PROBE_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut placed: Option<ID3D12Resource> = None;
    let mut mapped = std::ptr::null_mut();
    let empty = D3D12_RANGE::default();
    // SAFETY: aligned placement within the probe heap, no CPU reads or writes.
    unsafe { device.CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut placed) }.ok()?;
    let buffer = placed?;
    // SAFETY: subresource zero of a live placed buffer, paired with Unmap below.
    unsafe { buffer.Map(0, Some(&empty), Some(&mut mapped)) }.ok()?;
    let bar = query_cvv(device).map(|(_, after)| free.saturating_sub(after));
    let after = usage();
    // SAFETY: the probe performed no writes.
    unsafe { buffer.Unmap(0, Some(&empty)) };
    let delta = |i: usize| Some(i64::try_from(after?[i]).ok()? - i64::try_from(before?[i]).ok()?);
    let (local, nonlocal) = (delta(1), delta(3));
    tracing::info!(?bar, ?local, ?nonlocal, "NVAPI CVV placement probe (bytes)");
    (!mapped.is_null() && verify_cvv_local_placement(CVV_VERIFY_PROBE_BYTES, bar, local, nonlocal)).then_some(())
}

/// One host device per process. Cache failures too, so a rejected probe
/// takes the staged upload path without allocating another heap each frame.
pub(crate) fn cpu_visible_vidmem(device: &ID3D12Device) -> Option<u64> {
    static TOTAL: OnceLock<Option<u64>> = OnceLock::new();
    *TOTAL.get_or_init(|| {
        let (total, free) = query_cvv(device)?;
        if has_expanded_bar(total) && verify_cvv_heap_local_vram(device, free).is_none() {
            tracing::warn!("NVAPI CVV local VRAM placement unconfirmed, using staged uploads");
            return None;
        }
        tracing::info!(total_mib = total >> 20, free_mib = free >> 20, "NVAPI CPU-visible vidmem");
        Some(total)
    })
}

/// Create a CPU-visible VRAM heap via `NvAPI_D3D12_CreateHeap2` (`CUSTOM` + `WRITE_COMBINE` + `L0`,
/// which honours `NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM` while permitting UAV + `COMMON`).
pub(crate) fn create_cpu_visible_heap(device: &ID3D12Device, size: u64) -> windows::core::Result<ID3D12Heap> {
    let api = api().ok_or_else(|| windows::core::Error::from(E_FAIL))?;
    let bytes = heap_size_bytes(size).ok_or_else(|| windows::core::Error::from(E_INVALIDARG))?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        Alignment: u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT),
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let params = NvHeapParams {
        version: NV_HEAP_PARAMS_VER1,
        nv_heap_flags: NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM,
    };
    let iid = ID3D12Heap::IID;
    let mut raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: `device.as_raw()` is a live `ID3D12Device`; `desc`, `params` and `iid` point to valid
    // structures for the duration of the call. On success (`status == 0` and non-null `raw`), NVAPI
    // returns an owning COM reference to `ID3D12Heap`, which `from_raw` adopts.
    let status = unsafe {
        (api.create_heap2)(
            device.as_raw(),
            &raw const desc,
            &raw const params,
            &raw const iid,
            &raw mut raw,
        )
    };
    if status != 0 || raw.is_null() {
        tracing::warn!(status, bytes, "NvAPI_D3D12_CreateHeap2 failed");
        return Err(windows::core::Error::from(E_FAIL));
    }
    // SAFETY: `raw` is a non-null owning `ID3D12Heap` COM pointer returned by `CreateHeap2`.
    Ok(unsafe { ID3D12Heap::from_raw(raw) })
}

/// The caller selects this backend only for an expanded BAR.
/// A placed buffer starts in COMMON and owns its heap through the last
/// GPU reference. The caller fills the write-combined mapping sequentially.
pub(crate) fn mapped_buffer(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Resource, *mut u8)> {
    const HEAP_KEY: GUID = GUID::from_u128(0x4f78_1c83_9b0a_4d62_a3f1_28e9_6c0d_5a11);
    if !has_expanded_bar(cpu_visible_vidmem(device)?) {
        return None;
    }
    let heap = create_cpu_visible_heap(device, desc.Width).ok()?;
    let mut buffer: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: placement at zero in an aligned heap. Attach its owning
    // reference before exposing the buffer, and request no CPU reads.
    unsafe {
        device
            .CreatePlacedResource(&heap, 0, desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
            .ok()?;
        let buffer = buffer?;
        buffer.SetPrivateDataInterface(&HEAP_KEY, &heap).ok()?;
        buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut data)).ok()?;
        if data.is_null() {
            return None;
        }
        // CVV uses a custom L0 description but consumes card memory.
        let reported = D3D12_HEAP_PROPERTIES {
            Type: windows::Win32::Graphics::Direct3D12::D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        crate::hostmem::committed(crate::hostmem::Pool::Upload, &reported, &buffer);
        Some((buffer, data.cast()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_params_layout_and_version_match_nvapi() {
        assert_eq!(size_of::<NvHeapParams>(), 8);
        assert_eq!(NV_HEAP_PARAMS_VER1, 0x0001_0008);
    }

    #[test]
    fn expanded_bar_requires_more_than_256_mib() {
        assert!(!has_expanded_bar(0));
        assert!(!has_expanded_bar(200 << 20));
        assert!(!has_expanded_bar(256 << 20));
        assert!(has_expanded_bar((256 << 20) + 1));
        assert!(has_expanded_bar(16 << 30));
    }

    #[test]
    fn heap_size_rounds_up_to_placement_alignment() {
        let align = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
        assert_eq!(heap_size_bytes(0), Some(align));
        assert_eq!(heap_size_bytes(1), Some(align));
        assert_eq!(heap_size_bytes(4096), Some(align));
        assert_eq!(heap_size_bytes(align), Some(align));
        assert_eq!(heap_size_bytes(align + 1), Some(2 * align));
        assert_eq!(heap_size_bytes(u64::MAX), None);
    }

    #[test]
    fn env_bool_parses_standard_tokens() {
        assert_eq!(parse_env_bool("1"), Some(true));
        assert_eq!(parse_env_bool("on"), Some(true));
        assert_eq!(parse_env_bool("0"), Some(false));
        assert_eq!(parse_env_bool("off"), Some(false));
        assert_eq!(parse_env_bool(""), None);
    }

    #[test]
    fn cvv_probe_requires_local_evidence_and_rejects_spill() {
        let verify = |bar, local, shared| verify_cvv_local_placement(CVV_VERIFY_PROBE_BYTES, bar, local, shared);
        assert_eq!(CVV_VERIFY_PROBE_BYTES, 4 << 20);
        assert!(verify(Some(2 << 20), None, None));
        assert!(verify(None, Some(4 << 20), Some(0)));
        assert!(!verify(None, None, None));
        assert!(!verify(Some(1 << 20), Some(-1), None));
        assert!(!verify(Some(4 << 20), Some(0), Some(4 << 20)));
    }
}
