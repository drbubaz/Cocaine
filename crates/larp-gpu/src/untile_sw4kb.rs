//! Host-only streamed texture utility. This shader does not enter guest translation or the PSO catalog.
//! Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use larp_formats::texture::{Dimension, Layout, Swizzle};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Result;

use crate::host::transition;

const MIN_BYTES: u64 = 256 << 10;
const GROUP_WIDTH: u32 = 64;

static GPU_MIPS: AtomicU64 = AtomicU64::new(0);
static GPU_BYTES: AtomicU64 = AtomicU64::new(0);
static CPU_MIPS: AtomicU64 = AtomicU64::new(0);

#[inline(never)]
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("LARP_GPU_UNTILE_SW4KB").as_deref() == Ok("1"))
}

pub(crate) fn cpu_mips(count: u64) {
    CPU_MIPS.fetch_add(count, Relaxed);
}

#[inline(never)]
pub(crate) fn log_counts() {
    let gpu_untiled_mips = GPU_MIPS.load(Relaxed);
    let gpu_untiled_bytes = GPU_BYTES.load(Relaxed);
    let cpu_fallback_mips = CPU_MIPS.load(Relaxed);
    if gpu_untiled_mips != 0 || cpu_fallback_mips != 0 {
        tracing::info!(
            gpu_untiled_mips,
            gpu_untiled_bytes,
            cpu_fallback_mips,
            "streamed mip untile"
        );
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Constants {
    width: u32,
    height: u32,
    pitch_blocks: u32,
    element_bytes: u32,
    row_pitch: u32,
    x_shift: u32,
    y_shift: u32,
    x_mask: u32,
    y_mask: u32,
    tail_x: u32,
    tail_y: u32,
}

// The CPU layout keeps its swizzle axes private. These are the X bits
// of GFX10 thin Standard 256-byte microtiles, followed by Y,X,Y,X.
// All remaining bits above the element size belong to Y. The readback
// test compares each element size and tail against Layout::detile.
fn address(layout: &Layout, level: u32, slice: u32) -> Option<(u64, u64, u32, u32)> {
    let d = &layout.desc;
    if d.dimension != Dimension::Tex2d
        || d.swizzle != Swizzle::SW_4KB_S
        || d.samples != 1
        || layout.thick
        || slice >= layout.slices
        || !layout.addressable()
        || layout.alignment != 4096
    {
        return None;
    }
    let x_mask = match d.element_bytes {
        1 => 0xa0f,
        2 => 0xa8e,
        4 => 0xa8c,
        8 => 0xac8,
        16 => 0xac0,
        _ => return None,
    };
    let y_mask = 0xfff ^ x_mask ^ (d.element_bytes - 1);
    let mip = layout.mips.get(level as usize)?;
    let offset = u64::from(slice) * layout.slice_size + mip.offset;
    let size = if mip.tail.is_some() {
        layout.alignment
    } else {
        u64::from(mip.pitch) * u64::from(mip.rows) * u64::from(d.element_bytes)
    };
    Some((offset, size, x_mask, y_mask))
}

pub(crate) struct Mip {
    pub(crate) subresource: u32,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    source: std::ops::Range<usize>,
    constants: Constants,
    staged_offset: u64,
}

impl Mip {
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub(crate) fn new(
        layout: &Layout,
        level: u32,
        slice: u32,
        read_offset: u64,
        read_len: usize,
        subresource: u32,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        rows: u32,
        row_bytes: u64,
    ) -> Option<Self> {
        if row_bytes.checked_mul(u64::from(rows))? < MIN_BYTES {
            return None;
        }
        Self::plan(
            layout,
            level,
            slice,
            read_offset,
            read_len,
            subresource,
            footprint,
            rows,
            row_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plan(
        layout: &Layout,
        level: u32,
        slice: u32,
        read_offset: u64,
        read_len: usize,
        subresource: u32,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        rows: u32,
        row_bytes: u64,
    ) -> Option<Self> {
        let (offset, size, x_mask, y_mask) = address(layout, level, slice)?;
        let [x_shift, y_shift, _] = layout.block.map(u32::trailing_zeros);
        let mip = layout.mips.get(level as usize)?;
        let pitch_blocks = mip.pitch >> x_shift;
        let (tail_x, tail_y) = mip.tail.map_or((0, 0), |t| (t.x, t.y));
        let element_bytes = layout.desc.element_bytes;
        let row_pitch = footprint.Footprint.RowPitch;
        if rows != mip.height
            || footprint.Footprint.Depth != 1
            || row_bytes != u64::from(mip.width) * u64::from(element_bytes)
            || row_bytes > u64::from(row_pitch)
            || !row_pitch.is_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
            || (row_pitch / 16).div_ceil(GROUP_WIDTH) > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION
            || rows.checked_mul(row_pitch).is_none()
            || size > u64::from(u32::MAX)
        {
            return None;
        }
        let start = usize::try_from(offset.checked_sub(read_offset)?).ok()?;
        let end = start.checked_add(usize::try_from(size).ok()?)?;
        if end > read_len {
            return None;
        }
        Some(Self {
            subresource,
            footprint,
            source: start..end,
            staged_offset: 0,
            constants: Constants {
                width: mip.width,
                height: mip.height,
                pitch_blocks,
                element_bytes,
                row_pitch,
                x_shift,
                y_shift,
                x_mask,
                y_mask,
                tail_x,
                tail_y,
            },
        })
    }

    fn output_len(&self) -> u64 {
        u64::from(self.constants.height) * u64::from(self.constants.row_pitch)
    }

    fn texel_bytes(&self) -> u64 {
        u64::from(self.constants.width) * u64::from(self.constants.height) * u64::from(self.constants.element_bytes)
    }
}

struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Pipeline {
    fn new(device: &ID3D12Device) -> Result<Self> {
        let cs = crate::host::compile(
            include_str!("untile_sw4kb.hlsl"),
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )?;
        let params = [
            crate::host::root_param_constants(0, (size_of::<Constants>() / 4) as u32),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        let root = crate::host::root_signature_from_params(device, &params)?;
        // SAFETY: the pipeline description borrows the live signature and bytecode.
        unsafe {
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cs.as_ptr().cast(),
                    BytecodeLength: cs.len(),
                },
                ..Default::default()
            })?;
            Ok(Self { root, pso })
        }
    }

    unsafe fn dispatch(&self, list: &ID3D12GraphicsCommandList, constants: &Constants, source: u64, output: u64) {
        // SAFETY: source and output are live buffers in SRV and UAV states,
        // and the plan bounds every shader access to these bindings.
        unsafe {
            list.SetComputeRoot32BitConstants(
                0,
                (size_of::<Constants>() / 4) as u32,
                std::ptr::from_ref(constants).cast(),
                0,
            );
            list.SetComputeRootShaderResourceView(1, source);
            list.SetComputeRootUnorderedAccessView(2, output);
            list.Dispatch((constants.row_pitch / 16).div_ceil(GROUP_WIDTH), constants.height, 1);
        }
    }

    /// Records the same dispatch and barriers for the runtime and readback test.
    unsafe fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        staged: &ID3D12Resource,
        output: &ID3D12Resource,
        mips: &[Mip],
        initial: D3D12_RESOURCE_STATES,
    ) {
        // SAFETY: buffers are live, their initial states match the transitions,
        // and all mip plans refer to disjoint output footprints.
        unsafe {
            list.ResourceBarrier(&[transition(
                staged,
                initial,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            let source_address = staged.GetGPUVirtualAddress();
            let output_address = output.GetGPUVirtualAddress();
            for mip in mips {
                self.dispatch(
                    list,
                    &mip.constants,
                    source_address + mip.staged_offset,
                    output_address + mip.footprint.Offset,
                );
            }
            // The transition orders the disjoint footprints' UAV writes before copy.
            list.ResourceBarrier(&[transition(
                output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
    }
}

struct PackedMips {
    upload_len: u64,
    output_len: u64,
    mips: Vec<Mip>,
}

impl PackedMips {
    fn new(mut mips: Vec<Mip>) -> Option<Self> {
        if mips.is_empty() {
            return None;
        }
        let (mut upload_len, mut output_len) = (0u64, 0u64);
        for mip in &mut mips {
            mip.staged_offset = upload_len;
            // Each source is a complete set of 4 KiB tiles.
            upload_len = upload_len.checked_add(mip.source.len() as u64)?;
            mip.footprint.Offset =
                output_len.checked_next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT))?;
            output_len = mip.footprint.Offset.checked_add(mip.output_len())?;
        }
        Some(Self {
            upload_len,
            output_len,
            mips,
        })
    }

    /// The mapped destination has at least upload_len writable bytes.
    unsafe fn fill_upload(&self, at: *mut u8, bytes: &[u8]) {
        for mip in &self.mips {
            let src = &bytes[mip.source.clone()];
            // SAFETY: offsets pack disjoint mip ranges into the allocated upload region.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), at.add(mip.staged_offset as usize), src.len()) };
        }
    }

    /// Records the upload-to-scratch copy and dispatches used by both the
    /// runtime and hardware proof. Buffers must survive queue completion.
    unsafe fn record(
        &self,
        pipeline: &Pipeline,
        list: &ID3D12GraphicsCommandList,
        upload: Option<(&ID3D12Resource, u64)>,
        scratch: (&ID3D12Resource, &ID3D12Resource),
    ) {
        let (staged, output) = scratch;
        // SAFETY: the caller holds the packed upload and both scratch buffers.
        unsafe {
            let initial = if let Some((upload, offset)) = upload {
                list.CopyBufferRegion(staged, 0, upload, offset, self.upload_len);
                D3D12_RESOURCE_STATE_COPY_DEST
            } else {
                // CVV staging is already resident and populated by the CPU.
                D3D12_RESOURCE_STATE_COMMON
            };
            pipeline.record(list, staged, output, &self.mips, initial);
        }
    }
}

/// Holds the packed upload and compute buffers through the direct queue fence.
pub struct Batch {
    pipeline: Arc<Pipeline>,
    upload: Option<(ID3D12Resource, u64)>,
    staged: ID3D12Resource,
    output: ID3D12Resource,
    packed: PackedMips,
}

impl Batch {
    #[inline(never)]
    pub(crate) fn prepare(bytes: &[u8], mips: Vec<Mip>) -> Option<Self> {
        if !enabled() || mips.iter().any(|m| m.source.end > bytes.len()) {
            return None;
        }
        let packed = PackedMips::new(mips)?;
        let host = crate::host::host()?;
        static PIPELINE: OnceLock<Option<Arc<Pipeline>>> = OnceLock::new();
        let pipeline = PIPELINE
            .get_or_init(|| match Pipeline::new(&host.device) {
                Ok(pipeline) => Some(Arc::new(pipeline)),
                Err(error) => {
                    tracing::info!(%error, "streamed mip GPU untile unavailable");
                    None
                }
            })
            .clone()?;

        let direct = if crate::nvapi::cvv_asked()
            && !host.card_mapped_supported()
            && host.nr_adapter().is_some_and(|a| a.VendorId == 0x10de)
            && crate::nvapi::cpu_visible_vidmem(&host.device).is_some_and(crate::nvapi::has_expanded_bar)
        {
            crate::nvapi::mapped_buffer(&host.device, &buffer_desc(packed.upload_len, D3D12_RESOURCE_FLAG_NONE))
        } else {
            None
        };
        let (staged, upload, at) = if let Some((staged, at)) = direct {
            (staged, None, at)
        } else {
            let staged = scratch(
                host,
                packed.upload_len,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_FLAG_NONE,
            )?;
            let (upload, offset, at) = crate::texevents::upload_memory(packed.upload_len)?;
            (staged, Some((upload, offset)), at)
        };
        let output = scratch(
            host,
            packed.output_len,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )?;
        // SAFETY: Either mapping reserved upload_len writable bytes for us.
        unsafe { packed.fill_upload(at, bytes) };
        Some(Self {
            pipeline,
            upload,
            staged,
            output,
            packed,
        })
    }

    /// Subresources and their copy-ready layout in the batch output.
    pub fn copies(&self) -> impl ExactSizeIterator<Item = (u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> + '_ {
        self.packed.mips.iter().map(|m| (m.subresource, m.footprint))
    }

    /// Record the dispatch and copies on a direct list. This changes compute bindings.
    ///
    /// # Safety
    /// Record once on an open list from the host device. The destination must
    /// match these footprints and be in COPY_DEST. Retain both the batch and
    /// destination until the submission fence completes.
    pub unsafe fn record_into(&self, list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource) {
        // SAFETY: the caller keeps both resources alive, so the copy
        // locations can borrow their COM pointers without taking references.
        unsafe {
            self.record(list);
            for (subresource, footprint) in self.copies() {
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: subresource,
                    },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.output),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: footprint,
                    },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            }
        }
    }

    /// Records the copy and dispatch on the direct list that owns the subsequent texture copies.
    #[inline(never)]
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: the list is recording and all buffers remain alive through its fence.
        unsafe {
            self.packed.record(
                &self.pipeline,
                list,
                self.upload.as_ref().map(|(buffer, at)| (buffer, *at)),
                (&self.staged, &self.output),
            );
        }
        GPU_MIPS.fetch_add(self.packed.mips.len() as u64, Relaxed);
        GPU_BYTES.fetch_add(self.packed.mips.iter().map(Mip::texel_bytes).sum(), Relaxed);
    }
}

fn scratch(
    host: &crate::host::Host,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let pool = crate::hostmem::Pool::Upload;
    crate::heaps::buffer(&host.device, crate::heaps::Kind::Card, pool, size, state, flags).or_else(|| {
        let (heap, resource) = committed_buffer(&host.device, size, D3D12_HEAP_TYPE_DEFAULT, state, flags).ok()?;
        crate::hostmem::committed(pool, &heap, &resource);
        Some(resource)
    })
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

fn committed_buffer(
    device: &ID3D12Device,
    size: u64,
    kind: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Result<(D3D12_HEAP_PROPERTIES, ID3D12Resource)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    };
    let desc = buffer_desc(size, flags);
    let mut resource = None;
    // SAFETY: the resource description is a buffer and the output pointer is live.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut resource) }?;
    Ok((heap, resource.ok_or_else(windows::core::Error::empty)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_formats::texture::Desc;
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::Interface;

    const FORMATS: &[(DXGI_FORMAT, u32, u32)] = &[
        (DXGI_FORMAT_R8_UNORM, 1, 1),
        (DXGI_FORMAT_R16_UNORM, 2, 1),
        (DXGI_FORMAT_R8G8B8A8_UNORM, 4, 1),
        (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, 1),
        (DXGI_FORMAT_R32G32B32A32_FLOAT, 16, 1),
        (DXGI_FORMAT_BC1_UNORM, 8, 4),
        (DXGI_FORMAT_BC2_UNORM, 16, 4),
        (DXGI_FORMAT_BC3_UNORM, 16, 4),
        (DXGI_FORMAT_BC4_UNORM, 8, 4),
        (DXGI_FORMAT_BC5_UNORM, 16, 4),
        (DXGI_FORMAT_BC6H_UF16, 16, 4),
        (DXGI_FORMAT_BC7_UNORM, 16, 4),
    ];

    fn next(seed: &mut u32) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed
    }

    fn hardware_device() -> ID3D12Device {
        // SAFETY: factory and adapter methods fill owned COM references.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut i = 0;
            while let Ok(adapter) = factory.EnumAdapters1(i) {
                i += 1;
                let desc = adapter.GetDesc1().unwrap();
                let name = String::from_utf16_lossy(&desc.Description)
                    .trim_end_matches('\0')
                    .to_owned();
                if desc.VendorId == 0x10de {
                    println!("D3D12 adapter {name} ({:04x}:{:04x})", desc.VendorId, desc.DeviceId);
                    let mut device = None;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
                    return device.unwrap();
                }
            }
        }
        panic!("requires a D3D12 NVIDIA adapter");
    }

    #[test]
    #[ignore = "requires a native NVIDIA D3D12 adapter"]
    fn sw4kb_bit_exact() {
        compare_with_cpu(false);
    }

    #[test]
    #[ignore = "requires LARP_CVV=1 and an NVIDIA adapter supporting CreateHeap2"]
    fn nvapi_create_heap2_sw4kb_bit_exact() {
        assert!(crate::nvapi::cvv_asked());
        compare_with_cpu(true);
    }

    fn compare_with_cpu(cvv: bool) {
        let device = hardware_device();
        if cvv {
            // On native GPU_UPLOAD drivers the CVV query can be unsupported.
            // Exercise CreateHeap2 and the mapping directly in that case.
            println!(
                "NVAPI reported CVV bytes: {:?}",
                crate::nvapi::cpu_visible_vidmem(&device)
            );
        }
        let pipeline = Arc::new(Pipeline::new(&device).expect("cs_5_1 pipeline"));
        // SAFETY: the device is live and the handles and resources are retained
        // through each fence. The CPU only reads mapped output after completion.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            let mut seed = 0x94c4_af43;
            let (mut surfaces, mut subresources, mut tails, mut compared) = (0u64, 0u64, 0u64, 0u64);
            for &(format, element_bytes, block) in FORMATS {
                // Tiny, odd, rectangular, and larger arrays. BC mip 0 is
                // block-aligned, while later mips reach partial blocks.
                for (width, height, depth) in [(1, 1, 1), (23, 67, 2), (271, 131, 3), (641, 259, 1)] {
                    let width = (width + next(&mut seed) % 5).next_multiple_of(block);
                    let height = (height + next(&mut seed) % 5).next_multiple_of(block);
                    let levels = width.max(height).ilog2() + 1;
                    let layout = Layout::new(&Desc {
                        dimension: Dimension::Tex2d,
                        width,
                        height,
                        depth,
                        mips: levels,
                        element_bytes,
                        block,
                        samples: 1,
                        swizzle: Swizzle::SW_4KB_S,
                    })
                    .unwrap();
                    let desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(width),
                        Height: height,
                        DepthOrArraySize: depth as u16,
                        MipLevels: levels as u16,
                        Format: format,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    };
                    let mut bytes = vec![0; layout.size as usize];
                    for byte in &mut bytes {
                        *byte = next(&mut seed) as u8;
                    }
                    let mut mips = Vec::new();
                    for slice in 0..depth {
                        for level in 0..levels {
                            let subresource = slice * levels + level;
                            let (mut footprint, mut rows, mut row_bytes, mut total) = Default::default();
                            device.GetCopyableFootprints(
                                &desc,
                                subresource,
                                1,
                                0,
                                Some(&mut footprint),
                                Some(&mut rows),
                                Some(&mut row_bytes),
                                Some(&mut total),
                            );
                            assert_ne!(total, u64::MAX);
                            let mip = Mip::plan(
                                &layout,
                                level,
                                slice,
                                0,
                                bytes.len(),
                                subresource,
                                footprint,
                                rows,
                                row_bytes,
                            )
                            .expect("supported test subresource");
                            tails += u64::from(layout.mips[level as usize].tail.is_some());
                            mips.push(mip);
                        }
                    }
                    let packed = PackedMips::new(mips).unwrap();
                    // Match a release upload arena with earlier allocations before
                    // this batch. A zero-offset copy would read the wrong bytes.
                    const UPLOAD_OFFSET: u64 = 4096;
                    let buffer =
                        |size, heap, state, flags| committed_buffer(&device, size, heap, state, flags).unwrap().1;
                    let (staged, upload) = if cvv {
                        let (staged, at) = crate::nvapi::mapped_buffer(
                            &device,
                            &buffer_desc(packed.upload_len, D3D12_RESOURCE_FLAG_NONE),
                        )
                        .expect("NVAPI CVV mapped buffer");
                        packed.fill_upload(at, &bytes);
                        (staged, None)
                    } else {
                        let upload = buffer(
                            UPLOAD_OFFSET + packed.upload_len,
                            D3D12_HEAP_TYPE_UPLOAD,
                            D3D12_RESOURCE_STATE_GENERIC_READ,
                            D3D12_RESOURCE_FLAG_NONE,
                        );
                        let mut mapped = std::ptr::null_mut();
                        upload.Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped)).unwrap();
                        packed.fill_upload(mapped.cast::<u8>().add(UPLOAD_OFFSET as usize), &bytes);
                        upload.Unmap(0, None);
                        let staged = buffer(
                            packed.upload_len,
                            D3D12_HEAP_TYPE_DEFAULT,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_FLAG_NONE,
                        );
                        (staged, Some(upload))
                    };
                    let output = buffer(
                        packed.output_len,
                        D3D12_HEAP_TYPE_DEFAULT,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    );
                    let texture_offset = packed.output_len.next_multiple_of(512);
                    let readback_len = texture_offset + packed.output_len;
                    let readback = buffer(
                        readback_len,
                        D3D12_HEAP_TYPE_READBACK,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_FLAG_NONE,
                    );
                    let mut mapped = std::ptr::null_mut();
                    allocator.Reset().unwrap();
                    list.Reset(&allocator, None).unwrap();
                    let mut texture: Option<ID3D12Resource> = None;
                    device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES {
                                Type: D3D12_HEAP_TYPE_DEFAULT,
                                ..Default::default()
                            },
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut texture,
                        )
                        .unwrap();
                    let texture = texture.unwrap();
                    let batch = Batch {
                        pipeline: pipeline.clone(),
                        upload: upload.map(|buffer| (buffer, UPLOAD_OFFSET)),
                        staged,
                        output,
                        packed,
                    };
                    batch.record_into(&list, &texture);
                    list.ResourceBarrier(&[transition(
                        &texture,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    let packed = &batch.packed;
                    // Check both the entire padded output and the real texture copy.
                    list.CopyBufferRegion(&readback, 0, &batch.output, 0, packed.output_len);
                    for (subresource, mut footprint) in batch.copies() {
                        footprint.Offset += texture_offset;
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                SubresourceIndex: subresource,
                            },
                        };
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&readback),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                PlacedFootprint: footprint,
                            },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                    list.Close().unwrap();
                    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                    surfaces += 1;
                    queue.Signal(&fence, surfaces).unwrap();
                    fence.SetEventOnCompletion(surfaces, event).unwrap();
                    assert_eq!(WaitForSingleObject(event, 30_000), WAIT_OBJECT_0);
                    device.GetDeviceRemovedReason().unwrap();

                    readback.Map(0, None, Some(&mut mapped)).unwrap();
                    let actual = std::slice::from_raw_parts(mapped.cast::<u8>(), readback_len as usize);
                    for mip in &packed.mips {
                        let (level, slice) = (mip.subresource % levels, mip.subresource / levels);
                        let start = mip.footprint.Offset as usize;
                        let len = mip.output_len() as usize;
                        let mut expected = vec![0; len];
                        layout
                            .detile(
                                &bytes,
                                level,
                                slice,
                                &mut expected,
                                mip.constants.row_pitch as usize,
                                len,
                            )
                            .unwrap();
                        if let Some(first) = actual[start..start + len]
                            .iter()
                            .zip(&expected)
                            .position(|(a, b)| a != b)
                        {
                            panic!(
                                "{format:?} {width}x{height} slice {slice} mip {level} offset {first:#x}: GPU {:02x}, CPU {:02x}",
                                actual[start + first],
                                expected[first],
                            );
                        }
                        let pitch = mip.constants.row_pitch as usize;
                        let active = (mip.constants.width * mip.constants.element_bytes) as usize;
                        let base = texture_offset as usize + start;
                        for row in (0..len).step_by(pitch) {
                            assert_eq!(
                                &actual[base + row..base + row + active],
                                &expected[row..row + active],
                                "texture copy {format:?} mip {level} slice {slice} row {}",
                                row / pitch,
                            );
                        }
                        compared += len as u64;
                        subresources += 1;
                    }
                    readback.Unmap(0, Some(&D3D12_RANGE::default()));
                }
            }
            CloseHandle(event).unwrap();
            assert!(tails > 0 && compared > 0);
            println!(
                "SW_4KB_S 100.0% equal: {} formats, {surfaces} surfaces, {subresources} subresources, {tails} mip tails, {compared} bytes",
                FORMATS.len()
            );
        }
    }

    #[test]
    fn partial_streamed_mip_requires_a_whole_tile_range_and_meets_threshold() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 512,
            depth: 2,
            mips: 3,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .unwrap();
        let plan = |level: u32, extra: u64, short: usize| {
            let mip = layout.mips[level as usize];
            let (offset, size, ..) = address(&layout, level, 1).unwrap();
            let row_bytes = mip.width * layout.desc.element_bytes;
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Width: mip.width,
                    Height: mip.height,
                    Depth: 1,
                    RowPitch: row_bytes.next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                },
                ..Default::default()
            };
            assert!(offset > 0);
            Mip::new(
                &layout,
                level,
                1,
                offset + extra,
                size as usize - short,
                level + 3,
                footprint,
                mip.height,
                u64::from(row_bytes),
            )
        };
        let at_threshold = plan(1, 0, 0).expect("256 KiB fits");
        assert_eq!(at_threshold.source, 0..MIN_BYTES as usize);
        assert!(plan(1, 0, 1).is_none(), "one source byte missing");
        assert!(plan(1, 1, 0).is_none(), "the read starts after the first tile");
        assert!(plan(2, 0, 0).is_none(), "64 KiB stays on the CPU");
    }
}
