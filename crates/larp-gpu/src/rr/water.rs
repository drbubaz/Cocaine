//! The title's water in Ray Reconstruction's guides (`LARP_RR_WATER`, default off).
//!
//! The guides are made of the opaque G-buffer ([`super::convert`]), and the title draws its water over that later.
//! In the water's place they tell of the ground below: its colour, its normal and roughness, how far its reflections
//! go. Ray Reconstruction then treats the moving water as that ground, and it flickers at night (VODKA's finding).
//!
//! The title packs the water in view into two textures, its normal and roughness and its depth, for the pass that
//! sends the water's reflection rays. Right behind that pass, through the views it has just read, [`keep`] copies both
//! into a buffer of ours: their memory may hold something else by the time the upscaler runs. Where a kept texel lies
//! in front of the scene's depth the conversion writes the water's guides: no diffuse colour, water's reflectance, the
//! water's own normal and roughness, and a hit distance of 0.
//!
//! The title records its lists on many threads, up to a present ahead: the conversion is often recorded before its own
//! frame's water pass, while the direct queue runs the two in the title's order (`crate::rrhit` met the same). So the
//! processor pairs nothing. A tile carries the count of the frame it was kept in, and the conversion uses each texel up
//! as it reads it: an earlier frame's water is gone, or too old if no conversion came by.
//!
//! The copy is a pass over the whole picture that the card leaves out where the title's own pass has no groups, which
//! is where no water is in view. The buffer takes eight bytes a texel: it is made once water comes into view, a few
//! frames behind it, and goes after some minutes without any.
//!
//! Adapted from VODKA a7faaf53e and f00685be4 (`rr/water.rs`), GPL-3.0-or-later. The roughness the title's pass adds to
//! the water's is taken along as in larp-more-better v0.8.0 (`rrraw/guides/water.rs`), GPL-3.0-or-later.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::convert::Behind;
use crate::host::HostList;
use crate::hostmem::Pool;

/// The title's passes that send the water's reflection rays: `CS_RayPrePass_Water`, `CS_RayPrePass_Water_SSR`.
const PASSES: [&str; 2] = ["049459e0c78e0d50", "11276d0c8bbe180a"];
/// Their views, as a root table and the dwords into it. The water's surface: a 24-bit octahedral normal, and the
/// roughness in the low six bits of alpha.
pub(crate) const SURFACE: (usize, u64) = (1, 72);
/// The water's depth, 0 where there is none.
pub(crate) const DEPTH: (usize, u64) = (1, 24);
/// The constants, with the roughness these passes add to the water's at 0x264 (the opaque ones do not read it).
pub(crate) const CONSTANTS: (usize, u64) = (0, 1032);
/// The bytes of the constants that must be there.
pub(crate) const CONSTANTS_BYTES: u32 = 0x268;

/// How many counts apart the passes of one run of frames are recorded at most: past it the other side has stopped.
const FRESH: u64 = 8;
/// Presented frames without water in view after which the buffer goes (minutes).
const IDLE: u64 = 7200;
const TILE: u32 = 8;

/// The buffer's layout, for both passes ([`bytes`]).
pub(super) const LAYOUT: &str = r#"
// The kept water, in 8x8 tiles in rows. First a word a tile: the count of the frame it was kept in, 0 without water.
// Then 64 texels a tile, two words each: normal and roughness as bytes, and the depth, 0 without water.
uint larp_water_tile(uint2 pixel, uint2 size) {
    return pixel.y / 8 * ((size.x + 7) / 8) + pixel.x / 8;
}
uint larp_water_texel(uint2 pixel, uint2 size) {
    uint2 tiles = (size + 7) / 8;
    uint2 at = pixel % 8;
    return (tiles.x * tiles.y + larp_water_tile(pixel, size) * 128 + at.y * 16 + at.x * 2) * 4;
}
"#;

const SOURCE: &str = r#"
cbuffer Constants : register(b0) {
    // 0: no buffer to keep it in, only whether water is in view.
    uint width;
    uint height;
    uint frame;
};
// The constants of the title's pass.
cbuffer Title : register(b1) {
    float4 title[39];
};
Texture2D<float4> surface_in : register(t0);
Texture2D<float4> depth_in : register(t1);
RWByteAddressBuffer kept : register(u0);
RWByteAddressBuffer seen : register(u1);
groupshared uint wet;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint index : SV_GroupIndex) {
    if (!any(id)) {
        seen.Store(0, frame);
    }
    if (width == 0) {
        return;
    }
    if (index == 0) {
        wet = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint2 size = uint2(width, height);
    uint2 texel = uint2(0, 0);
    float depth = all(id.xy < size) ? depth_in[id.xy].x : 0.0;
    uint4 surface = (uint4)round(saturate(surface_in[id.xy]) * 255.0);
    // As the title's pass has it, a depth makes it water: calm water has a roughness of 0. (All zero is no surface.)
    if (depth > 0.0 && depth <= 1.0 && any(surface)) {
        float roughness = saturate((surface.a & 63) / 63.0 + title[38].y);
        texel.x = surface.r | (surface.g << 8) | (surface.b << 16) | ((uint)round(roughness * 255.0) << 24);
        texel.y = asuint(depth);
        InterlockedOr(wet, 1);
    }
    GroupMemoryBarrierWithGroupSync();
    if (index == 0) {
        kept.Store(larp_water_tile(id.xy, size) * 4, wet != 0 ? frame : 0);
    }
    if (wet != 0) {
        kept.Store2(larp_water_texel(id.xy, size), texel);
    }
}
"#;

/// The bytes of a buffer for `size` ([`LAYOUT`]).
pub(super) fn bytes(size: [u32; 2]) -> u64 {
    let tiles: u64 = size.iter().map(|n| u64::from(n.div_ceil(TILE))).product();
    tiles * (1 + 2 * u64::from(TILE * TILE)) * 4
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::renderopt::enabled("LARP_RR_WATER") && crate::queues::async_compute();
        tracing::info!(on, "Ray Reconstruction: the title's water in the guides (LARP_RR_WATER)");
        on
    })
}

/// Whether the conversion is made with the water's part: it is on, or can come on (`LARP_AB`).
pub(super) fn compiled() -> bool {
    enabled() || crate::abtest::names("LARP_RR_WATER")
}

/// Whether the water goes into the guides, for a pass on `list`: only where the direct queue runs it, in the title's
/// order (a list's type does not tell its queue without [`crate::queues::async_compute`]).
fn on(list: &HostList) -> bool {
    !list.compute && crate::abtest::pick("LARP_RR_WATER", enabled())
}

/// The pass that keeps the water.
pub(super) struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// What the title's pass has just read, through the heap that is set on the list.
pub(crate) struct Read {
    pub(crate) surface: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) constants: u64,
    pub(crate) size: [u32; 2],
}

/// What a turn of the pass writes: the water, the count of a frame with water in view, and the arguments it runs with.
pub(super) struct Out<'a> {
    pub(super) kept: &'a ID3D12Resource,
    pub(super) seen: &'a ID3D12Resource,
    pub(super) run: &'a ID3D12Resource,
    /// Of `kept`; 0 without it.
    pub(super) size: [u32; 2],
}

impl Pipeline {
    pub(super) fn new(device: &ID3D12Device) -> Result<Pipeline, String> {
        let source = format!("{LAYOUT}{SOURCE}");
        let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .map_err(|e| format!("HLSL compile: {e}"))?;
        let root = root_signature(device).map_err(|e| format!("root signature: {e}"))?;
        // SAFETY: valid compiled DXBC blob; the root signature is live.
        let pso = unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
        };
        Ok(Pipeline { root, pso: pso.map_err(|e| format!("CreateComputePipelineState: {e}"))? })
    }

    /// Records the pass, which the card runs once if the first word at `groups` (those of the title's pass) is not 0.
    pub(super) fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        read: &Read,
        out: &Out<'_>,
        frame: u32,
        signature: &ID3D12CommandSignature,
        groups: (&ID3D12Resource, u64),
    ) {
        let words = [out.size[0], out.size[1], frame];
        // SAFETY: an open list whose heap holds the views read; live buffers, those written unordered access ones.
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
            list.SetComputeRootConstantBufferView(1, read.constants);
            list.SetComputeRootDescriptorTable(2, read.surface);
            list.SetComputeRootDescriptorTable(3, read.depth);
            list.SetComputeRootUnorderedAccessView(4, out.kept.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(5, out.seen.GetGPUVirtualAddress());
            list.ExecuteIndirect(signature, 1, out.run, 0, groups.0, groups.1);
        }
    }
}

fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    use crate::host::{root_param_constants, root_param_descriptor};
    let ranges = [0, 1].map(|register| D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: register,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    });
    let table = |range: &D3D12_DESCRIPTOR_RANGE| D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: range },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        root_param_constants(0, 3),
        root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 1),
        table(&ranges[0]),
        table(&ranges[1]),
        root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
    ];
    crate::host::root_signature_from_params(device, &params)
}

/// The pass and what it needs whatever the size, made once.
struct Pass {
    pipeline: Pipeline,
    /// The arguments of one group, for a turn without a buffer.
    one: ID3D12Resource,
    /// The count of the last frame with water in view: the card writes it, the processor reads it.
    seen: ID3D12Resource,
    seen_at: *const u32,
}

// SAFETY: D3D12 objects are free-threaded; the word is only read, whole.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

impl Pass {
    fn new() -> Result<Pass, String> {
        let host = crate::host::host().ok_or("no host device")?;
        let pipeline = Pipeline::new(&host.device)?;
        let (seen, at) = host.shared_scratch(Pool::RayReconstruction, 4).ok_or("no shared buffer")?;
        let seen_at = at.cast::<u32>();
        // SAFETY: a mapped buffer of four bytes that the card does not name yet.
        unsafe { seen_at.write(0) };
        Ok(Pass { pipeline, one: arguments(host, [1, 1])?, seen, seen_at })
    }

    fn seen(&self) -> u64 {
        // SAFETY: a word of a buffer mapped for the run.
        u64::from(unsafe { self.seen_at.read_volatile() })
    }
}

/// The pass, once it is made (on a thread of its own, which nobody waits for).
fn pass() -> Option<&'static Pass> {
    static MADE: Behind<Pass> = Behind::new();
    MADE.get(|| {
        let made = Pass::new();
        match &made {
            Ok(_) => tracing::info!("Ray Reconstruction: the pass that keeps the title's water is ready"),
            Err(why) => tracing::warn!("Ray Reconstruction: no water in the guides: {why}"),
        }
        made
    })?
    .as_ref()
    .ok()
}

/// The arguments of a dispatch of `x` by `y` groups.
fn arguments(host: &crate::host::Host, [x, y]: [u32; 2]) -> Result<ID3D12Resource, String> {
    let (buffer, at) = host.upload_buffer(Pool::RayReconstruction, crate::indirect::PART_BYTES).ok_or("no upload buffer")?;
    // SAFETY: a mapped buffer of three words.
    unsafe { at.cast::<[u32; 3]>().write([x, y, 1]) };
    Ok(buffer)
}

/// The buffer for one size, and the arguments that cover it.
#[derive(Clone)]
struct Kept {
    buffer: ID3D12Resource,
    run: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Kept {}

impl Kept {
    fn new(size: [u32; 2]) -> Result<Kept, String> {
        let host = crate::host::host().ok_or("no host device")?;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = crate::poolheap::buffer_desc(bytes(size));
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation into our own out value. A committed resource starts zeroed: without water.
        unsafe {
            host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
        }
        .map_err(|e| e.to_string())?;
        let buffer = buffer.ok_or("no buffer")?;
        crate::hostmem::committed(Pool::RayReconstruction, &heap, &buffer);
        Ok(Kept { buffer, run: arguments(host, size.map(|n| n.div_ceil(TILE)))? })
    }
}

/// Lets a buffer go: the lists that name it hold it until they have run.
fn let_go(kept: Option<Kept>) {
    if let Some(Kept { buffer, .. }) = kept {
        crate::host::retire(buffer);
    }
}

/// What the title's pass records behind it.
#[derive(Debug, PartialEq)]
enum Turn<T> {
    /// Nothing: no conversion would read it.
    Nothing,
    /// Nothing yet: the buffer is to be made.
    Make,
    /// No buffer: only whether water is in view.
    Look,
    /// The water goes into this buffer.
    Keep(T),
}

/// The buffer, and when the two passes were last recorded, in the counts of [`crate::rrhit::current_frame`].
struct Shared<T> {
    kept: Option<([u32; 2], T)>,
    /// The size a buffer is being made for, or could not be made for.
    making: Option<[u32; 2]>,
    /// The last conversion's size and count.
    asked: Option<([u32; 2], u64)>,
    /// The count at the title's last pass over that size.
    passed: u64,
}

impl<T: Clone> Shared<T> {
    const fn new() -> Shared<T> {
        Shared { kept: None, making: None, asked: None, passed: 0 }
    }

    /// A conversion of `size` is recorded at count `now`, with water last in view at count `seen`: the buffer it reads,
    /// if the title's pass still runs, and one that is no longer of use.
    fn ask(&mut self, size: [u32; 2], now: u64, seen: u64) -> [Option<T>; 2] {
        self.asked = Some((size, now));
        let past = |at: u64, limit| now.saturating_sub(at) > limit;
        let old = self.kept.take_if(|(of, _)| *of != size || past(self.passed, IDLE) || past(seen, IDLE));
        let read = self.kept.as_ref().filter(|_| !past(self.passed, FRESH));
        [read, old.as_ref()].map(|kept| kept.map(|(_, kept)| kept.clone()))
    }

    /// The size of the conversions being recorded at count `now`.
    fn asking(&self, now: u64) -> Option<[u32; 2]> {
        self.asked.filter(|&(_, at)| now.saturating_sub(at) <= FRESH).map(|(size, _)| size)
    }

    /// The title's pass over `size` is recorded at count `now`, with water last in view at count `seen` (0: never).
    fn turn(&mut self, size: [u32; 2], now: u64, seen: u64) -> Turn<T> {
        if self.asking(now) != Some(size) {
            return Turn::Nothing;
        }
        self.passed = now;
        if let Some((_, kept)) = self.kept.as_ref().filter(|(of, _)| *of == size) {
            return Turn::Keep(kept.clone());
        }
        if self.making == Some(size) || seen == 0 || now.saturating_sub(seen) > IDLE {
            return Turn::Look;
        }
        self.making = Some(size);
        Turn::Make
    }

    /// The buffer for `size` is made, or cannot be (then no other is tried at that size): one that is not of use.
    fn made(&mut self, size: [u32; 2], made: Option<T>) -> Option<T> {
        if self.making != Some(size) {
            // Let go meanwhile, or another size is asked for.
            return made;
        }
        self.kept = Some((size, made?));
        self.making = None;
        None
    }
}

static SHARED: Mutex<Shared<Kept>> = Mutex::new(Shared::new());

fn shared() -> MutexGuard<'static, Shared<Kept>> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The buffer that holds the frame's water by the time the card runs `list`, for a conversion of `size` recorded there.
pub(super) fn ask(list: &HostList, size: [u32; 2]) -> Option<ID3D12Resource> {
    if !on(list) {
        return None;
    }
    let seen = pass()?.seen();
    let [read, old] = shared().ask(size, crate::rrhit::current_frame(), seen);
    let_go(old);
    read.map(|kept| kept.buffer)
}

/// The guides' targets go, and the water's buffer with them.
pub(super) fn release() {
    let old = std::mem::replace(&mut *shared(), Shared::new());
    let_go(old.kept.map(|(_, kept)| kept));
}

/// Whether program `hash`, just dispatched on `list`, is the title's water pass, and conversions read the water.
pub(crate) fn wanted(list: &HostList, hash: &str) -> bool {
    PASSES.contains(&hash) && on(list) && shared().asking(crate::rrhit::current_frame()).is_some()
}

/// Keeps the water the title's pass has `read`, right behind that pass on `list`; `groups` is where the pass's own
/// arguments lie, with `signature` for a dispatch. The title's barriers have the textures readable still, and hold them
/// for this pass as for its own. True if the list's compute root signature and pipeline are ours now.
pub(crate) fn keep(list: &HostList, read: &Read, signature: &ID3D12CommandSignature, groups: (&ID3D12Resource, u64)) -> bool {
    let Some(pass) = pass() else { return false };
    let now = crate::rrhit::current_frame();
    let seen = pass.seen();
    let turn = shared().turn(read.size, now, seen);
    let (kept, run, size) = match &turn {
        Turn::Nothing => {
            not_kept(format_args!("it is {:?} large, and the upscaler takes another size", read.size));
            return false;
        }
        Turn::Make => {
            make(read.size);
            return false;
        }
        Turn::Look => (&pass.seen, &pass.one, [0, 0]),
        Turn::Keep(Kept { buffer, run }) => (buffer, run, read.size),
    };
    list.keep(kept);
    list.keep(run);
    crate::cardzones::own(list, "layer: the water for Ray Reconstruction's guides");
    // (It writes buffers of ours alone, no depth texture or twin. The conversion orders its writes with its own.)
    list.note_gpu_commands(|| true);
    pass.pipeline.record(&list.list, read, &Out { kept, seen: &pass.seen, run, size }, now as u32, signature, groups);
    static SAID: AtomicBool = AtomicBool::new(false);
    if seen != 0 && !SAID.swap(true, Relaxed) {
        tracing::info!(frame = seen, size = ?read.size, "Ray Reconstruction: water in view, kept for the guides");
    }
    true
}

/// Says once why a frame's water was not kept.
pub(crate) fn not_kept(why: std::fmt::Arguments<'_>) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!("Ray Reconstruction: the title's water is not in the guides: {why} (said once)");
    }
}

/// Makes the buffer for `size` on a thread of its own: the title's recording threads do not wait for the memory.
fn make(size: [u32; 2]) {
    let begun = crate::pipeline::worker_builder().name("larp-rr-water".into()).spawn(move || {
        let made = Kept::new(size);
        match &made {
            Ok(_) => tracing::info!(?size, mib = bytes(size) >> 20, "Ray Reconstruction: a buffer for the title's water made"),
            Err(why) => tracing::warn!(?size, "Ray Reconstruction: no buffer for the title's water: {why}"),
        }
        let unused = shared().made(size, made.ok());
        let_go(unused);
    });
    if let Err(e) = begun {
        tracing::warn!("Ray Reconstruction: no thread to make the water's buffer on: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: [u32; 2] = [2560, 1440];
    const SMALL: [u32; 2] = [1920, 1080];

    /// The count of the frame water is first seen in.
    const WET: u64 = 100;

    /// A buffer number 1 for [`SIZE`], made as water comes into view.
    fn running() -> Shared<u32> {
        let mut shared = Shared::new();
        for now in WET..WET + 2 {
            assert_eq!(shared.ask(SIZE, now, 0), [None, None]);
            assert_eq!(shared.turn(SIZE, now, 0), Turn::Look, "no memory before there is water");
        }
        assert_eq!(shared.turn(SIZE, WET + 2, WET), Turn::Make);
        assert_eq!(shared.turn(SIZE, WET + 3, WET), Turn::Look, "asked for once while it is being made");
        assert_eq!(shared.made(SIZE, Some(1)), None);
        shared
    }

    #[test]
    fn the_water_is_kept_only_for_a_conversion_of_its_size() {
        let mut shared = Shared::<u32>::new();
        assert_eq!(shared.asking(5), None);
        assert_eq!(shared.turn(SIZE, 5, 5), Turn::Nothing, "no conversion yet");
        let mut shared = running();
        assert_eq!(shared.ask(SIZE, 104, WET), [Some(1), None], "empty yet");
        assert_eq!(shared.turn(SMALL, 104, WET), Turn::Nothing, "another view's water");
        assert_eq!(shared.turn(SIZE, 104, WET), Turn::Keep(1));
        // Recorded a present apart, either way.
        assert_eq!(shared.ask(SIZE, 103, WET), [Some(1), None]);
        assert_eq!(shared.turn(SIZE, 102, WET), Turn::Keep(1));
        // Ray Reconstruction off, or DLSS in its place: no more copies.
        assert_eq!(shared.turn(SIZE, 103 + FRESH, WET), Turn::Keep(1));
        assert_eq!(shared.turn(SIZE, 104 + FRESH, WET), Turn::Nothing);
    }

    #[test]
    fn a_conversion_reads_nothing_once_the_titles_pass_stops() {
        let mut shared = running();
        assert_eq!(shared.turn(SIZE, 104, WET), Turn::Keep(1));
        assert_eq!(shared.ask(SIZE, 104 + FRESH, WET), [Some(1), None]);
        assert_eq!(shared.ask(SIZE, 105 + FRESH, WET), [None, None], "kept, in case it comes back");
        assert_eq!(shared.ask(SIZE, 104 + IDLE, 104 + IDLE), [None, None]);
        assert_eq!(shared.ask(SIZE, 105 + IDLE, 105 + IDLE), [None, Some(1)]);
    }

    #[test]
    fn a_new_size_makes_a_buffer_of_its_own() {
        let mut shared = running();
        assert_eq!(shared.ask(SMALL, 110, WET), [None, Some(1)], "the card need not hold both");
        assert_eq!(shared.turn(SIZE, 110, WET), Turn::Nothing, "the title's targets of the old size");
        assert_eq!(shared.turn(SMALL, 111, WET), Turn::Make);
        // Back before it was made: what comes late is let go.
        shared.ask(SIZE, 112, WET);
        assert_eq!(shared.turn(SIZE, 112, WET), Turn::Make);
        assert_eq!(shared.made(SMALL, Some(2)), Some(2));
        assert_eq!(shared.made(SIZE, Some(3)), None);
        assert_eq!(shared.turn(SIZE, 113, WET), Turn::Keep(3));
    }

    #[test]
    fn the_buffer_goes_without_water_and_comes_back_with_it() {
        let mut shared = running();
        // A frame at count `now`, water last in view at count `seen`.
        let mut frame = |now, seen| (shared.ask(SIZE, now, seen)[1], shared.turn(SIZE, now, seen));
        for now in 104..=WET + IDLE {
            assert_eq!(frame(now, WET), (None, Turn::Keep(1)));
        }
        let dry = WET + IDLE + 1;
        assert_eq!(frame(dry, WET), (Some(1), Turn::Look));
        assert_eq!(frame(dry + 1, WET), (None, Turn::Look));
        assert_eq!(frame(dry + 3, dry + 1), (None, Turn::Make), "water came into view");
    }

    #[test]
    fn a_buffer_that_cannot_be_made_is_not_tried_again_at_that_size() {
        let mut shared = Shared::<u32>::new();
        shared.ask(SIZE, 100, WET);
        assert_eq!(shared.turn(SIZE, 100, WET), Turn::Make);
        assert_eq!(shared.made(SIZE, None), None);
        assert_eq!(shared.turn(SIZE, 101, WET), Turn::Look);
        shared.ask(SMALL, 102, WET);
        assert_eq!(shared.turn(SMALL, 102, WET), Turn::Make);
    }

    #[test]
    fn a_buffer_let_go_while_it_is_made_is_not_kept() {
        let mut shared = Shared::<u32>::new();
        shared.ask(SIZE, 100, WET);
        assert_eq!(shared.turn(SIZE, 100, WET), Turn::Make);
        // As `release` does.
        shared = Shared::new();
        assert_eq!(shared.made(SIZE, Some(1)), Some(1));
        assert_eq!(shared.ask(SIZE, 101, WET), [None, None]);
    }

    #[test]
    fn eight_bytes_a_texel_and_a_word_a_tile() {
        assert_eq!(bytes([8, 8]), 516);
        assert_eq!(bytes([9, 8]), 2 * 516);
        assert_eq!(bytes(SIZE), 2560 * 1440 * 8 + 320 * 180 * 4);
        assert_eq!(bytes([1, 1]), 516, "whole tiles");
        // The shader's addresses are 32-bit, the arguments' group counts 16-bit.
        let most = D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
        assert!(bytes([most, most]) < 1 << 32);
        assert!(most.div_ceil(TILE) <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION);
    }

    #[test]
    fn the_constants_word_is_the_one_the_titles_pass_reads() {
        // `title[38].y`, and its last byte.
        assert_eq!(38 * 16 + 4, 0x264);
        assert_eq!(CONSTANTS_BYTES, 0x264 + 4);
        assert!(SOURCE.contains("float4 title[39];") && SOURCE.contains("+ title[38].y)"));
        // Every view lies at the start of a 32-byte record.
        for (_, dwords) in [SURFACE, DEPTH, CONSTANTS] {
            assert!((dwords * 4).is_multiple_of(crate::rrhit::VIEW_DESCRIPTOR_BYTES));
        }
    }
}
