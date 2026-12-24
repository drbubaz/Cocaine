//! The memory the layer takes on the host device, by pool: what each pool
//! holds now, in every build, for a log line ([`second`]) and the
//! performance panel (`crate::overlay::perf`).
//!
//! A pool is a purpose, as one tuning memory names it ([`Pool`]); the
//! maker of a resource names the pool, as a parameter of the function that
//! makes it (`Host::uav_buffer` and its kin, `crate::heaps::buffer`). Each
//! count says where the memory lies ([`Place`], from the heap's
//! properties): the card's own memory (heap types DEFAULT and GPU_UPLOAD,
//! a custom heap in pool L1) or the PC's (UPLOAD, READBACK, the custom
//! write-back heap of `Host::shared_buffer`).
//!
//! What is counted, and its bytes:
//! - A committed resource ([`committed`]): a buffer's width on 64 KiB (the
//!   step D3D12 places a buffer on), a texture's `GetResourceAllocationInfo`
//!   size.
//! - A heap used whole by one maker ([`heap`]): its size. A resource placed
//!   in it takes nothing more (`Host::uav_buffer_from`).
//! - A piece of a heap of `crate::heaps`' ([`piece`]): the piece's length,
//!   in the maker's pool; the heaps themselves ([`heap_of_pieces`]) are
//!   counted apart, and what pieces do not take of them is their free
//!   space.
//! - The textures the title places (`crate::texheap`): D3D12 Memory
//!   Allocator's own counts of its heaps and of the pieces taken, read when
//!   the account is read; the pieces are [`Pool::Streamed`], the rest of
//!   those heaps is free space.
//!
//! What is done with the account, the card's budget and what each pool
//! gives up for it, is `crate::cardmem`; its figures end the line.
//!
//! So the pools on the card and the free space of the layer's heaps there
//! are the card's memory the layer took. The system's count of the card's
//! memory in use (`Host::video_memory_groups`) less that is memory nothing
//! here names: the runtime's and the driver's own, DLSS's, the swap chain,
//! pipelines, descriptor and query heaps (not counted: small, and their
//! memory is the host's to lay out).
//!
//! A count ends when the host destroys the object: a private-data object of
//! the resource's or the heap's ([`Tag`]), which the host releases then, as
//! `crate::host`'s `Gone` and `crate::heaps`' pieces are; no release path
//! has to know of the account. A piece of `crate::heaps` is taken out by
//! that module's own private data, so a piece costs two atomic adds and
//! nothing else. The counts are atomics, read without a lock of the
//! layer's by the panel four times a second ([`now`]).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// What memory is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Pool {
    /// The textures the title places in its memory and streams: pieces of
    /// D3D12 Memory Allocator's heaps (`crate::texheap`), the kept mip
    /// textures among them (`crate::mips`).
    Streamed = 0,
    /// The title's texture objects (its render targets and the other
    /// textures it makes as objects, `crate::resource` `host_texture`),
    /// their depth twins and the buffers copies between twins and aliased
    /// textures go through.
    Textures,
    /// Host copies of title memory (`crate::shadow`): buffers on the card,
    /// windows mapped on the card or in the PC's memory, buffer objects'
    /// copies, the hashes of copies' pieces on the card.
    Copies,
    /// The title's graphics heap fed on the card (`crate::heapfeed`,
    /// `Host::uav_buffer_in_heap`).
    FedHeap,
    /// The buffers streamed geometry is cut from (`crate::pieces`).
    Geometry,
    /// Ray tracing (`crate::rt`): structures, scratch, the positions' pool,
    /// decoded inputs, instance arrays, counts.
    RayTracing,
    /// What binding takes: the lists' scratch chunks and constants on the
    /// card, indirect work's budget and arguments, the shift table
    /// (`crate::descriptor::host`), the walks' directory and tables
    /// (`crate::memory`), buffers a list's copy goes through.
    Bind,
    /// Frame generation's own textures (`crate::dlssfg`).
    FrameGen,
    /// The sharpening pass's copy of the upscaled picture (`crate::sharpen`).
    Sharpen,
    /// Ray Reconstruction's guide textures (`crate::rr`).
    RayReconstruction,
    /// Upload and staging memory the CPU fills for the card to read.
    Upload,
    /// Memory the card writes for the CPU to read: read-back buffers,
    /// textures' read-back buffers (`crate::copyback`), what shaders wrote
    /// to copies fetched back, occlusion query results.
    ReadBack,
    /// Diagnostics and timing: time stamps, the pass recorder, captures.
    Diagnostics,
    /// The heaps the title's alias pool's host copies share
    /// (`crate::poolheap`); without sharing those copies are with the
    /// texture objects and the title memory copies.
    AliasPool,
}

/// Every pool, in [`Pool`]'s order.
pub(crate) const POOLS: [Pool; 14] = [
    Pool::Streamed,
    Pool::Textures,
    Pool::Copies,
    Pool::FedHeap,
    Pool::Geometry,
    Pool::RayTracing,
    Pool::Bind,
    Pool::FrameGen,
    Pool::Sharpen,
    Pool::RayReconstruction,
    Pool::Upload,
    Pool::ReadBack,
    Pool::Diagnostics,
    Pool::AliasPool,
];
const N: usize = POOLS.len();

impl Pool {
    /// Its name in the log line and on the panel (20 characters at most).
    pub(crate) fn name(self) -> &'static str {
        match self {
            Pool::Streamed => "streamed textures",
            Pool::Textures => "texture objects",
            Pool::Copies => "title memory copies",
            Pool::FedHeap => "fed graphics heap",
            Pool::Geometry => "geometry pieces",
            Pool::RayTracing => "ray tracing",
            Pool::Bind => "bind scratch, tables",
            Pool::FrameGen => "frame generation",
            Pool::Sharpen => "sharpening",
            Pool::RayReconstruction => "ray reconstruction",
            Pool::Upload => "upload, staging",
            Pool::ReadBack => "read-backs",
            Pool::Diagnostics => "diagnostics",
            Pool::AliasPool => "alias pool, shared",
        }
    }
}

/// Where memory lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Place {
    /// The card's own memory.
    Card = 0,
    /// The PC's memory.
    Pc = 1,
}

/// Where a heap of `heap`'s properties lies.
pub(crate) fn place_of(heap: &D3D12_HEAP_PROPERTIES) -> Place {
    match heap.Type {
        D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_GPU_UPLOAD => Place::Card,
        D3D12_HEAP_TYPE_CUSTOM if heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L1 => Place::Card,
        _ => Place::Pc,
    }
}

/// Bytes alive by pool and place: committed resources, heaps used whole,
/// pieces of `crate::heaps`' heaps (not `crate::texheap`'s, read at
/// [`now`]).
static BYTES: [[AtomicU64; 2]; N] = [const { [const { AtomicU64::new(0) }; 2] }; N];
/// `crate::heaps`' heaps by place, and the bytes of their pieces taken.
static HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static IN_HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Objects that took no private data, so are not counted (said once).
static UNTAGGED: AtomicU64 = AtomicU64::new(0);

/// Categories of card memory that sit outside [`Pool`] (the `NoPool!` gap
/// reported by the F9 overlay and `cardmem` summaries). Kept separate from
/// [`Pool`] so adding attribution never double-counts or shifts existing
/// budget/recovery thresholds.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum NoPoolKind {
    /// Driver-owned compiled shader code and state for live PSOs
    /// (`pipeline/make.rs`, `host.rs`, `rt.rs`, `sharpen.rs`, etc.).
    Pipelines = 0,
    /// Third-party upscaler / denoiser / FG runtimes whose allocations are
    /// opaque to the layer (DLSS SR/RR/FG/NR via NGX, FSR/FSRFG, XeSS/XeFG).
    ExternalRuntime,
    /// Shader-visible CBV/SRV/UAV & sampler heaps (`PORTABLE_VIEWS = 1M`,
    /// `UNCAPPED_VIEWS = 2M`, plus per-pass heaps) and CPU shadow heaps.
    DescriptorHeaps,
    /// D3D12 command allocator backing slabs (`allocators.rs`, `dlssfg.rs`,
    /// `framewarp.rs`, `t4.rs`, etc.).
    CommandAllocators,
    /// Timestamp and occlusion query heaps (`cardzones.rs`, `query.rs`,
    /// `host.rs:15363`, `framewarp.rs:1647`, `dlss/nr/timing.rs:55`).
    QueryHeaps,
    /// DXGI swap chain backbuffers (`host.rs:20062`, `present_queue.rs:1042`).
    SwapChain,
    /// Reserved for overlay allocations outside the diagnostics pool.
    Overlay,
    /// Reserved. Published Frame Warp fields are charged to Pool::FrameGen.
    FrameWarpField,
    /// Fallback 1x1 neutral texture (`descriptor/host.rs:6347`).
    NeutralTexture,
    /// Other untagged runtime / WDDM metadata allocations.
    Other,
}

/// Every [`NoPoolKind`], in discriminant order.
#[allow(dead_code)]
pub(crate) const NO_POOL_KINDS: [NoPoolKind; 10] = [
    NoPoolKind::Pipelines,
    NoPoolKind::ExternalRuntime,
    NoPoolKind::DescriptorHeaps,
    NoPoolKind::CommandAllocators,
    NoPoolKind::QueryHeaps,
    NoPoolKind::SwapChain,
    NoPoolKind::Overlay,
    NoPoolKind::FrameWarpField,
    NoPoolKind::NeutralTexture,
    NoPoolKind::Other,
];
const NO_POOL_N: usize = NO_POOL_KINDS.len();

impl NoPoolKind {
    #[allow(dead_code)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            NoPoolKind::Pipelines => "pipelines/PSO",
            NoPoolKind::ExternalRuntime => "DLSS/FSR/XeSS",
            NoPoolKind::DescriptorHeaps => "descriptor heaps",
            NoPoolKind::CommandAllocators => "cmd allocators",
            NoPoolKind::QueryHeaps => "query heaps",
            NoPoolKind::SwapChain => "swap chain",
            NoPoolKind::Overlay => "overlay VRAM",
            NoPoolKind::FrameWarpField => "framewarp field",
            NoPoolKind::NeutralTexture => "neutral texture",
            NoPoolKind::Other => "other untagged",
        }
    }
}

static NO_POOL_BYTES: [AtomicU64; NO_POOL_N] = [const { AtomicU64::new(0) }; NO_POOL_N];
static NO_POOL_COUNTS: [AtomicU64; NO_POOL_N] = [const { AtomicU64::new(0) }; NO_POOL_N];

fn sub_sat(counter: &AtomicU64, amount: u64) {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(amount);
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(actual) => cur = actual,
        }
    }
}

/// Records `bytes` (and +1 object) into a [`NoPoolKind`] attribution bucket.
#[allow(dead_code)]
pub(crate) fn add_nopool(kind: NoPoolKind, bytes: u64) {
    NO_POOL_BYTES[kind as usize].fetch_add(bytes, Ordering::Relaxed);
    NO_POOL_COUNTS[kind as usize].fetch_add(1, Ordering::Relaxed);
}

/// Removes `bytes` (and -1 object, saturating) from a [`NoPoolKind`] bucket.
#[allow(dead_code)]
pub(crate) fn sub_nopool(kind: NoPoolKind, bytes: u64) {
    sub_sat(&NO_POOL_BYTES[kind as usize], bytes);
    sub_sat(&NO_POOL_COUNTS[kind as usize], 1);
}

/// Tags a live D3D12 object in a [`NoPoolKind`] bucket until the host destroys
/// it (via private-data release, matching [`committed`] and [`heap`]).
#[allow(dead_code)]
pub(crate) fn tag_nopool(object: &ID3D12Object, kind: NoPoolKind, bytes: u64) {
    let tag = Box::into_raw(Box::new(NoPoolTag {
        methods: &NO_POOL_METHODS,
        refs: AtomicU32::new(1),
        kind,
        bytes,
    }));
    // SAFETY: a COM object of ours whose first field is its IUnknown vtable;
    // `from_raw` takes ownership of the initial refcount of 1.
    let unknown = unsafe { IUnknown::from_raw(tag.cast()) };
    add_nopool(kind, bytes);
    // SAFETY: plain call on a live object; released automatically when destroyed.
    if let Err(e) = unsafe { object.SetPrivateDataInterface(&NO_POOL_KEY, &unknown) }
        && UNTAGGED.fetch_add(1, Ordering::Relaxed) == 0
    {
        tracing::warn!(
            error = %e,
            kind = kind.name(),
            bytes,
            "memory account: a no-pool host object takes no private data and is not counted (said once; counted)"
        );
    }
}

/// Descriptor stride and query payloads are attribution estimates, not
/// driver allocation sizes. Keep them out of the named card pool totals.
pub(crate) fn descriptor_heap(device: &ID3D12Device, heap: &ID3D12DescriptorHeap) {
    // SAFETY: the heap was just created on this device.
    let desc = unsafe { heap.GetDesc() };
    if desc.Flags.contains(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) {
        let step = unsafe { device.GetDescriptorHandleIncrementSize(desc.Type) };
        tag_nopool(heap, NoPoolKind::DescriptorHeaps, u64::from(desc.NumDescriptors) * u64::from(step));
    }
}

/// One u64 per timestamp or occlusion result.
pub(crate) fn query_heap(heap: &ID3D12QueryHeap, count: u32) {
    tag_nopool(heap, NoPoolKind::QueryHeaps, u64::from(count) * 8);
}

#[cfg(test)]
pub(crate) fn accounting_tags(object: &ID3D12Object) -> [bool; 2] {
    [KEY, NO_POOL_KEY].map(|key| {
        let mut size = 0;
        // SAFETY: query only the size of the object's private interface.
        unsafe { object.GetPrivateData(&key, &mut size, None) }.is_ok() && size != 0
    })
}

/// Tags a committed resource into a [`NoPoolKind`] bucket, sizing buffers to
/// 64 KiB steps and textures via `GetResourceAllocationInfo` (matching
/// [`committed`]).
#[allow(dead_code)]
pub(crate) fn nopool_committed(kind: NoPoolKind, resource: &ID3D12Resource) {
    // SAFETY: a plain query of a live resource.
    let desc = unsafe { resource.GetDesc() };
    let bytes = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Width.next_multiple_of(64 << 10)
    } else {
        let Some(host) = crate::host::host() else { return };
        // SAFETY: a plain query on a live device.
        unsafe { host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes }
    };
    tag_nopool(resource, kind, bytes);
}

#[repr(C)]
struct NoPoolTag {
    methods: &'static Methods,
    refs: AtomicU32,
    kind: NoPoolKind,
    bytes: u64,
}

static NO_POOL_METHODS: Methods = Methods {
    query: NoPoolTag::query,
    add_ref: NoPoolTag::add_ref,
    release: NoPoolTag::release,
};

/// Distinct GUID for [`NoPoolTag`] private data so it never collides with [`KEY`].
const NO_POOL_KEY: GUID = GUID::from_u128(0x7d3a_94f1_2c8b_4e17_a506_8f1c_b4e2_6903);

impl NoPoolTag {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: caller pointers; `this` is a live `NoPoolTag`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                NoPoolTag::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `NoPoolTag`.
        unsafe { &*this.cast::<NoPoolTag>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `NoPoolTag`.
        let left = unsafe { &*this.cast::<NoPoolTag>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: last reference allocated by `Box::into_raw` in `tag_nopool`.
            let tag = unsafe { Box::from_raw(this.cast::<NoPoolTag>()) };
            sub_nopool(tag.kind, tag.bytes);
        }
        left
    }
}

/// Snapshot of [`NoPoolKind`] attribution counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct NoPoolBreakdown {
    pub(crate) bytes: [u64; NO_POOL_N],
    pub(crate) counts: [u64; NO_POOL_N],
    pub(crate) untagged_objects: u64,
}

impl NoPoolBreakdown {
    pub(crate) fn total_attributed(&self) -> u64 {
        self.bytes.iter().copied().sum()
    }

    /// Non-zero buckets sorted largest-first by bytes (ties broken by count).
    pub(crate) fn largest(&self) -> Vec<(NoPoolKind, u64, u64)> {
        let mut out: Vec<(NoPoolKind, u64, u64)> = NO_POOL_KINDS
            .iter()
            .map(|&k| (k, self.bytes[k as usize], self.counts[k as usize]))
            .filter(|&(_, b, c)| b > 0 || c > 0)
            .collect();
        out.sort_by_key(|&(_, b, c)| std::cmp::Reverse((b, c)));
        out
    }
}

/// Reads the current lock-free [`NoPoolKind`] breakdown.
pub(crate) fn nopool_snapshot() -> NoPoolBreakdown {
    let mut bytes = [0u64; NO_POOL_N];
    let mut counts = [0u64; NO_POOL_N];
    for i in 0..NO_POOL_N {
        bytes[i] = NO_POOL_BYTES[i].load(Ordering::Relaxed);
        counts[i] = NO_POOL_COUNTS[i].load(Ordering::Relaxed);
    }
    NoPoolBreakdown {
        bytes,
        counts,
        untagged_objects: UNTAGGED.load(Ordering::Relaxed),
    }
}

/// Structured explanation of the `NoPool!` gap (`DXGI local used - named card total`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NoPoolHint {
    /// Signed difference: `own_used - account.total(Place::Card)`.
    pub(crate) no_pool_bytes: i64,
    /// `no_pool_bytes` remaining after subtracting explicitly tagged [`NoPoolKind`] bytes.
    pub(crate) unattributed_bytes: i64,
    /// Free bytes in `heaps.rs` / `card_pool.rs` card heaps (outside D3D12MA).
    /// Note: `card_pool.rs` live small buffers currently sit here because it
    /// reports `heap_of_pieces` without per-buffer `piece` calls.
    pub(crate) non_texheap_free: u64,
    pub(crate) streamed_free: u64,
    pub(crate) pipelines: u64,
    pub(crate) own_budget: u64,
    pub(crate) breakdown: NoPoolBreakdown,
}

fn nopool_hint_with(
    card_total: u64,
    card_free: u64,
    streamed_free: u64,
    own_used: u64,
    own_budget: u64,
    pipelines: u64,
    breakdown: NoPoolBreakdown,
) -> NoPoolHint {
    let no_pool_bytes = (own_used as i128 - card_total as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    let attributed = breakdown.total_attributed() as i128;
    let unattributed_bytes = (no_pool_bytes as i128 - attributed).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    NoPoolHint {
        no_pool_bytes,
        unattributed_bytes,
        non_texheap_free: card_free.saturating_sub(streamed_free),
        streamed_free,
        pipelines,
        own_budget,
        breakdown,
    }
}

/// Computes a [`NoPoolHint`] from an already-read [`Account`] and DXGI local figures.
pub(crate) fn nopool_hint(account: &Account, own_used: u64, own_budget: u64, pipelines: u64) -> NoPoolHint {
    nopool_hint_with(
        account.total(Place::Card),
        account.free[Place::Card as usize],
        account.streamed_free,
        own_used,
        own_budget,
        pipelines,
        nopool_snapshot(),
    )
}

impl NoPoolHint {
    /// Concise diagnostic text explaining what sits in `NoPool!`.
    pub(crate) fn format_summary(&self) -> String {
        let mb = |b: u64| b >> 20;
        let smb = |b: i64| b / (1 << 20);
        let mut parts: Vec<String> = self
            .breakdown
            .largest()
            .into_iter()
            .map(|(k, b, c)| format!("{} {} ({c})", k.name(), mb(b)))
            .collect();
        if self.pipelines > 0 {
            parts.push(format!("live pipelines {}", self.pipelines));
        }
        parts.push(format!("unattributed {} MB", smb(self.unattributed_bytes)));
        parts.push(format!(
            "card heaps free {} (streamed {}, non-texheap/card_pool {})",
            mb(self.streamed_free + self.non_texheap_free),
            mb(self.streamed_free),
            mb(self.non_texheap_free),
        ));
        if self.breakdown.untagged_objects > 0 {
            parts.push(format!("untagged {}", self.breakdown.untagged_objects));
        }
        format!(" [no-pool breakdown: {}]", parts.join(", "))
    }
}

fn add(pool: Pool, place: Place, bytes: u64) {
    BYTES[pool as usize][place as usize].fetch_add(bytes, Ordering::Relaxed);
}

fn sub(pool: usize, place: usize, bytes: u64) {
    BYTES[pool][place].fetch_sub(bytes, Ordering::Relaxed);
}

/// `resource`, made committed in a heap of `heap`'s properties, is counted
/// into `pool` until the host destroys it.
pub(crate) fn committed(pool: Pool, heap: &D3D12_HEAP_PROPERTIES, resource: &ID3D12Resource) {
    // SAFETY: a plain query of a live resource.
    let desc = unsafe { resource.GetDesc() };
    let bytes = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Width.next_multiple_of(64 << 10)
    } else {
        let Some(host) = crate::host::host() else { return };
        // SAFETY: a plain query on a live device.
        unsafe { host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes }
    };
    tag(resource, pool, place_of(heap), bytes);
}

/// `heap`, made for `pool` and used whole by it, is counted into it until
/// the host destroys it.
pub(crate) fn heap(pool: Pool, heap: &ID3D12Heap) {
    // SAFETY: a plain query of a live heap.
    let desc = unsafe { heap.GetDesc() };
    tag(heap, pool, place_of(&desc.Properties), desc.SizeInBytes);
}

/// A heap of `crate::heaps`' of `bytes` was made at `place`;
/// [`heap_of_pieces_gone`] when it is released.
pub(crate) fn heap_of_pieces(place: Place, bytes: u64) {
    HEAPS[place as usize].fetch_add(bytes, Ordering::Relaxed);
    crate::cutlog::made("heaps for buffers", bytes);
}

/// A heap [`heap_of_pieces`] counted was released.
pub(crate) fn heap_of_pieces_gone(place: Place, bytes: u64) {
    HEAPS[place as usize].fetch_sub(bytes, Ordering::Relaxed);
    crate::cutlog::gone("heaps for buffers", bytes);
}

/// A piece of `bytes` of a heap of `crate::heaps`' at `place` was taken for
/// `pool`; [`piece_back`] when it is given back.
pub(crate) fn piece(pool: Pool, place: Place, bytes: u64) {
    add(pool, place, bytes);
    IN_HEAPS[place as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// A piece [`piece`] counted was given back.
pub(crate) fn piece_back(pool: Pool, place: Place, bytes: u64) {
    sub(pool as usize, place as usize, bytes);
    IN_HEAPS[place as usize].fetch_sub(bytes, Ordering::Relaxed);
}

/// Counts `bytes` at `place` into `pool` until the host destroys `object`.
fn tag(object: &ID3D12Object, pool: Pool, place: Place, bytes: u64) {
    let tag = Box::into_raw(Box::new(Tag { methods: &METHODS, refs: AtomicU32::new(1), pool, place, bytes }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(tag.cast()) };
    // Counted first: the host may release the tag at once on a refusal.
    add(pool, place, bytes);
    crate::cutlog::made(pool.name(), bytes);
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own and releases it when it destroys the object.
    if let Err(e) = unsafe { object.SetPrivateDataInterface(&KEY, &unknown) } {
        // `unknown` goes here and takes the bytes out again.
        if UNTAGGED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(error = %e, pool = pool.name(), bytes, "memory account: a host object takes no private data and is not counted (said once; counted)");
        }
    }
}

/// A counted object's pool, place and bytes: private data of the object, a
/// minimal COM object (its first field the table of `IUnknown`'s three
/// methods) whose last release takes the bytes out.
#[repr(C)]
struct Tag {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: Pool,
    place: Place,
    bytes: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Tag::query, add_ref: Tag::add_ref, release: Tag::release };

/// The key of a [`Tag`] in an object's private data.
const KEY: GUID = GUID::from_u128(0x2b7e_41c9_d305_4a86_b1f2_6c0e_93a5_d71b);

impl Tag {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Tag`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Tag::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Tag`.
        unsafe { &*this.cast::<Tag>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Tag`.
        let left = unsafe { &*this.cast::<Tag>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `tag`.
            let tag = unsafe { Box::from_raw(this.cast::<Tag>()) };
            sub(tag.pool as usize, tag.place as usize, tag.bytes);
            crate::cutlog::gone(tag.pool.name(), tag.bytes);
        }
        left
    }
}

/// The account as it stands.
pub(crate) struct Account {
    /// Bytes by pool and place.
    pub(crate) pools: [[u64; 2]; N],
    /// The free space of the layer's heaps by place, and of it what is in
    /// the streamed textures' heaps (on the card).
    pub(crate) free: [u64; 2],
    pub(crate) streamed_free: u64,
}

impl Account {
    /// What the layer took at `place`: its pools and its heaps' free space.
    pub(crate) fn total(&self, place: Place) -> u64 {
        self.pools.iter().map(|p| p[place as usize]).sum::<u64>() + self.free[place as usize]
    }

    /// The pools at `place` with bytes, largest first.
    pub(crate) fn largest(&self, place: Place) -> Vec<(Pool, u64)> {
        let mut pools: Vec<(Pool, u64)> =
            POOLS.iter().map(|&p| (p, self.pools[p as usize][place as usize])).filter(|&(_, b)| b > 0).collect();
        pools.sort_by_key(|&(_, b)| std::cmp::Reverse(b));
        pools
    }
}

/// Reads the account: atomics, and D3D12 Memory Allocator's own counts
/// (`crate::texheap::bytes`, under the allocator's budget lock, which it
/// writes only when it asks the system for the budget; no lock of the
/// layer's).
pub(crate) fn now() -> Account {
    let mut pools = [[0u64; 2]; N];
    for (p, bytes) in pools.iter_mut().zip(&BYTES) {
        *p = [0, 1].map(|i| bytes[i].load(Ordering::Relaxed));
    }
    let free_of = |i: usize| HEAPS[i].load(Ordering::Relaxed).saturating_sub(IN_HEAPS[i].load(Ordering::Relaxed));
    let mut free = [free_of(0), free_of(1)];
    let [heaps, taken] = crate::texheap::bytes().unwrap_or_default();
    // With those made ahead: the system's count has them too.
    let streamed_free = heaps.saturating_sub(taken) + crate::texheap::ready();
    pools[Pool::Streamed as usize][Place::Card as usize] += taken;
    let textures = &mut pools[Pool::Textures as usize][Place::Card as usize];
    *textures = textures.saturating_sub(crate::coldtargets::away_bytes());
    free[Place::Card as usize] += streamed_free;
    Account { pools, free, streamed_free }
}

/// The title's write-combined heap's allocator object, 0 until named
/// ([`title_wc_heap`]).
static TITLE_WC_HEAP: AtomicU64 = AtomicU64::new(0);

/// Names the title's write-combined heap's allocator (the object's address;
/// `larp_game::hooks::Capacities::wc_heap_allocator`), for the line's
/// reading of how full that heap is: the title stops at a break when an
/// allocation finds no room in it.
pub fn title_wc_heap(allocator: usize) {
    TITLE_WC_HEAP.store(allocator as u64, Ordering::Relaxed);
}

/// The title's write-combined heap as its allocator counts it: bytes
/// handed out, the heap's size, and the largest allocation made so far.
/// Zeros before the title made the heap.
fn title_wc_heap_use() -> Option<[u64; 3]> {
    let allocator = TITLE_WC_HEAP.load(Ordering::Relaxed) as usize;
    if allocator == 0 {
        return None;
    }
    // SAFETY: a static object of the title's image, named by the build's
    // table; three aligned u64 fields the title writes under its own lock,
    // read here as figures for a log line.
    Some([88, 48, 128].map(|at| unsafe { ((allocator + at) as *const u64).read_volatile() }))
}

/// How often the line is written.
const EVERY: Duration = Duration::from_secs(30);
/// How often the line is written when `LARP_MEM_LOG=1` is set in release builds.
const EVERY_MEM_LOG: Duration = Duration::from_secs(10);

fn mem_log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_MEM_LOG").as_deref() == Ok("1"))
}

/// When the line was last written, in milliseconds from [`START`]; whether
/// the card's use was above its budget at the last look.
static START: OnceLock<Instant> = OnceLock::new();
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static OVER: AtomicBool = AtomicBool::new(false);

/// Once a second (the frame line's): writes the account's line every
/// [`EVERY`], and at once when the card's use first passes its budget.
pub(crate) fn second() {
    let force_info = mem_log_enabled();
    if !force_info && !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    let start = *START.get_or_init(Instant::now);
    let now = start.elapsed().as_millis() as u64;
    let groups = crate::host::host().and_then(|h| h.video_memory_groups());
    let over = groups.is_some_and(|[own, _]| own[1] > own[0]);
    let was_over = OVER.swap(over, Ordering::Relaxed);
    let passed = over && !was_over;
    let every = if force_info { EVERY_MEM_LOG } else { EVERY };
    if !passed && now < WRITTEN.load(Ordering::Relaxed) + every.as_millis() as u64 {
        return;
    }
    WRITTEN.store(now, Ordering::Relaxed);
    line(groups, passed, force_info);
}

/// The account's line. The kept mip textures' bytes in it are read under
/// the mip handles' lock (`crate::mips::kept_bytes`): once a line, not by
/// the panel.
fn line(groups: Option<[[u64; 4]; 2]>, passed: bool, as_info: bool) {
    let mb = |b: u64| b >> 20;
    let a = now();
    let kept = crate::mips::kept_bytes();
    let list = |place: Place| {
        a.largest(place)
            .iter()
            .map(|&(p, b)| {
                if p == Pool::Streamed {
                    format!("{} {} (kept mip textures {})", p.name(), mb(b), mb(kept))
                } else {
                    format!("{} {}", p.name(), mb(b))
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let card = a.total(Place::Card);
    let system = groups.map_or_else(
        || "the system reports no figures".to_owned(),
        |[own, shared]| {
            let hint = nopool_hint(&a, own[1], own[0], crate::pipeline::live_host_count());
            format!(
                "the system's count: the card's own memory in use {} of a budget of {}, the PC's shared with the card in \
                 use {} of {}; on the card and in no pool (the runtime's and the driver's, DLSS's, the swap chain, \
                 pipelines, descriptor heaps): {}{}",
                mb(own[1]),
                mb(own[0]),
                mb(shared[1]),
                mb(shared[0]),
                hint.no_pool_bytes / (1 << 20),
                hint.format_summary()
            )
        },
    );
    let msg = format!(
        "the layer's memory on the host device, MB{}: on the card {}: {}; free in the layer's heaps there {} (of it in the \
         streamed textures' heaps {}); in the PC's memory {}: {}; free in the layer's heaps there {}; {}{}{}{}",
        if passed { ", as the card's use passes its budget" } else { "" },
        mb(card),
        list(Place::Card),
        mb(a.free[0]),
        mb(a.streamed_free),
        mb(a.total(Place::Pc)),
        list(Place::Pc),
        mb(a.free[1]),
        system,
        match title_wc_heap_use() {
            Some([used, size, largest]) if size > 0 => format!(
                "; the title's write-combined heap: {} of {} handed out, its largest allocation {}{}",
                mb(used),
                mb(size),
                mb(largest),
                match crate::wcdemand::figures() {
                    Some(([now, most, outside, refused], [commits, commit_ms, decommits, decommit_ms])) => format!(
                        ", committed for it {} (at most {}), {outside} pages committed for an access outside an \
                         allocation, {refused} commits refused, {commits:.1} commits ({commit_ms:.3} ms) and \
                         {decommits:.1} decommits ({decommit_ms:.3} ms) a frame",
                        mb(now),
                        mb(most)
                    ),
                    None => ", committed whole".to_owned(),
                }
            ),
            _ => String::new(),
        },
        match UNTAGGED.load(Ordering::Relaxed) {
            0 => String::new(),
            n => format!("; {n} objects not counted (they took no private data)"),
        },
        crate::cardmem::line(&a, kept)
    );
    if as_info {
        tracing::info!("{msg}");
    } else {
        tracing::debug!("{msg}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nopool_kinds_have_unique_discriminants_and_names() {
        for (i, kind) in NO_POOL_KINDS.iter().enumerate() {
            assert_eq!(*kind as usize, i);
            assert!(!kind.name().is_empty());
        }
        assert_eq!(NO_POOL_KINDS.len(), NO_POOL_N);
    }

    #[test]
    fn sub_sat_never_underflows() {
        let c = AtomicU64::new(10);
        sub_sat(&c, 4);
        assert_eq!(c.load(Ordering::Relaxed), 6);
        sub_sat(&c, 99);
        assert_eq!(c.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn nopool_hint_explains_positive_negative_and_attributed_gaps() {
        let mut breakdown = NoPoolBreakdown::default();
        breakdown.bytes[NoPoolKind::DescriptorHeaps as usize] = 128 << 20;
        breakdown.counts[NoPoolKind::DescriptorHeaps as usize] = 2;
        breakdown.bytes[NoPoolKind::SwapChain as usize] = 64 << 20;
        breakdown.counts[NoPoolKind::SwapChain as usize] = 3;
        breakdown.untagged_objects = 1;

        let hint = nopool_hint_with(
            8 << 30,
            600 << 20,
            400 << 20,
            10 << 30,
            11 << 30,
            18_000,
            breakdown,
        );
        assert_eq!(hint.no_pool_bytes, 2 << 30);
        assert_eq!(hint.unattributed_bytes, (2 << 30) - (192 << 20));
        assert_eq!(hint.non_texheap_free, 200 << 20);
        assert_eq!(hint.streamed_free, 400 << 20);
        let text = hint.format_summary();
        assert!(text.contains("descriptor heaps 128 (2)"), "{text}");
        assert!(text.contains("swap chain 64 (3)"), "{text}");
        assert!(text.contains("live pipelines 18000"), "{text}");
        assert!(text.contains("non-texheap/card_pool 200"), "{text}");
        assert!(text.contains("untagged 1"), "{text}");
        assert!(!text.contains("query heaps"), "{text}");

        // Negative overshoot when tracked sizes exceed DXGI resident bytes.
        let neg = nopool_hint_with(10 << 30, 100 << 20, 150 << 20, 9 << 30, 10 << 30, 0, NoPoolBreakdown::default());
        assert_eq!(neg.no_pool_bytes, -(1 << 30));
        assert_eq!(neg.unattributed_bytes, -(1 << 30));
        assert_eq!(neg.non_texheap_free, 0);
        assert!(!neg.format_summary().contains("live pipelines"));
    }

    #[test]
    fn nopool_tag_com_lifecycle_updates_counters() {
        let kind = NoPoolKind::Overlay;
        let before_b = NO_POOL_BYTES[kind as usize].load(Ordering::Relaxed);
        let before_c = NO_POOL_COUNTS[kind as usize].load(Ordering::Relaxed);

        let raw = Box::into_raw(Box::new(NoPoolTag {
            methods: &NO_POOL_METHODS,
            refs: AtomicU32::new(1),
            kind,
            bytes: 4096,
        }));
        add_nopool(kind, 4096);
        assert_eq!(NO_POOL_BYTES[kind as usize].load(Ordering::Relaxed), before_b + 4096);
        assert_eq!(NO_POOL_COUNTS[kind as usize].load(Ordering::Relaxed), before_c + 1);

        // SAFETY: `raw` is a live `NoPoolTag` we own exclusively.
        unsafe {
            let mut queried: *mut c_void = std::ptr::null_mut();
            assert_eq!(NoPoolTag::query(raw.cast(), &IUnknown::IID, &mut queried), windows::Win32::Foundation::S_OK);
            assert_eq!(queried, raw.cast());
            assert_eq!(NoPoolTag::release(queried), 1);
            // Bytes stay accounted until the final release.
            assert_eq!(NO_POOL_BYTES[kind as usize].load(Ordering::Relaxed), before_b + 4096);
            assert_eq!(NoPoolTag::release(raw.cast()), 0);
        }
        assert_eq!(NO_POOL_BYTES[kind as usize].load(Ordering::Relaxed), before_b);
        assert_eq!(NO_POOL_COUNTS[kind as usize].load(Ordering::Relaxed), before_c);
    }
}
