//! One P78 build flight bounded by the DIRECT submission that produced its
//! inputs (`LARP_T4_P78_BUILDS`, on by default: `0`/`off`/`false`/`no`
//! turns it off; promoted after the Wave 3 `steady-turbo` / `drive-turbo`
//! routes).
//!
//! Ported from larp-more-better v0.6.3 `crates/larp-gpu/src/t4.rs`
//! (GPL-3.0-or-later). The acceleration-structure builds of the P78
//! preparation cohort are recorded twice into a [`Packet`]: once for a
//! dedicated COMPUTE queue ([`Queue`]) and once for DIRECT, the legal
//! fallback for synchronous submissions, repeated recordings and refused
//! windows. A [`Window`] runs the COMPUTE copy beside the DIRECT lists that
//! follow its producer up to the first one that joins it ([`first_join`]):
//! COMPUTE waits for the producer's signal, DIRECT waits for the builds
//! before the joining list ([`Queue::flight`]). Fence boundaries never move.
//!
//! The builds in a packet are ordered by UAV barriers wherever a later build
//! reads or overwrites what an earlier one wrote ([`BuildOrder`]); the
//! scratch buffer is the packet's own and every build has its own range of
//! it.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// The queue type the packet's builds run on.
pub(crate) const COMPUTE_TYPE: D3D12_COMMAND_LIST_TYPE = D3D12_COMMAND_LIST_TYPE_COMPUTE;

/// Whether P78 builds may run on the dedicated compute queue. Default on.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = switched_on(std::env::var("LARP_T4_P78_BUILDS").ok().as_deref());
        tracing::info!(
            on,
            "perf: P78 builds on dedicated compute (LARP_T4_P78_BUILDS)"
        );
        on
    })
}

/// Whether a default-on switch's value leaves it on: unset or anything but
/// `0`, `off`, `false` or `no` (trimmed, any case).
fn switched_on(value: Option<&str>) -> bool {
    crate::perf_flags::flag_on_default_on(value)
}

/// Exact P78 preparation shaders from the P78 capture cohort. The four
/// tail shaders always stay on DIRECT and cannot identify a build prefix.
pub(crate) fn preparation(hash: &str) -> bool {
    matches!(
        hash,
        "90a0692af4320129"
            | "3cf39f4495b908d0"
            | "8f9eb68d0c6dd5cf"
            | "dd24ff46af3ae6ee"
            | "e06a21f3cea46973"
            | "75bd00da58a1615c"
            | "4518151afe8c6c09"
            | "f16876929fa64f9f"
    )
}

/// Why the DIRECT lists beside a flight stop and join it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Join {
    /// A list reads or writes acceleration structures.
    Consumer,
    /// A list picks views the host cannot follow, or runs unmodelled steps.
    UnknownPick,
    /// A list touches a resource the producer touches.
    SharedResource,
    /// A list holds a barrier the flight cannot be proven past.
    Barrier,
    /// A fence mark ends the window.
    Signal,
    /// The submission ends the window.
    SubmissionEnd,
}

/// The first reason a list beside the flight joins it, most specific first.
pub(crate) fn first_join(rt: bool, unknown: bool, shared: bool, barrier: bool) -> Option<Join> {
    if rt {
        Some(Join::Consumer)
    } else if unknown {
        Some(Join::UnknownPick)
    } else if shared {
        Some(Join::SharedResource)
    } else if barrier {
        Some(Join::Barrier)
    } else {
        None
    }
}

/// Why a packet stayed on DIRECT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reject {
    Unidentified,
    QueryOrSplit,
    BuildEffects,
    Allocation,
    ComputeQueue,
    Repeated,
    EmptyWindow,
    NotDirect,
    GateWait,
    Compaction,
    ScratchCap,
    Snapshot,
}

/// The lists of a submission a flight spans: the packet's DIRECT place and
/// the first list that joins it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Window {
    pub(crate) packet: usize,
    pub(crate) join: usize,
}

impl Window {
    /// The farthest a window from `packet` may reach: the first group end
    /// past it within the title's lists (`runs_end`), else their end.
    pub(crate) fn limit(packet: usize, runs_end: usize, ends: &[usize]) -> (usize, Join) {
        match ends
            .iter()
            .copied()
            .find(|&end| end > packet && end <= runs_end)
        {
            Some(end) => (end, Join::Signal),
            None => (runs_end, Join::SubmissionEnd),
        }
    }

    /// A window with at least one list beside the flight.
    pub(crate) fn new(packet: usize, join: usize) -> Option<Self> {
        (join > packet + 1).then_some(Self { packet, join })
    }

    /// The window after `prefix` lists were prepended to the submission.
    pub(crate) fn shifted(self, prefix: usize) -> Self {
        Self {
            packet: self.packet + prefix,
            join: self.join + prefix,
        }
    }

    /// Group ends of the lists before the packet, and those from the join
    /// on, relative to the join.
    pub(crate) fn ends(self, all: &[usize]) -> (&[usize], Vec<usize>) {
        let first = all.partition_point(|&end| end <= self.packet);
        (
            &all[..first],
            all[first..].iter().map(|end| end - self.join).collect(),
        )
    }
}

static WINDOWS: AtomicU64 = AtomicU64::new(0);
static DIRECT_BESIDE: AtomicU64 = AtomicU64::new(0);
static RING_CHECKED: AtomicU64 = AtomicU64::new(0);
static RING_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static REJECTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static JOINS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) fn rejected(why: Reject) {
    REJECTS[why as usize].fetch_add(1, Relaxed);
}

pub(crate) fn window(reason: Join, beside: usize) {
    WINDOWS.fetch_add(1, Relaxed);
    DIRECT_BESIDE.fetch_add(beside as u64, Relaxed);
    JOINS[reason as usize].fetch_add(1, Relaxed);
}

/// The flight counters, when the switch is on.
pub(crate) fn report() {
    if !enabled() {
        return;
    }
    tracing::info!(
        t4_windows = WINDOWS.load(Relaxed),
        t4_direct_beside = DIRECT_BESIDE.load(Relaxed),
        t4_first_join_reason = ?JOINS.each_ref().map(|v| v.load(Relaxed)),
        t4_ring_checked = RING_CHECKED.load(Relaxed),
        t4_ring_check_kind = "private resource provenance and range",
        t4_ring_mismatches = RING_MISMATCHES.load(Relaxed),
        t4_rejected_reasons = ?REJECTS.each_ref().map(|v| v.load(Relaxed)),
        "P78 build flight counters"
    );
}

/// The dedicated COMPUTE queue and its fence.
pub(crate) struct Queue {
    pub(crate) queue: ID3D12CommandQueue,
    pub(crate) fence: ID3D12Fence,
}

// Both timelines advance monotonically. Never treat D3D12's removed-device
// sentinel as successful completion and never wait on the CPU.
fn needs_wait(completed: u64, ready: u64) -> bool {
    completed == u64::MAX || completed < ready
}

impl Queue {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        // SAFETY: ordinary D3D12 queue and fence creation.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: COMPUTE_TYPE,
                    ..Default::default()
                })?;
            crate::host::name(&queue, || "T4 P78 compute queue".to_owned());
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(Self { queue, fence })
        }
    }

    /// One flight: `compute` runs on this queue once `direct`'s `fence`
    /// reached `ready` (the producer's signal), `beside` runs on `direct`
    /// meanwhile, and `direct` then goes behind the builds before anything
    /// sent to it after this call. This queue's fence takes `ready` too.
    ///
    /// # Safety
    /// Closed lists of the proper types; `ready` is signalled on `direct`
    /// behind every list the builds read, and the caller keeps the packet
    /// and its inputs until `direct` passes its next signal.
    pub(crate) unsafe fn flight(
        &self,
        direct: &ID3D12CommandQueue,
        fence: &ID3D12Fence,
        ready: u64,
        compute: &ID3D12CommandList,
        beside: &[Option<ID3D12CommandList>],
    ) -> windows::core::Result<()> {
        // SAFETY: as the caller promises.
        unsafe {
            if needs_wait(fence.GetCompletedValue(), ready) {
                self.queue.Wait(fence, ready)?;
            }
            self.queue.ExecuteCommandLists(&[Some(compute.clone())]);
            self.queue.Signal(&self.fence, ready)?;
            if !beside.is_empty() {
                direct.ExecuteCommandLists(beside);
            }
            if needs_wait(self.fence.GetCompletedValue(), ready) {
                direct.Wait(&self.fence, ready)?;
            }
            Ok(())
        }
    }
}

/// A DIRECT-produced, private post-remap TLAS instance allocation, still
/// held by the producing list. Both packet variants read these exact
/// bytes, after the remap and its UAV-to-SRV transition on DIRECT.
#[derive(Clone)]
pub(crate) struct Snapshot {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) len: u64,
}

impl Snapshot {
    fn verifies(&self, gpu: u64, count: u32) -> bool {
        // SAFETY: this is the held private buffer that DIRECT filled.
        let (base, width) = unsafe {
            (
                self.buffer.GetGPUVirtualAddress(),
                self.buffer.GetDesc().Width,
            )
        };
        verifies_snapshot(base, width, self.len, gpu, count)
    }
}

fn verifies_snapshot(base: u64, width: u64, len: u64, gpu: u64, count: u32) -> bool {
    gpu != 0 && gpu == base && u64::from(count) * 64 == len && len <= width
}

/// One build of a packet.
pub(crate) struct Build<'a> {
    pub(crate) desc: &'a D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    pub(crate) scratch_bytes: u64,
    pub(crate) result_bytes: u64,
    pub(crate) snapshot: Option<&'a Snapshot>,
}

/// The builds recorded since the last UAV barrier of a packet: a build that
/// reads a bottom-level result written since (a top-level build), or whose
/// result or scratch overlaps one written since, needs a barrier first.
#[derive(Default)]
pub(crate) struct BuildOrder {
    bottom: bool,
    written: Vec<(u64, u64)>,
}

impl BuildOrder {
    /// Notes a build; true when a UAV barrier must go ahead of it (and the
    /// batch starts over with it).
    pub(crate) fn push(
        &mut self,
        top: bool,
        dest: u64,
        dest_bytes: u64,
        scratch: u64,
        scratch_bytes: u64,
    ) -> bool {
        let ranges = [
            (dest, dest.saturating_add(dest_bytes)),
            (scratch, scratch.saturating_add(scratch_bytes)),
        ];
        let overlaps = ranges
            .iter()
            .any(|&(a, b)| a < b && self.written.iter().any(|&(c, d)| a < d && c < b));
        let barrier = (top && self.bottom) || overlaps;
        if barrier {
            self.bottom = false;
            self.written.clear();
        }
        self.bottom |= !top;
        self.written
            .extend(ranges.into_iter().filter(|&(a, b)| a < b));
        barrier
    }
}

/// A global UAV barrier: every build recorded so far is done before the next.
fn order_builds(list: &ID3D12GraphicsCommandList4) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    // SAFETY: an open list; a global barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

struct Recording {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList4,
}

impl Recording {
    fn new(
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        label: &'static str,
    ) -> windows::core::Result<Self> {
        // SAFETY: allocator and list use the same type.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList4 =
                device.CreateCommandList(0, kind, &allocator, None)?;
            crate::host::name(&list, || label.to_owned());
            list.Close()?;
            Ok(Self { allocator, list })
        }
    }

    fn record(
        &self,
        builds: &[Build<'_>],
        scratch: &ID3D12Resource,
        offsets: &[u64],
    ) -> windows::core::Result<ID3D12CommandList> {
        let mut order = BuildOrder::default();
        // SAFETY: this pair only returns to the pool when the producer's
        // joined fence has retired. The producer also holds every build input.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            let gpu = scratch.GetGPUVirtualAddress();
            let common = D3D12_RESOURCE_STATE_COMMON;
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            self.list
                .ResourceBarrier(&[crate::host::transition(scratch, common, uav)]);
            for (build, &offset) in builds.iter().zip(offsets) {
                let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    ScratchAccelerationStructureData: gpu + offset,
                    ..*build.desc
                };
                let top =
                    desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
                if order.push(
                    top,
                    desc.DestAccelerationStructureData,
                    build.result_bytes,
                    desc.ScratchAccelerationStructureData,
                    build.scratch_bytes,
                ) {
                    order_builds(&self.list);
                }
                self.list.BuildRaytracingAccelerationStructure(&desc, None);
            }
            order_builds(&self.list);
            self.list
                .ResourceBarrier(&[crate::host::transition(scratch, uav, common)]);
            self.list.Close()?;
            self.list.cast()
        }
    }
}

struct PacketMemory {
    direct: Recording,
    compute: Recording,
    scratch: ID3D12Resource,
    cap: u64,
}

/// The most scratch one packet may use, and the most retired packets' memory
/// kept for reuse (the host device is process-wide).
const SCRATCH_MOST: u64 = 64 << 20;
const SPARES_MOST: usize = 4;

static SPARES: Mutex<Vec<PacketMemory>> = Mutex::new(Vec::new());

/// Whether retired packet memory of `cap` bytes joins `spares`.
fn keeps_spare(spares: &[u64], cap: u64) -> bool {
    spares.len() < SPARES_MOST && cap + spares.iter().sum::<u64>() <= SCRATCH_MOST
}

/// Each build's scratch offset (256-byte aligned) and the bytes they need.
fn scratch_layout(sizes: impl IntoIterator<Item = u64>) -> Result<(Vec<u64>, u64), Reject> {
    let mut total = 0u64;
    let mut offsets = Vec::new();
    for size in sizes {
        offsets.push(total);
        let size = size
            .max(256)
            .checked_next_multiple_of(256)
            .ok_or(Reject::ScratchCap)?;
        total = total
            .checked_add(size)
            .filter(|&total| total <= SCRATCH_MOST)
            .ok_or(Reject::ScratchCap)?;
    }
    Ok((offsets, total))
}

/// The builds of one P78 window, recorded for COMPUTE and for DIRECT.
pub(crate) struct Packet {
    pub(crate) direct: ID3D12CommandList,
    pub(crate) compute: ID3D12CommandList,
    memory: Option<PacketMemory>,
}

impl Drop for Packet {
    fn drop(&mut self) {
        let mut spares = SPARES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(memory) = self.memory.take()
            && keeps_spare(
                &spares.iter().map(|p| p.cap).collect::<Vec<_>>(),
                memory.cap,
            )
        {
            spares.push(memory);
        }
    }
}

impl Packet {
    pub(crate) fn record(host: &crate::host::Host, builds: &[Build<'_>]) -> Result<Self, Reject> {
        let (offsets, scratch_bytes) = scratch_layout(builds.iter().map(|b| b.scratch_bytes))?;
        for build in builds {
            let input = &build.desc.Inputs;
            if input.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
                && input.NumDescs > 0
            {
                // SAFETY: the union contains InstanceDescs for a top-level build.
                let gpu = unsafe { input.Anonymous.InstanceDescs };
                RING_CHECKED.fetch_add(1, Relaxed);
                if !build
                    .snapshot
                    .is_some_and(|snapshot| snapshot.verifies(gpu, input.NumDescs))
                {
                    RING_MISMATCHES.fetch_add(1, Relaxed);
                    return Err(Reject::Snapshot);
                }
            }
        }
        let cap = scratch_bytes.max(256).next_power_of_two();
        let reusable = {
            let mut spares = SPARES.lock().unwrap_or_else(|e| e.into_inner());
            spares
                .iter()
                .enumerate()
                .filter(|(_, p)| p.cap >= cap)
                .min_by_key(|(_, p)| p.cap)
                .map(|(i, _)| i)
                .map(|i| spares.swap_remove(i))
        };
        let memory = match reusable {
            Some(memory) => memory,
            None => PacketMemory {
                scratch: host
                    .uav_buffer(crate::hostmem::Pool::Bind, cap)
                    .ok_or(Reject::Allocation)?,
                direct: Recording::new(
                    &host.device,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    "T4 P78 DIRECT fallback",
                )
                .map_err(|_| Reject::Allocation)?,
                compute: Recording::new(&host.device, COMPUTE_TYPE, "T4 P78 RTAS builds")
                    .map_err(|_| Reject::Allocation)?,
                cap,
            },
        };
        let direct = memory
            .direct
            .record(builds, &memory.scratch, &offsets)
            .map_err(|_| Reject::Allocation)?;
        let compute = memory
            .compute
            .record(builds, &memory.scratch, &offsets)
            .map_err(|_| Reject::Allocation)?;
        Ok(Self {
            direct,
            compute,
            memory: Some(memory),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_by_default() {
        for on in [None, Some(""), Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some("yes"), Some("2")] {
            assert!(switched_on(on), "{on:?}");
        }
        for off in ["0", " 0 ", "off", "OFF", "false", "False", "no", "NO
"] {
            assert!(!switched_on(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn p78_admission_excludes_the_tail_and_partial_ids() {
        assert!(preparation("90a0692af4320129"));
        assert!(preparation("f16876929fa64f9f"));
        assert!(!preparation("90a0692a"));
        assert!(!preparation("72f552f4553fb5f9"));
    }

    #[test]
    fn unknown_picks_and_conservative_barriers_join() {
        assert_eq!(
            first_join(false, true, false, false),
            Some(Join::UnknownPick)
        );
        assert_eq!(first_join(false, false, false, true), Some(Join::Barrier));
        assert_eq!(first_join(true, true, true, true), Some(Join::Consumer));
        assert_eq!(
            first_join(false, false, true, false),
            Some(Join::SharedResource)
        );
        assert_eq!(first_join(false, false, false, false), None);
    }

    #[test]
    fn only_completed_dependencies_can_skip_a_queue_wait() {
        for ready in 1..=128 {
            assert!(needs_wait(ready - 1, ready));
            assert!(!needs_wait(ready, ready));
            assert!(!needs_wait(ready + 1, ready));
            assert!(needs_wait(u64::MAX, ready));
        }
    }

    #[test]
    fn windows_require_beside_work_and_preserve_the_join_group() {
        assert_eq!(Window::new(4, 5), None);
        assert_eq!(Window::limit(4, 7, &[2, 7, 9]), (7, Join::Signal));
        assert_eq!(Window::limit(4, 7, &[2, 9]), (7, Join::SubmissionEnd));
        let window = Window::new(4, 7).unwrap().shifted(2);
        assert_eq!(window, Window { packet: 6, join: 9 });
        assert_eq!(window.ends(&[4, 9, 11]), (&[4][..], vec![0, 2]));
    }

    #[test]
    fn instance_snapshot_matches_the_exact_remapped_extent() {
        assert!(verifies_snapshot(4096, 256, 128, 4096, 2));
        assert!(!verifies_snapshot(4096, 256, 128, 4096, 3));
        assert!(!verifies_snapshot(4096, 256, 128, 4096 + 64, 2));
        assert!(!verifies_snapshot(4096, 64, 128, 4096, 2));
        assert!(!verifies_snapshot(0, 256, 0, 0, 0));
    }

    #[test]
    fn builds_are_ordered_only_where_one_reads_or_overlaps_another() {
        let mut order = BuildOrder::default();
        // Two independent BLAS builds share no range: no barrier between.
        assert!(!order.push(false, 0x1000, 0x100, 0x9000, 0x100));
        assert!(!order.push(false, 0x2000, 0x100, 0x9100, 0x100));
        // The TLAS reads their results.
        assert!(order.push(true, 0x3000, 0x100, 0x9200, 0x100));
        // A second TLAS after it reads no bottom-level result of this batch.
        assert!(!order.push(true, 0x4000, 0x100, 0x9300, 0x100));
        // Overwriting the first TLAS's result needs one.
        assert!(order.push(true, 0x3080, 0x100, 0x9400, 0x100));
        // So does reusing scratch written since.
        assert!(!order.push(false, 0x5000, 0x100, 0x9500, 0x100));
        assert!(order.push(false, 0x6000, 0x100, 0x9500, 0x80));
    }

    #[test]
    fn scratch_is_aligned_per_build_and_capped() {
        assert_eq!(scratch_layout([1, 300, 256]), Ok((vec![0, 256, 768], 1024)));
        assert_eq!(scratch_layout([]), Ok((vec![], 0)));
        assert_eq!(scratch_layout([SCRATCH_MOST]), Ok((vec![0], SCRATCH_MOST)));
        assert_eq!(scratch_layout([SCRATCH_MOST, 1]), Err(Reject::ScratchCap));
        assert_eq!(scratch_layout([u64::MAX]), Err(Reject::ScratchCap));
    }

    #[test]
    fn retired_packet_memory_is_pooled_within_its_bounds() {
        assert!(keeps_spare(&[], SCRATCH_MOST));
        assert!(!keeps_spare(&[], SCRATCH_MOST + 1));
        assert!(keeps_spare(&[1 << 20; 3], 1 << 20));
        assert!(!keeps_spare(&[1 << 20; 4], 1 << 20));
        assert!(!keeps_spare(&[SCRATCH_MOST / 2, SCRATCH_MOST / 2], 256));
    }

    #[test]
    fn counters_index_every_reason() {
        rejected(Reject::Snapshot);
        window(Join::SubmissionEnd, 2);
        assert!(REJECTS[Reject::Snapshot as usize].load(Relaxed) >= 1);
        assert!(JOINS[Join::SubmissionEnd as usize].load(Relaxed) >= 1);
        assert!(DIRECT_BESIDE.load(Relaxed) >= 2);
    }
}
