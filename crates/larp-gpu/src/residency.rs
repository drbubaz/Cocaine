//! Asynchronous paging for committed, read-only textures, and WDDM
//! residency priorities for the host's heaps and committed buffers.
//! Paging adapted from iPixzl/larp, a0267cf. Bounded paging waits,
//! `DENY_OVERBUDGET` admission and the four-tier priorities adapted from
//! larp-more-better v0.6.1 (`residency.rs`, GPL-3.0-or-later).
//! Committed texture tiers adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use smallvec::SmallVec;
use windows::Win32::Foundation::{CloseHandle, E_NOINTERFACE, E_NOTIMPL, ERROR_TIMEOUT, HANDLE, WAIT_FAILED};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

/// Midpoint between `D3D12_RESIDENCY_PRIORITY_NORMAL` (`0x7800_0000`) and
/// `D3D12_RESIDENCY_PRIORITY_HIGH` (`0xA001_0000`).
const PRIORITY_ELEVATED: D3D12_RESIDENCY_PRIORITY = D3D12_RESIDENCY_PRIORITY(0x9000_0000_u32 as i32);

/// WDDM residency tier of a committed resource or an `ID3D12Heap`, within
/// D3D12's guaranteed range (`LOW`..=`HIGH`; `MAXIMUM` is not guaranteed).
/// Under memory pressure the video memory manager trims the lower tiers
/// first, so frame targets and card-local heaps outlive staging buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Priority {
    /// Render targets, depth, frame generation surfaces and card-local
    /// buffer heaps (`D3D12_RESIDENCY_PRIORITY_HIGH`).
    Critical,
    /// Shader-writable card buffers and CPU-visible card memory.
    Elevated,
    /// WDDM's default (`D3D12_RESIDENCY_PRIORITY_NORMAL`): streamed textures.
    #[allow(dead_code)]
    Normal,
    /// Upload, read-back and shared staging (`D3D12_RESIDENCY_PRIORITY_LOW`).
    Low,
}

impl Priority {
    pub(crate) const fn raw(self) -> D3D12_RESIDENCY_PRIORITY {
        match self {
            Self::Critical => D3D12_RESIDENCY_PRIORITY_HIGH,
            Self::Elevated => PRIORITY_ELEVATED,
            Self::Normal => D3D12_RESIDENCY_PRIORITY_NORMAL,
            Self::Low => D3D12_RESIDENCY_PRIORITY_LOW,
        }
    }

    const fn bucket(self) -> usize {
        self as usize
    }
}

/// Priorities set by tier (`[Critical, Elevated, Normal, Low]`), then failures.
static PRIORITY_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Cleared once the runtime reports `SetResidencyPriority` unsupported.
static PRIORITY_SUPPORTED: AtomicBool = AtomicBool::new(true);

fn flag_on(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| {
        !["0", "off", "false", "no"].iter().any(|off| v.eq_ignore_ascii_case(off))
    })
}

/// `LARP_RESIDENCY_PRIORITY` (default on; `0`/`off`/`false`/`no` turns it off).
pub(crate) fn priorities_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag_on(std::env::var("LARP_RESIDENCY_PRIORITY").ok().as_deref()))
}

/// Frame surfaces stay hot even when created as copy destinations or
/// UAV-only textures. Leave ordinary read-only textures at WDDM's default.
fn texture_priority(pool: crate::hostmem::Pool, flags: D3D12_RESOURCE_FLAGS) -> Option<Priority> {
    use crate::hostmem::Pool;
    if matches!(pool, Pool::FrameGen | Pool::RayReconstruction | Pool::Sharpen)
        || flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
        || flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
    {
        Some(Priority::Critical)
    } else if flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        Some(Priority::Elevated)
    } else {
        None
    }
}

/// Call at committed texture creation with the same pool as `hostmem::committed`.
/// For placed textures only the owning heap can receive a priority.
#[allow(dead_code)]
pub(crate) fn set_committed_texture(
    device: &ID3D12Device,
    texture: &ID3D12Resource,
    pool: crate::hostmem::Pool,
    flags: D3D12_RESOURCE_FLAGS,
) {
    if let Some(priority) = texture_priority(pool, flags) {
        set_resource(device, texture, priority);
    }
}

/// Sets the residency priority of a **committed** resource (never a placed
/// one: its heap's priority covers it, [`set_heap`]).
pub(crate) fn set_resource(device: &ID3D12Device, resource: &ID3D12Resource, priority: Priority) {
    if priorities_on() && PRIORITY_SUPPORTED.load(Ordering::Relaxed)
        && let Ok(pageable) = resource.cast::<ID3D12Pageable>()
    {
        set_pageable(device, pageable, priority);
    }
}

/// Sets the residency priority of `heap` and so of everything placed in it.
pub(crate) fn set_heap(device: &ID3D12Device, heap: &ID3D12Heap, priority: Priority) {
    if priorities_on() && PRIORITY_SUPPORTED.load(Ordering::Relaxed)
        && let Ok(pageable) = heap.cast::<ID3D12Pageable>()
    {
        set_pageable(device, pageable, priority);
    }
}

fn set_pageable(device: &ID3D12Device, pageable: ID3D12Pageable, priority: Priority) {
    set_pageables(device, &[Some(pageable)], &[priority]);
}

fn set_pageables(device: &ID3D12Device, objects: &[Option<ID3D12Pageable>], priorities: &[Priority]) {
    assert_eq!(objects.len(), priorities.len());
    assert!(objects.len() <= RECLAIM_BATCH_MAX);
    let Ok(device1) = device.cast::<ID3D12Device1>() else {
        if PRIORITY_SUPPORTED.swap(false, Ordering::Relaxed) {
            tracing::info!("residency: ID3D12Device1 unavailable; default residency priorities kept");
        }
        return;
    };
    let mut raw = [D3D12_RESIDENCY_PRIORITY_NORMAL; RECLAIM_BATCH_MAX];
    for (out, priority) in raw.iter_mut().zip(priorities) {
        *out = priority.raw();
    }
    let _driver = larp_tracy::zone!("driver: residency priorities set");
    // SAFETY: one initialized priority per live pageable, bounded above.
    match unsafe { device1.SetResidencyPriority(objects.len() as u32, objects.as_ptr(), raw.as_ptr()) } {
        Ok(()) => {
            for group in priorities.chunk_by(|a, b| a == b) {
                PRIORITY_COUNTS[group[0].bucket()].fetch_add(group.len() as u64, Ordering::Relaxed);
            }
        }
        Err(e) if e.code() == E_NOTIMPL || e.code() == E_NOINTERFACE => {
            if PRIORITY_SUPPORTED.swap(false, Ordering::Relaxed) {
                tracing::info!(error = %e, "residency: SetResidencyPriority unsupported; default priorities kept");
            }
        }
        Err(e) => {
            PRIORITY_COUNTS[4].fetch_add(objects.len() as u64, Ordering::Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::debug!(error = %e, ?priorities, "residency: SetResidencyPriority failed (said once)");
            }
        }
    }
}

/// Priorities set by tier (`[Critical, Elevated, Normal, Low]`) and failures.
#[allow(dead_code)]
pub(crate) fn priority_counts() -> [u64; 5] {
    PRIORITY_COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

/// How long a view of a title slot waits on the CPU for its texture's
/// paging before the slot is left unmade and retried
/// (`crate::descriptor::host::retry_paging_slots`).
const SETTLE_WAIT: Duration = Duration::from_millis(50);
/// How long a submission, or a view no sent list can read, waits.
const GATE_WAIT: Duration = Duration::from_secs(2);
/// Poll step where no event can be registered.
const PAGING_FALLBACK_POLL: Duration = Duration::from_millis(1);

/// Set when a paging fence timed out: title slot views stop waiting at all
/// and no texture is paged asynchronously until the paging queue drains.
static PAGING_BACKOFF: AtomicBool = AtomicBool::new(false);

/// The card's room under its target as of the last look, `u64::MAX` for
/// none known ([`note_room`]). Lock-free: [`enqueue`] runs on title threads.
static ROOM: AtomicU64 = AtomicU64::new(u64::MAX);

// LMB v0.8.0. A burst can need many private paging fences, but the
// free pool need not keep that high-water mark for the rest of the run.
const MAX_FREE_FENCES: usize = 64;

struct PagingEvent(Option<HANDLE>);

impl Drop for PagingEvent {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            // SAFETY: thread-owned event handle; closing it removes our handle
            // table entry while the kernel keeps the KEVENT alive if any fence
            // wait still references it.
            unsafe {
                let _ = CloseHandle(handle);
            }
        }
    }
}

fn push_capped<T>(pool: &mut Vec<T>, item: T, cap: usize) -> Option<T> {
    if pool.len() < cap {
        pool.push(item);
        None
    } else {
        Some(item)
    }
}

thread_local! {
    static PAGING_EVENT: PagingEvent = PagingEvent(
        // SAFETY: unnamed auto-reset event closed on thread exit by `PagingEvent::drop`.
        unsafe { CreateEventW(None, false, false, None) }.ok(),
    );
}

/// The card's room under its target (`crate::cardmem::Figures::target`);
/// `None`: no figures, or a budget of 0, which gives no limit.
fn room_of(figures: Option<crate::cardmem::Figures>) -> Option<u64> {
    figures.filter(|f| f.budget != 0).map(|f| f.target().saturating_sub(f.used))
}

/// Notes the card's room for [`enqueue`]'s admission (once a submission).
pub(crate) fn note_room(figures: Option<crate::cardmem::Figures>) {
    ROOM.store(room_of(figures).unwrap_or(u64::MAX), Ordering::Relaxed);
}

fn room() -> Option<u64> {
    Some(ROOM.load(Ordering::Relaxed)).filter(|&r| r != u64::MAX)
}

fn may_page_async(room: Option<u64>, backing_off: bool) -> bool {
    !backing_off && room != Some(0)
}

fn admits_async_paging() -> bool {
    may_page_async(room(), PAGING_BACKOFF.load(Ordering::Acquire))
}

// Committed read-only textures can be created before paging completes.
// Submitted lists wait on the GPU. A descriptor rewritten in place may
// already be visible to an earlier list, so its writer waits on the CPU.
// Placed resources stay under their heap's existing residency policy.

struct PagingFence {
    fence: ID3D12Fence,
    value: u64,
}

type Pageables = SmallVec<[Option<ID3D12Pageable>; 1]>;
type Retired = SmallVec<[(Pageables, Option<PagingFence>); 4]>;
type WaitedQueues = SmallVec<[usize; 2]>;

/// Keep the entire enqueue alive until its single fence signals. Record a wait only
/// once per queue, even across concurrent command list submissions.
#[must_use = "publish before exposing the texture to a list, slot or upload"]
pub(crate) struct Pending {
    // Textures use the original resource pointer, which can differ from
    // the pageable interface. Reclaim batches use their pageable pointers.
    resource: Option<usize>,
    objects: Pageables,
    fence: ID3D12Fence,
    value: u64,
    waited: WaitedQueues,
}

struct Paging {
    /// Fences whose last signal came, for the next enqueue (one fence per
    /// enqueue in flight: the paging queue need not signal them in order).
    free: Vec<PagingFence>,
    pending: Vec<Pending>,
}

// VODKA owns one device for the lifetime of the process.
static DEVICE: OnceLock<Option<ID3D12Device3>> = OnceLock::new();
static PAGING: Mutex<Paging> = Mutex::new(Paging {
    free: Vec::new(),
    pending: Vec::new(),
});

/// Entries in [`Paging::pending`]: 0 lets [`gate`] and [`settle`] go by
/// without the lock.
static PENDING: AtomicU64 = AtomicU64::new(0);

/// Textures made resident asynchronously, enqueues refused, CPU waits in
/// [`settle`], queue waits put by [`gate`].
static ASYNC_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn paging() -> std::sync::MutexGuard<'static, Paging> {
    PAGING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Unsignalled fences from refused enqueues are immediately reusable.
/// Drop any overflow only after unlocking the publication table.
fn recycle_fence(fence: PagingFence) {
    let excess = push_capped(&mut paging().free, fence, MAX_FREE_FENCES);
    drop(excess);
}

// LMB skips relief on large adapters (20 GB class and above). The local
// spill trim never waits for the driver or holds the paging lock.
const LARGE_CARD_VRAM: u64 = 19_968 << 20;

fn enqueue_with_retry<T, E>(
    mut enqueue: impl FnMut(D3D12_RESIDENCY_FLAGS) -> Result<T, E>,
    dedicated: impl FnOnce() -> u64,
    relieve: impl FnOnce(),
) -> Result<T, E> {
    let first = enqueue(D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET);
    if first.is_ok() || dedicated() >= LARGE_CARD_VRAM {
        return first;
    }
    relieve();
    enqueue(D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET)
}

/// A resource created with CREATE_NOT_RESIDENT must be enqueued before
/// publication. Older drivers keep the resident creation path.
pub(crate) fn texture_heap_flag(device: &ID3D12Device) -> D3D12_HEAP_FLAGS {
    if !admits_async_paging() {
        return D3D12_HEAP_FLAG_NONE;
    }
    let paging = DEVICE.get_or_init(|| {
        if !crate::perf_flags::async_resident() {
            return None;
        }
        device
            .cast::<ID3D12Device3>()
            .map_err(|err| {
                tracing::info!(%err, "ID3D12Device3 unavailable, using synchronous texture residency");
            })
            .ok()
    });
    if paging.is_some() {
        D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT
    } else {
        D3D12_HEAP_FLAG_NONE
    }
}

/// Hands `resource`, created not resident ([`texture_heap_flag`]), to the
/// paging queue. Keep the fence private during initialization. Until
/// publication no list can name this resource and no queue needs to wait.
/// On refusal the caller falls back to a resident creation.
pub(crate) fn enqueue(device: &ID3D12Device, resource: &ID3D12Resource) -> Option<Pending> {
    if !admits_async_paging() {
        ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let Ok(pageable) = resource.cast::<ID3D12Pageable>() else {
        return None;
    };
    let Some(Some(paging_device)) = DEVICE.get() else {
        return None;
    };
    // Creation and enqueue can enter the driver. Keep them out of the lock
    // used by queue submission. The caller has yet to publish the texture.
    let free = paging().free.pop();
    let f = match free {
        Some(f) => f,
        // SAFETY: a plain creation.
        None => match unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(fence) => PagingFence { fence, value: 0 },
            Err(_) => {
                ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                return None;
            }
        },
    };
    let value = f.value + 1;
    let objects: Pageables = smallvec::smallvec![Some(pageable)];
    // SAFETY: a live pageable of the device and a fence of ours, used by
    // this enqueue alone; the paging queue signals `value` once it is resident.
    // Both attempts deny overbudget paging. Never evict active targets to
    // admit a new texture. A second refusal keeps the resident fallback.
    let _driver = larp_tracy::zone!("driver: a texture made resident");
    let asked = enqueue_with_retry(
        |flags| unsafe { paging_device.EnqueueMakeResident(flags, &objects, &f.fence, value) },
        crate::cardmem::dedicated_bytes,
        || { let _ = crate::cardmem::trim_spill_now(); },
    );
    if let Err(e) = asked {
        recycle_fence(f);
        ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::info!(error = %e, "residency: EnqueueMakeResident refused; that texture made resident at its creation (said once)");
        }
        return None;
    }
    ASYNC_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    Some(Pending {
        resource: Some(resource.as_raw() as usize),
        objects,
        fence: f.fence,
        value,
        waited: WaitedQueues::new(),
    })
}

// Negative membership test for descriptor lookups. Collisions only cause
// an extra locked lookup. Writers are serialized by PAGING and publish
// the counts before exposing a resource, just like PENDING.
struct PendingKeys([AtomicU64; 256]);

static PENDING_KEYS: PendingKeys = PendingKeys::new();

impl PendingKeys {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; 256])
    }

    fn bucket(&self, key: usize) -> &AtomicU64 {
        &self.0[(key.wrapping_mul(0x9e37_79b9) >> 24) & 255]
    }

    fn insert(&self, key: usize) {
        self.bucket(key).fetch_add(1, Ordering::Release);
    }

    fn remove(&self, key: usize) {
        self.bucket(key).fetch_sub(1, Ordering::Release);
    }

    fn may_contain(&self, key: usize) -> bool {
        self.bucket(key).load(Ordering::Acquire) != 0
    }
}

impl Pending {
    fn keys(&self) -> impl Iterator<Item = usize> + '_ {
        let objects = if self.resource.is_none() { self.objects.as_slice() } else { &[] };
        self.resource.into_iter().chain(objects.iter().flatten().map(|p| p.as_raw() as usize))
    }

    fn contains(&self, key: usize) -> bool {
        self.keys().any(|k| k == key)
    }

    /// Membership in the gate is the publication marker. Every committed
    /// texture joins before its first possible use. Hosted::make_early uses
    /// texheap (resident heaps), so it never adds speculative waits here.
    pub(crate) fn publish(self) {
        let mut p = paging();
        for key in self.keys() {
            PENDING_KEYS.insert(key);
        }
        p.pending.push(self);
        PENDING.store(p.pending.len() as u64, Ordering::Release);
    }
}

// Move the references out so their last Release cannot enter the driver
// while another worker needs the paging lock.
fn retire(p: &mut Paging, index: usize) -> (Pageables, Option<PagingFence>) {
    let done = p.pending.swap_remove(index);
    for key in done.keys() {
        PENDING_KEYS.remove(key);
    }
    let fence = PagingFence { fence: done.fence, value: done.value };
    (done.objects, push_capped(&mut p.free, fence, MAX_FREE_FENCES))
}

/// Takes the entries whose fence came out of the table, their fences back
/// for the next enqueues.
fn prune(p: &mut Paging, retired: &mut Retired) {
    let mut i = 0;
    while i < p.pending.len() {
        // SAFETY: a plain query (`u64::MAX` once the device is removed).
        if unsafe { p.pending[i].fence.GetCompletedValue() } >= p.pending[i].value {
            retired.push(retire(p, i));
        } else {
            i += 1;
        }
    }
    publish_count(p);
}

fn publish_count(p: &Paging) {
    if p.pending.is_empty() {
        PAGING_BACKOFF.store(false, Ordering::Release);
    }
    PENDING.store(p.pending.len() as u64, Ordering::Release);
}

/// Submit a host command list batch behind pending texture paging work.
///
/// # Safety
/// The lists must be closed, valid for this queue, and their resources
/// kept alive until the GPU completes the batch.
pub(crate) unsafe fn execute(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    gate(queue, Some(crate::queues::GRAPHICS));
    // SAFETY: the caller meets ExecuteCommandLists' requirements.
    unsafe { queue.ExecuteCommandLists(lists) };
}

/// # Safety
/// Closed copy-queue lists containing buffer copies only. No resource
/// paged by this module may appear, even indirectly. Tile waits still apply.
pub(crate) unsafe fn execute_ungated(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| crate::optimization("LARP_BUFFER_COPY_UNGATED")) {
        gate(queue, None);
    }
    // SAFETY: the caller supplies live buffers and closed copy lists.
    unsafe { queue.ExecuteCommandLists(lists) };
}

fn wait_once<E>(waited: &mut WaitedQueues, key: usize, wait: impl FnOnce() -> Result<(), E>) -> Result<bool, E> {
    if waited.contains(&key) {
        return Ok(false);
    }
    wait()?;
    waited.push(key);
    Ok(true)
}

#[test]
fn colliding_pending_resources_remain_visible_until_both_retire() {
    let keys = PendingKeys::new();
    let a = 0x1000usize;
    keys.insert(a);
    let b = (2..=4096).map(|i| i * 4096).find(|&key| keys.may_contain(key)).unwrap();
    assert!(!keys.may_contain(a + 4096));
    keys.insert(b);
    keys.remove(a);
    assert!(keys.may_contain(b));
    keys.remove(b);
    assert!(!keys.may_contain(a));
}

#[test]
fn host_paging_waits_once_per_queue_and_retries_failures() {
    let mut queues = WaitedQueues::new();
    assert_eq!(wait_once(&mut queues, 7, || Err(())), Err(()));
    assert_eq!(wait_once(&mut queues, 7, || Ok::<_, ()>(())), Ok(true));
    assert_eq!(wait_once::<()>(&mut queues, 7, || unreachable!()), Ok(false));
    assert_eq!(wait_once(&mut queues, 8, || Ok::<_, ()>(())), Ok(true));
}

/// Call before cardzones takes the submission's wait snapshot. None is
/// the copy queue, which has no slot in the two host queue counters.
pub(crate) fn gate(queue: &ID3D12CommandQueue, index: Option<usize>) {
    if PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut retired = Retired::new(); // Release COM references outside the paging lock.
    let key = queue.as_raw() as usize;
    let mut p = paging();
    prune(&mut p, &mut retired);
    let mut fallback = Vec::new();
    for e in &mut p.pending {
        // SAFETY: our queue and a fence of ours.
        match wait_once(&mut e.waited, key, || unsafe { queue.Wait(&e.fence, e.value) }) {
            Ok(false) => continue,
            Ok(true) => {
                if let Some(index) = index {
                    crate::cardzones::behind(index, crate::cardzones::WAIT_OTHER);
                }
                ASYNC_COUNTS[3].fetch_add(1, Ordering::Relaxed);
            }
            Err(err) => {
                // Never submit a reference to memory that is still being paged in.
                fallback.push((e.fence.clone(), e.value));
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::warn!(error = %err, "residency: a queue could not be told to wait for a texture's residency (said once)");
                }
            }
        }
    }
    drop(p);
    if fallback.is_empty() {
        return;
    }
    let deadline = Instant::now() + GATE_WAIT;
    for (fence, value) in fallback {
        if let Err(err) = wait_for(&fence, value, deadline) {
            // Bounded: a paging queue stalled past the deadline no longer
            // holds the submitting thread. Only a failed `queue.Wait` gets
            // here, which in practice is a lost device.
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(error = %err, "residency: a texture's paging did not finish within the submission's wait (said once)");
            }
        }
    }
}

/// A texture's paging fence, kept by a title slot left unmade until it
/// signals (`crate::descriptor::host` `PAGING_SLOTS`).
#[derive(Clone)]
pub(crate) struct PublicationFence {
    fence: ID3D12Fence,
    value: u64,
}

// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for PublicationFence {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Publication {
    Ready,
    Waiting,
    /// The device is gone (`GetCompletedValue` gives `u64::MAX`).
    Lost,
}

fn publication(completed: u64, value: u64) -> Publication {
    match completed {
        u64::MAX => Publication::Lost,
        done if done >= value => Publication::Ready,
        _ => Publication::Waiting,
    }
}

impl PublicationFence {
    pub(crate) fn status(&self) -> Publication {
        // SAFETY: a plain query of a live fence.
        publication(unsafe { self.fence.GetCompletedValue() }, self.value)
    }
}

/// Before a view of `resource` is written where a list may read it: waits
/// (on this thread, bounded) until the resource is resident, if its
/// residency is still pending. `title_slot`: a title's slot, which lists
/// already sent may read: the wait is [`SETTLE_WAIT`] (none at all while
/// paging backs off) and `Err(Some(fence))` says the caller must leave the
/// slot unmade and make it once the fence signals. Any other view waits up
/// to [`GATE_WAIT`]; the lists that read it go behind the paging fence
/// anyway ([`gate`]). `Err(None)`: the device is lost.
pub(crate) fn settle(resource: &ID3D12Resource, title_slot: bool) -> Result<(), Option<PublicationFence>> {
    if PENDING.load(Ordering::Acquire) == 0 {
        return Ok(());
    }
    // During backoff even an unrelated lookup helps drain completed work.
    if !PAGING_BACKOFF.load(Ordering::Acquire) && !PENDING_KEYS.may_contain(resource.as_raw() as usize) {
        return Ok(());
    }
    settle_pending(resource, title_slot)
}

#[inline(never)]
fn settle_pending(resource: &ID3D12Resource, title_slot: bool) -> Result<(), Option<PublicationFence>> {
    let mut retired = Retired::new(); // Released after the paging lock.
    let key = resource.as_raw() as usize;
    let wait = {
        let mut p = paging();
        // Queue gates drain all finished enqueues. Don't query every
        // unrelated streaming fence per descriptor. Keep the full drain
        // during backoff so admission can resume even before the next gate.
        if PAGING_BACKOFF.load(Ordering::Acquire) {
            prune(&mut p, &mut retired);
        }
        let Some(i) = p.pending.iter().position(|e| e.contains(key)) else { return Ok(()) };
        let entry = &p.pending[i];
        // SAFETY: publication keeps the dedicated fence alive under the lock.
        match publication(unsafe { entry.fence.GetCompletedValue() }, entry.value) {
            Publication::Ready => {
                let objects = retire(&mut p, i);
                publish_count(&p);
                drop(p);
                drop(objects);
                return Ok(());
            }
            Publication::Lost => return Err(None),
            Publication::Waiting => PublicationFence { fence: entry.fence.clone(), value: entry.value },
        }
    };
    drop(retired);
    if title_slot && PAGING_BACKOFF.load(Ordering::Acquire) {
        return Err(Some(wait));
    }
    ASYNC_COUNTS[2].fetch_add(1, Ordering::Relaxed);
    let _zone = larp_tracy::zone!("residency: a view waits for its texture");
    let deadline = Instant::now() + if title_slot { SETTLE_WAIT } else { GATE_WAIT };
    match wait_for(&wait.fence, wait.value, deadline) {
        Ok(()) => Ok(()),
        Err(_) if wait.status() == Publication::Lost => Err(None),
        Err(_) => Err(Some(wait)),
    }
}

/// Waits until `fence` reaches `value` or `deadline` passes. A timeout
/// backs paging off until the paging queue drains.
fn wait_for(fence: &ID3D12Fence, value: u64, deadline: Instant) -> windows::core::Result<()> {
    let started = Instant::now();
    let result = wait_until(
        value,
        deadline,
        // SAFETY: a plain query of a live fence.
        || unsafe { fence.GetCompletedValue() },
        // SAFETY: a live fence; the event stays open after a timeout.
        |event| unsafe { fence.SetEventOnCompletion(value, event) },
    );
    crate::host::note_hitch_us(crate::host::HITCH_RESIDENCY, started.elapsed().as_micros() as u64);
    if let Err(error) = &result
        && error.code() == ERROR_TIMEOUT.to_hresult()
    {
        // A concurrent gate or descriptor may already have retired the
        // last fence. Never latch backoff with an empty queue.
        let p = paging();
        if p.pending.is_empty() || PAGING_BACKOFF.swap(true, Ordering::AcqRel) {
            return result;
        }
        drop(p);
        tracing::warn!(value, "residency: a paging fence timed out; async paging paused until the queue drains");
    }
    result
}

/// The bounded wait behind [`wait_for`]: `completed` reads the fence,
/// `register` asks it to set the thread's event at `value`. Falls back to
/// polling where no event can be registered.
fn wait_until(
    value: u64,
    deadline: Instant,
    mut completed: impl FnMut() -> u64,
    register: impl FnOnce(HANDLE) -> windows::core::Result<()>,
) -> windows::core::Result<()> {
    let mut done = completed();
    if done < value && Instant::now() < deadline {
        let mut event = PAGING_EVENT.with(|event| event.0).filter(|&event| register(event).is_ok());
        let mut spins = 32;
        while done < value {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            if let Some(handle) = event {
                let ms = left.as_millis().clamp(1, u128::from(u32::MAX - 1)) as u32;
                // SAFETY: the event handle stays open through the wait.
                if unsafe { WaitForSingleObject(handle, ms) } == WAIT_FAILED {
                    event = None;
                }
            } else if spins > 0 {
                spins -= 1;
                std::hint::spin_loop();
            } else {
                std::thread::sleep(left.min(PAGING_FALLBACK_POLL));
            }
            done = completed();
        }
    }
    if done < value {
        done = completed();
    }
    match done {
        u64::MAX => Err(DXGI_ERROR_DEVICE_REMOVED.into()),
        done if done >= value => Ok(()),
        _ => Err(ERROR_TIMEOUT.to_hresult().into()),
    }
}

/// For the line of `crate::made`: textures made resident asynchronously,
/// enqueues refused, views that waited, queue waits.
pub(crate) fn async_counts() -> [u64; 4] {
    ASYNC_COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

/// Lets the memory of committed texture `resource` go, for a texture at rest
/// (`crate::coldtargets`): its views and its address stay good, and no list
/// that uses it may run before [`bring_back`]. The caller knows that the card
/// runs none now.
pub(crate) fn evict(resource: &ID3D12Resource) -> bool {
    let Some(host) = crate::host::host() else { return false };
    let Ok(pageable) = resource.cast::<ID3D12Pageable>() else { return false };
    let _driver = larp_tracy::zone!("driver: a texture at rest evicted");
    // SAFETY: a live committed texture nothing the card runs uses (above).
    let gone = unsafe { host.device.Evict(&[Some(pageable)]) };
    if let Err(e) = &gone {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(error = %e, "residency: a texture at rest could not be evicted (said once)");
        }
    }
    gone.is_ok()
}

/// Asks the memory of a texture [`evict`] let go of back, ahead of the lists
/// that use it: the queues wait for it ([`gate`]). Past the budget too, for
/// the frame cannot do without it; on this thread where the paging queue does
/// not take it. `false`: it has none.
pub(crate) fn bring_back(resource: &ID3D12Resource) -> bool {
    let Some(host) = crate::host::host() else { return false };
    let Ok(pageable) = resource.cast::<ID3D12Pageable>() else { return false };
    let objects: Pageables = smallvec::smallvec![Some(pageable)];
    let _driver = larp_tracy::zone!("driver: a texture at rest asked back");
    if let Some(Some(paging_device)) = DEVICE.get() {
        let free = paging().free.pop();
        let fence = free.or_else(|| {
            // SAFETY: a plain creation.
            let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
            Some(PagingFence { fence, value: 0 })
        });
        if let Some(f) = fence {
            let value = f.value + 1;
            // SAFETY: a live pageable and a fence this request alone signals.
            match unsafe { paging_device.EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, &objects, &f.fence, value) } {
                Ok(()) => {
                    // No resource is named: a view made of it meanwhile need
                    // not wait ([`settle`]), as what reads it is sent later,
                    // behind the gate.
                    Pending { resource: Some(0), objects, fence: f.fence, value, waited: WaitedQueues::new() }.publish();
                    return true;
                }
                Err(_) => recycle_fence(f),
            }
        }
    }
    // SAFETY: as above; it is there when the call returns.
    let back = unsafe { host.device.MakeResident(&objects) };
    if let Err(e) = &back {
        tracing::error!(error = %e, "residency: a texture at rest did not get its memory back");
    }
    back.is_ok()
}

// ---------------------------------------------------------------------------
// WDDM spilled-VRAM recovery (`LARP_RESIDENCY_RECLAIM`, default on).
//
// Once WDDM demotes active card-local allocations into shared system memory
// (`DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL.CurrentUsage`, `pc_shared_mb`), it
// often leaves them there even after local VRAM headroom returns. This
// state machine detects a spill (explicit over-budget OR sustained shared
// growth above baseline), waits for hysteresis headroom + cooldown, and:
// - Always re-asserts `SetResidencyPriority` on active Critical/Elevated heaps.
// - Only calls `Evict` -> `EnqueueMakeResident` when the caller supplies a
//   fence proving the GPU is idle past every submission touching those
//   allocations (`completed >= safe_value && completed != u64::MAX`).
// - Never leaves an active object evicted: if `DENY_OVERBUDGET` is refused
//   right after `Evict`, it immediately retries with `NONE` and then falls
//   back to synchronous `MakeResident`.

/// Minimum free local VRAM headroom required before pulling spilled heaps back.
const RECLAIM_HEADROOM_MIN: u64 = 512 << 20;
/// Percentage of local budget that must remain free before reclaiming.
const RECLAIM_HEADROOM_PCT: u64 = 5;
/// Shared-memory growth above the calm baseline that signals a likely spill.
const RECLAIM_SPILL_SHARED_DELTA: u64 = 64 << 20;
/// Floor below which shared-memory usage is treated as normal driver/upload baseline.
const RECLAIM_SHARED_MIN: u64 = 128 << 20;
/// Shared-memory drop required after a cycle to count as progress (resets backoff).
const RECLAIM_PROGRESS_BYTES: u64 = 32 << 20;
/// Consecutive calm samples with headroom before a reclaim cycle fires.
const RECLAIM_CALM_SAMPLES: u32 = 3;
/// Initial and maximum cooldown between reclaim cycles.
const RECLAIM_COOLDOWN: Duration = Duration::from_secs(15);
const RECLAIM_MAX_COOLDOWN: Duration = Duration::from_secs(120);
/// Per-cycle work caps to prevent residency churn spikes.
const RECLAIM_BATCH_BYTES: u64 = 256 << 20;
const RECLAIM_BATCH_MAX: usize = 4;

/// `LARP_RESIDENCY_RECLAIM` (default on; `0`/`off`/`false`/`no` turns it off).
#[allow(dead_code)]
pub(crate) fn reclaim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag_on(std::env::var("LARP_RESIDENCY_RECLAIM").ok().as_deref()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReclaimSample {
    now: Instant,
    local_budget: u64,
    local_used: u64,
    shared_used: u64,
    gpu_idle: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReclaimAction {
    None,
    Reclaim {
        max_bytes: u64,
        max_items: usize,
        allow_evict: bool,
    },
}

#[derive(Debug)]
struct ReclaimState {
    baseline_shared: Option<u64>,
    spilled: bool,
    observed_local_over: bool,
    shared_at_spill_start: u64,
    peak_shared: u64,
    calm_samples: u32,
    cooldown: Duration,
    last_reclaim: Option<Instant>,
    awaiting_progress: bool,
    shared_before_reclaim: u64,
    cursor: usize,
}

impl ReclaimState {
    const fn new() -> Self {
        Self {
            baseline_shared: None,
            spilled: false,
            observed_local_over: false,
            shared_at_spill_start: 0,
            peak_shared: 0,
            calm_samples: 0,
            cooldown: RECLAIM_COOLDOWN,
            last_reclaim: None,
            awaiting_progress: false,
            shared_before_reclaim: 0,
            cursor: 0,
        }
    }

    fn required_headroom(local_budget: u64) -> u64 {
        RECLAIM_HEADROOM_MIN.max(local_budget.saturating_mul(RECLAIM_HEADROOM_PCT) / 100)
    }

    fn step(&mut self, sample: ReclaimSample, enabled: bool, paging_backoff: bool) -> ReclaimAction {
        if !enabled || sample.local_budget == 0 {
            return ReclaimAction::None;
        }
        if sample.local_used >= sample.local_budget {
            if !self.spilled {
                self.spilled = true;
                self.shared_at_spill_start =
                    self.baseline_shared.map_or(0, |base| base.min(sample.shared_used));
                self.peak_shared = sample.shared_used;
            } else {
                self.peak_shared = self.peak_shared.max(sample.shared_used);
            }
            self.observed_local_over = true;
            self.calm_samples = 0;
            return ReclaimAction::None;
        }

        let headroom = sample.local_budget.saturating_sub(sample.local_used);
        let has_headroom = headroom >= Self::required_headroom(sample.local_budget);
        if !has_headroom {
            self.calm_samples = 0;
            return ReclaimAction::None;
        }

        // Update calm baseline when no spill is active.
        if !self.spilled {
            let base = match self.baseline_shared {
                Some(b) => b.min(sample.shared_used),
                None => sample.shared_used,
            };
            self.baseline_shared = Some(base);
            if sample.shared_used >= RECLAIM_SHARED_MIN
                && sample.shared_used >= base.saturating_add(RECLAIM_SPILL_SHARED_DELTA)
            {
                self.spilled = true;
                self.observed_local_over = false;
                self.shared_at_spill_start = base;
                self.peak_shared = sample.shared_used;
                self.calm_samples = 1;
            } else {
                self.calm_samples = 0;
                return ReclaimAction::None;
            }
        } else {
            self.peak_shared = self.peak_shared.max(sample.shared_used);
            self.calm_samples = self.calm_samples.saturating_add(1);
        }

        if sample.shared_used < RECLAIM_SHARED_MIN
            || sample.shared_used <= self.shared_at_spill_start.saturating_add(RECLAIM_PROGRESS_BYTES)
        {
            self.clear_spill(sample.shared_used);
            return ReclaimAction::None;
        }

        if paging_backoff || self.calm_samples < RECLAIM_CALM_SAMPLES {
            return ReclaimAction::None;
        }

        if let Some(last) = self.last_reclaim
            && sample.now.saturating_duration_since(last) < self.cooldown
        {
            return ReclaimAction::None;
        }

        // Evaluate the previous cycle once its cooldown has elapsed.
        if self.awaiting_progress {
            self.awaiting_progress = false;
            if sample.shared_used.saturating_add(RECLAIM_PROGRESS_BYTES) <= self.shared_before_reclaim {
                self.cooldown = RECLAIM_COOLDOWN;
            } else {
                self.cooldown = self.cooldown.saturating_mul(2).min(RECLAIM_MAX_COOLDOWN);
                if (!self.observed_local_over || self.baseline_shared.is_none())
                    && self.cooldown == RECLAIM_MAX_COOLDOWN
                {
                    // Shared growth never fell after max backoff and either no local
                    // budget breach was seen or no calm baseline existed beforehand:
                    // treat the steady floor as legitimate L0 usage.
                    self.clear_spill(sample.shared_used);
                    return ReclaimAction::None;
                }
            }
        }

        ReclaimAction::Reclaim {
            max_bytes: RECLAIM_BATCH_BYTES.min(headroom.saturating_sub(RECLAIM_HEADROOM_MIN / 2)),
            max_items: RECLAIM_BATCH_MAX,
            allow_evict: sample.gpu_idle,
        }
    }

    /// A cycle ran at `now` and refreshed or evicted `objects`. Any that it
    /// touched are judged by the shared memory's drop at the next cycle
    /// (backoff, then a false positive retired): `crate::cardmem` passes no
    /// idle fence, so every cycle in play is a priority refresh, and judging
    /// only evictions left a shared floor that rose with the evening's and
    /// night's uploads counted as a spill for the session, refreshed every
    /// [`RECLAIM_COOLDOWN`] and never rebased.
    fn record_cycle(&mut self, now: Instant, shared_used: u64, objects: usize) {
        self.last_reclaim = Some(now);
        if objects > 0 {
            self.awaiting_progress = true;
            self.shared_before_reclaim = shared_used;
        }
    }

    fn clear_spill(&mut self, new_baseline: u64) {
        self.spilled = false;
        self.observed_local_over = false;
        self.calm_samples = 0;
        self.awaiting_progress = false;
        self.cooldown = RECLAIM_COOLDOWN;
        self.baseline_shared = Some(new_baseline);
        self.shared_at_spill_start = new_baseline;
        self.peak_shared = new_baseline;
    }
}

struct ReclaimSlot {
    pageable: Mutex<Option<ID3D12Pageable>>,
    priority: Priority,
    bytes: u64,
}

// SAFETY: D3D12 pageables are free-threaded; the mutex guards slot clearing on drop.
unsafe impl Send for ReclaimSlot {}
unsafe impl Sync for ReclaimSlot {}

/// RAII registration for an active card-local heap or committed resource
/// eligible for spilled-VRAM recovery. Dropping the handle clears the COM
/// pointer immediately so the registry never leaks VRAM.
#[allow(dead_code)]
pub(crate) struct ReclaimHandle(Arc<ReclaimSlot>);

impl Drop for ReclaimHandle {
    fn drop(&mut self) {
        // Release the COM reference after unlocking the slot.
        let pageable = self.0.pageable.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(pageable);
    }
}

static RECLAIM_STATE: Mutex<ReclaimState> = Mutex::new(ReclaimState::new());
static RECLAIM_SLOTS: Mutex<Vec<Weak<ReclaimSlot>>> = Mutex::new(Vec::new());
/// `[cycles, objects_reclaimed, bytes_reclaimed, fallbacks, failures]`.
static RECLAIM_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Registers an active card-local pageable (`Priority::Critical` or `Elevated`)
/// for spilled-VRAM recovery. `Low` and zero-byte objects are ignored.
#[allow(dead_code)]
pub(crate) fn register_reclaimable(pageable: ID3D12Pageable, priority: Priority, bytes: u64) -> Option<ReclaimHandle> {
    if !reclaim_on() || !matches!(priority, Priority::Critical | Priority::Elevated) || bytes == 0 {
        return None;
    }
    let slot = Arc::new(ReclaimSlot {
        pageable: Mutex::new(Some(pageable)),
        priority,
        bytes,
    });
    let mut slots = RECLAIM_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    // Compact only on growth. Leave slack even when a nearly full registry
    // turns over one heap at a time.
    if slots.len() == slots.capacity() {
        slots.retain(|w| w.strong_count() > 0);
        let slack = (slots.len() / 4).max(4);
        slots.reserve(slack);
    }
    slots.push(Arc::downgrade(&slot));
    Some(ReclaimHandle(slot))
}

#[allow(dead_code)]
pub(crate) fn register_reclaimable_heap(heap: &ID3D12Heap, priority: Priority, bytes: u64) -> Option<ReclaimHandle> {
    register_reclaimable(heap.cast::<ID3D12Pageable>().ok()?, priority, bytes)
}

#[allow(dead_code)]
pub(crate) fn register_reclaimable_resource(
    resource: &ID3D12Resource,
    priority: Priority,
    bytes: u64,
) -> Option<ReclaimHandle> {
    register_reclaimable(resource.cast::<ID3D12Pageable>().ok()?, priority, bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvictReclaimResult<E> {
    EnqueuedDenyOverbudget,
    EnqueuedAllowOverbudget,
    SyncFallback,
    EvictFailed(E),
    FailedAfterEvict(E),
}

/// Executes `SetResidencyPriority` -> `Evict` -> `EnqueueMakeResident(DENY_OVERBUDGET)`
/// with immediate `NONE` and synchronous `MakeResident` fallbacks so an active
/// allocation is never left evicted on refusal.
fn evict_then_make_resident<E>(
    set_priority: impl FnOnce(),
    evict: impl FnOnce() -> Result<(), E>,
    enqueue_deny: impl FnOnce() -> Result<(), E>,
    enqueue_allow: impl FnOnce() -> Result<(), E>,
    sync_make_resident: impl FnOnce() -> Result<(), E>,
) -> EvictReclaimResult<E> {
    set_priority();
    if let Err(err) = evict() {
        return EvictReclaimResult::EvictFailed(err);
    }
    if enqueue_deny().is_ok() {
        return EvictReclaimResult::EnqueuedDenyOverbudget;
    }
    if enqueue_allow().is_ok() {
        return EvictReclaimResult::EnqueuedAllowOverbudget;
    }
    match sync_make_resident() {
        Ok(()) => EvictReclaimResult::SyncFallback,
        Err(err) => EvictReclaimResult::FailedAfterEvict(err),
    }
}

/// Result of one [`reclaim_spilled`] attempt.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReclaimOutcome {
    pub(crate) ran: bool,
    pub(crate) evicted: bool,
    pub(crate) objects: usize,
    pub(crate) bytes: u64,
}

fn fence_is_idle(fence: &ID3D12Fence, value: u64) -> bool {
    // SAFETY: plain query (`u64::MAX` means the device is removed).
    let done = unsafe { fence.GetCompletedValue() };
    done != u64::MAX && done >= value
}

// Called only after every referencing queue is idle. One enqueue owns
// one fence, so the gate waits once and recycles the fence exactly once.
fn reclaim_batch(
    device: &ID3D12Device,
    dev3: &ID3D12Device3,
    objects: Pageables,
    priorities: &[Priority],
    bytes: u64,
) -> (usize, bool) {
    let count = objects.len();
    let free = paging().free.pop();
    let pf = match free {
        Some(f) => f,
        // SAFETY: plain fence creation outside the paging lock.
        None => match unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(fence) => PagingFence { fence, value: 0 },
            Err(_) => {
                set_pageables(device, &objects, priorities);
                RECLAIM_COUNTS[4].fetch_add(count as u64, Ordering::Relaxed);
                return (0, false);
            }
        },
    };
    let value = pf.value + 1;
    let _driver = larp_tracy::zone!("driver: textures evicted and asked back");
    let outcome = evict_then_make_resident(
        || set_pageables(device, &objects, priorities),
        // SAFETY: idle proof from reclaim_spilled, distinct live pageables.
        || unsafe { device.Evict(&objects) },
        // SAFETY: one dedicated fence for this entire batch.
        || unsafe { dev3.EnqueueMakeResident(D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET, &objects, &pf.fence, value) },
        // SAFETY: immediate retry for the same batch and unsignalled fence.
        || unsafe { dev3.EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, &objects, &pf.fence, value) },
        // SAFETY: restore all evicted objects before returning.
        || unsafe { device.MakeResident(&objects) },
    );
    match outcome {
        EvictReclaimResult::EnqueuedDenyOverbudget | EvictReclaimResult::EnqueuedAllowOverbudget => {
            if matches!(outcome, EvictReclaimResult::EnqueuedAllowOverbudget) {
                RECLAIM_COUNTS[3].fetch_add(count as u64, Ordering::Relaxed);
            }
            Pending {
                resource: None,
                objects,
                fence: pf.fence,
                value,
                waited: WaitedQueues::new(),
            }
            .publish();
            (count, true)
        }
        EvictReclaimResult::SyncFallback => {
            recycle_fence(pf);
            RECLAIM_COUNTS[3].fetch_add(count as u64, Ordering::Relaxed);
            (count, true)
        }
        EvictReclaimResult::EvictFailed(e) => {
            recycle_fence(pf);
            RECLAIM_COUNTS[4].fetch_add(count as u64, Ordering::Relaxed);
            tracing::debug!(error = %e, bytes, "residency reclaim: Evict failed");
            (0, false)
        }
        EvictReclaimResult::FailedAfterEvict(e) => {
            recycle_fence(pf);
            RECLAIM_COUNTS[4].fetch_add(count as u64, Ordering::Relaxed);
            tracing::error!(error = %e, bytes, "residency reclaim: MakeResident fallback failed after Evict");
            (0, false)
        }
    }
}

/// Reclaims spilled card-local heaps/resources back from PCIe shared memory
/// once VRAM headroom returns and cooldown/hysteresis are satisfied.
///
/// `groups` matches `Host::video_memory_groups()` (`[local, non_local]`).
/// `safe_fence` MUST only be `Some((fence, value))` when every GPU queue that
/// could reference registered pageables has completed at least `value`; when
/// `None` (or not yet completed), this function only refreshes residency
/// priorities and never calls `Evict`.
#[allow(dead_code)]
pub(crate) fn reclaim_spilled(
    device: &ID3D12Device,
    groups: [[u64; 4]; 2],
    safe_fence: Option<(&ID3D12Fence, u64)>,
) -> ReclaimOutcome {
    let now = Instant::now();
    let gpu_idle = safe_fence.is_some_and(|(fence, value)| fence_is_idle(fence, value));
    let sample = ReclaimSample {
        now,
        local_budget: groups[0][0],
        local_used: groups[0][1],
        shared_used: groups[1][1],
        gpu_idle,
    };
    let (action, cursor) = {
        let mut state = RECLAIM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let action = state.step(sample, reclaim_on(), PAGING_BACKOFF.load(Ordering::Acquire));
        (action, state.cursor)
    };
    let ReclaimAction::Reclaim { max_bytes, max_items, allow_evict } = action else {
        return ReclaimOutcome::default();
    };

    // Copy metadata owners only. A handle may clear its slot while we
    // sort. Take COM references only for the bounded batch, never under
    // the registry lock.
    let mut candidates = {
        let Ok(mut slots) = RECLAIM_SLOTS.try_lock() else { return ReclaimOutcome::default() };
        let mut out = Vec::with_capacity(slots.len());
        slots.retain(|weak| {
            let Some(slot) = weak.upgrade() else { return false };
            out.push(slot);
            true
        });
        out
    };
    if candidates.is_empty() || max_items == 0 || max_bytes == 0 {
        return ReclaimOutcome::default();
    }

    candidates.sort_by_key(|slot| (slot.priority.bucket(), std::cmp::Reverse(slot.bytes)));
    let len = candidates.len();
    let start = cursor % len;
    let mut objects = Pageables::new();
    let mut priorities = SmallVec::<[Priority; RECLAIM_BATCH_MAX]>::new();
    let mut reclaimed_bytes = 0u64;
    for slot in candidates[start..].iter().chain(&candidates[..start]) {
        if !objects.is_empty() && reclaimed_bytes.saturating_add(slot.bytes) > max_bytes {
            continue;
        }
        // A handle being retired is no longer a useful reclaim candidate.
        let Ok(guard) = slot.pageable.try_lock() else { continue };
        let Some(pageable) = guard.as_ref() else { continue };
        if objects.iter().flatten().any(|p| p.as_raw() == pageable.as_raw()) {
            continue;
        }
        objects.push(Some(pageable.clone()));
        priorities.push(slot.priority);
        reclaimed_bytes = reclaimed_bytes.saturating_add(slot.bytes);
        if objects.len() >= max_items {
            break;
        }
    }
    let advanced = objects.len();
    if advanced == 0 {
        return ReclaimOutcome::default();
    }

    let (reclaimed_objects, evicted_any) = if allow_evict
        && let Ok(dev3) = device.cast::<ID3D12Device3>()
    {
        reclaim_batch(device, &dev3, objects, &priorities, reclaimed_bytes)
    } else {
        // Live frame sampling supplies no idle proof. One priority call
        // for the selected heaps, without any eviction or paging wait.
        set_pageables(device, &objects, &priorities);
        (advanced, false)
    };
    if reclaimed_objects == 0 {
        reclaimed_bytes = 0;
    }

    {
        let mut state = RECLAIM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.cursor = start.wrapping_add(advanced) % len;
        state.record_cycle(now, sample.shared_used, reclaimed_objects);
    }
    RECLAIM_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    RECLAIM_COUNTS[1].fetch_add(reclaimed_objects as u64, Ordering::Relaxed);
    RECLAIM_COUNTS[2].fetch_add(reclaimed_bytes, Ordering::Relaxed);
    if reclaimed_objects > 0 {
        tracing::debug!(
            evicted = evicted_any,
            objects = reclaimed_objects,
            mb = reclaimed_bytes >> 20,
            local_used_mb = sample.local_used >> 20,
            local_budget_mb = sample.local_budget >> 20,
            shared_used_mb = sample.shared_used >> 20,
            "residency reclaim: refreshed spilled VRAM allocations"
        );
    }
    ReclaimOutcome {
        ran: true,
        evicted: evicted_any,
        objects: reclaimed_objects,
        bytes: reclaimed_bytes,
    }
}

/// `[cycles, objects_reclaimed, bytes_reclaimed, fallbacks, failures]`.
#[allow(dead_code)]
pub(crate) fn reclaim_counts() -> [u64; 5] {
    RECLAIM_COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::os::windows::io::{AsRawHandle, BorrowedHandle};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::{E_NOTIMPL, ERROR_TIMEOUT, HANDLE, WAIT_TIMEOUT};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_LOW, D3D12_RESIDENCY_PRIORITY_MAXIMUM,
        D3D12_RESIDENCY_PRIORITY_MINIMUM, D3D12_RESIDENCY_PRIORITY_NORMAL,
    };
    use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
    use windows::Win32::System::Threading::{SetEvent, WaitForSingleObject};

    use super::{
        GATE_WAIT, Priority, Publication, SETTLE_WAIT, flag_on, may_page_async, publication, room_of, wait_until,
    };

    #[test]
    fn committed_frame_surfaces_are_critical_regardless_of_usage_flags() {
        use crate::hostmem::Pool;
        use windows::Win32::Graphics::Direct3D12::*;
        use super::texture_priority;

        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        for pool in [Pool::FrameGen, Pool::RayReconstruction, Pool::Sharpen] {
            for flags in [D3D12_RESOURCE_FLAG_NONE, uav] {
                assert_eq!(texture_priority(pool, flags), Some(Priority::Critical));
            }
        }
        for flags in [D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL] {
            assert_eq!(texture_priority(Pool::Textures, flags | uav), Some(Priority::Critical));
        }
        assert_eq!(texture_priority(Pool::Textures, uav), Some(Priority::Elevated));
        assert_eq!(texture_priority(Pool::Textures, D3D12_RESOURCE_FLAG_NONE), None);
    }

    #[test]
    fn priority_switch_defaults_on_and_respects_opt_out() {
        assert!(flag_on(None));
        assert!(flag_on(Some("1")));
        assert!(flag_on(Some("")));
        for off in ["0", "off", "OFF", "false", "no", " NO "] {
            assert!(!flag_on(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn four_priority_tiers_stay_ordered_within_the_guaranteed_range() {
        let raw = |p: Priority| p.raw().0 as u32;
        assert_eq!(raw(Priority::Critical), D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32);
        assert_eq!(raw(Priority::Normal), D3D12_RESIDENCY_PRIORITY_NORMAL.0 as u32);
        assert_eq!(raw(Priority::Low), D3D12_RESIDENCY_PRIORITY_LOW.0 as u32);
        assert!((D3D12_RESIDENCY_PRIORITY_MINIMUM.0 as u32) < raw(Priority::Low));
        assert!(raw(Priority::Low) < raw(Priority::Normal));
        assert!(raw(Priority::Normal) < raw(Priority::Elevated));
        assert!(raw(Priority::Elevated) < raw(Priority::Critical));
        assert!(raw(Priority::Critical) < D3D12_RESIDENCY_PRIORITY_MAXIMUM.0 as u32);
        let buckets = [Priority::Critical, Priority::Elevated, Priority::Normal, Priority::Low].map(Priority::bucket);
        assert_eq!(buckets, [0, 1, 2, 3]);
    }

    #[test]
    fn waits_are_bounded_short_for_title_slots_and_longer_for_submissions() {
        assert_eq!(SETTLE_WAIT, Duration::from_millis(50));
        assert_eq!(GATE_WAIT, Duration::from_secs(2));
    }

    #[test]
    fn free_paging_fences_return_overflow_for_off_lock_release() {
        let mut pool = Vec::new();
        for i in 0..super::MAX_FREE_FENCES {
            assert_eq!(super::push_capped(&mut pool, i, super::MAX_FREE_FENCES), None);
        }
        assert_eq!(super::push_capped(&mut pool, 99, super::MAX_FREE_FENCES), Some(99));
        assert_eq!(pool.len(), 64);
    }

    #[test]
    fn texture_admission_retries_once_after_relief_without_allowing_overbudget() {
        use std::cell::Cell;
        for (size, succeeds_on, calls) in [
            (8 << 30, 1, 1), (8 << 30, 2, 2), (8 << 30, 3, 2), (super::LARGE_CARD_VRAM, 2, 1),
        ] {
            let mut attempts = 0;
            let relieved = Cell::new(false);
            let result = super::enqueue_with_retry(|flags| {
                assert_eq!(flags, super::D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET);
                assert_eq!(relieved.get(), attempts == 1);
                attempts += 1;
                if attempts == succeeds_on { Ok(()) } else { Err(attempts) }
            }, || size, || assert!(!relieved.replace(true)));
            assert_eq!(attempts, calls);
            assert_eq!(relieved.get(), calls == 2);
            assert_eq!(result.is_ok(), succeeds_on <= calls);
        }
    }

    #[test]
    fn async_paging_needs_room_and_no_backoff() {
        assert!(may_page_async(Some(256 << 20), false));
        assert!(may_page_async(None, false));
        assert!(!may_page_async(Some(0), false));
        assert!(!may_page_async(Some(256 << 20), true));
        assert!(!may_page_async(None, true));
    }

    #[test]
    fn room_is_the_target_less_use_and_none_without_a_budget() {
        let figures = |budget: u64, used: u64| crate::cardmem::Figures { budget, system: budget, used };
        assert_eq!(room_of(None), None);
        assert_eq!(room_of(Some(figures(0, 5))), None);
        let f = figures(8 << 30, 1 << 30);
        assert_eq!(room_of(Some(f)), Some(f.target() - (1 << 30)));
        assert_eq!(room_of(Some(figures(8 << 30, 9 << 30))), Some(0));
    }

    #[test]
    fn publication_reads_ready_waiting_and_lost() {
        assert_eq!(publication(3, 3), Publication::Ready);
        assert_eq!(publication(4, 3), Publication::Ready);
        assert_eq!(publication(2, 3), Publication::Waiting);
        assert_eq!(publication(u64::MAX, 3), Publication::Lost);
    }

    #[test]
    fn completed_paging_fence_skips_event_registration() {
        let deadline = Instant::now() + Duration::from_secs(2);
        wait_until(7, deadline, || 7, |_| panic!("completed fence must not register")).unwrap();
    }

    #[test]
    fn cpu_residency_wait_wakes_when_another_thread_signals_completion() {
        let completed = AtomicU64::new(0);
        let deadline = Instant::now() + Duration::from_secs(2);
        std::thread::scope(|scope| {
            wait_until(
                7,
                deadline,
                || completed.load(Ordering::Acquire),
                |event| {
                    // SAFETY: the event handle stays open through the scoped thread.
                    let event = unsafe { BorrowedHandle::borrow_raw(event.0) };
                    let completed = &completed;
                    scope.spawn(move || {
                        std::thread::sleep(Duration::from_millis(10));
                        completed.store(7, Ordering::Release);
                        // SAFETY: the event handle is still open.
                        unsafe { SetEvent(HANDLE(event.as_raw_handle())) }.unwrap();
                    });
                    Ok(())
                },
            )
            .unwrap();
        });
        assert!(Instant::now() < deadline);
    }

    #[test]
    fn cpu_residency_wait_survives_a_stale_signal() {
        let event = Cell::new(None::<HANDLE>);
        let mut reports = [0, 0, 7].into_iter();
        let deadline = Instant::now() + Duration::from_secs(2);
        wait_until(
            7,
            deadline,
            || {
                // A stale wake, then the real one: each not-yet report
                // signals the event again, as the fence would at 7.
                let done = reports.next().unwrap();
                if done == 0
                    && let Some(handle) = event.get()
                {
                    // SAFETY: the event handle is still open.
                    unsafe { SetEvent(handle) }.unwrap();
                }
                done
            },
            |handle| {
                event.set(Some(handle));
                // SAFETY: the event handle is still open.
                unsafe { SetEvent(handle) }
            },
        )
        .unwrap();
        assert!(Instant::now() < deadline);
        assert!(reports.next().is_none());
        // SAFETY: the event handle is still open.
        assert_eq!(unsafe { WaitForSingleObject(event.get().unwrap(), 0) }, WAIT_TIMEOUT);
    }

    #[test]
    fn cpu_residency_wait_rejects_device_removal() {
        let deadline = Instant::now() + Duration::from_secs(2);
        let error = wait_until(1, deadline, || u64::MAX, |_| panic!("removed device must not register")).unwrap_err();
        assert_eq!(error.code(), DXGI_ERROR_DEVICE_REMOVED);
    }

    #[test]
    fn cpu_residency_wait_rechecks_completion_at_the_deadline() {
        let mut reports = [0, 1].into_iter();
        wait_until(1, Instant::now(), || reports.next().unwrap(), |_| panic!("expired deadline must not register"))
            .unwrap();
        assert!(reports.next().is_none());
    }

    #[test]
    fn stalled_paging_obeys_the_cpu_deadline() {
        for registration in [Ok(()), Err(E_NOTIMPL.into())] {
            let began = Instant::now();
            let limit = Duration::from_millis(5);
            let error = wait_until(1, began + limit, || 0, |_| registration).unwrap_err();
            assert_eq!(error.code(), ERROR_TIMEOUT.to_hresult());
            assert!(began.elapsed() >= limit);
            assert!(began.elapsed() < Duration::from_secs(2));
        }
    }

    #[test]
    fn reclaim_state_waits_for_spill_hysteresis_headroom_and_cooldown() {
        use super::{
            RECLAIM_CALM_SAMPLES, RECLAIM_COOLDOWN, RECLAIM_MAX_COOLDOWN, ReclaimAction, ReclaimSample, ReclaimState,
        };

        let t0 = Instant::now();
        let budget = 10 << 30;
        let sample = |secs: u64, used: u64, shared: u64, gpu_idle: bool| ReclaimSample {
            now: t0 + Duration::from_secs(secs),
            local_budget: budget,
            local_used: used,
            shared_used: shared,
            gpu_idle,
        };

        let mut st = ReclaimState::new();
        // Disabled or missing budget never acts.
        assert_eq!(st.step(sample(0, 11 << 30, 500 << 20, true), false, false), ReclaimAction::None);
        let mut zero_budget = sample(0, 5 << 30, 500 << 20, true);
        zero_budget.local_budget = 0;
        assert_eq!(st.step(zero_budget, true, false), ReclaimAction::None);

        // Calm baseline never triggers reclaim.
        assert_eq!(st.step(sample(1, 8 << 30, 200 << 20, true), true, false), ReclaimAction::None);

        // Explicit local over-budget marks spill, does not reclaim while over budget.
        assert_eq!(st.step(sample(2, 10500 << 20, 1200 << 20, true), true, false), ReclaimAction::None);
        assert!(st.spilled && st.observed_local_over);

        // Tight headroom (below max(512 MiB, 5% = 512 MiB)) keeps waiting.
        assert_eq!(st.step(sample(3, (10 << 30) - (256 << 20), 1200 << 20, true), true, false), ReclaimAction::None);

        // Calm samples with headroom wait for RECLAIM_CALM_SAMPLES; paging backoff blocks firing.
        for s in 0..RECLAIM_CALM_SAMPLES {
            let act = st.step(sample(4 + u64::from(s), 8 << 30, 1200 << 20, true), true, true);
            assert_eq!(act, ReclaimAction::None);
        }

        // Clearing backoff triggers priority-only when GPU isn't idle.
        assert_eq!(
            st.step(sample(7, 8 << 30, 1200 << 20, false), true, false),
            ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: false }
        );
        // A cycle that touched nothing still respects cooldown.
        st.record_cycle(t0 + Duration::from_secs(7), 1200 << 20, 0);
        assert_eq!(st.step(sample(10, 8 << 30, 1200 << 20, true), true, false), ReclaimAction::None);

        // After cooldown, idle GPU permits eviction + make-resident.
        let t1 = 7 + RECLAIM_COOLDOWN.as_secs();
        assert_eq!(
            st.step(sample(t1, 8 << 30, 1200 << 20, true), true, false),
            ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: true }
        );
        st.record_cycle(t0 + Duration::from_secs(t1), 1200 << 20, 1);

        // No progress doubles cooldown.
        let t2 = t1 + RECLAIM_COOLDOWN.as_secs();
        assert_eq!(
            st.step(sample(t2, 8 << 30, 1200 << 20, true), true, false),
            ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: true }
        );
        assert_eq!(st.cooldown, RECLAIM_COOLDOWN * 2);
        st.record_cycle(t0 + Duration::from_secs(t2), 1200 << 20, 1);

        // Before doubled cooldown expires, stays idle.
        assert_eq!(st.step(sample(t2 + 15, 8 << 30, 1200 << 20, true), true, false), ReclaimAction::None);

        // Measurable drop (>= 32 MiB) resets cooldown to base.
        let t3 = t2 + (RECLAIM_COOLDOWN * 2).as_secs();
        assert_eq!(
            st.step(sample(t3, 8 << 30, 1100 << 20, true), true, false),
            ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: true }
        );
        assert_eq!(st.cooldown, RECLAIM_COOLDOWN);
        assert!(st.cooldown <= RECLAIM_MAX_COOLDOWN);

        // Over-budget seen before any calm sample still reclaims instead of
        // mistaking the already-spilled shared usage for baseline.
        let mut cold = ReclaimState::new();
        assert_eq!(cold.step(sample(0, 11 << 30, 1200 << 20, true), true, false), ReclaimAction::None);
        for s in 1..RECLAIM_CALM_SAMPLES {
            assert_eq!(cold.step(sample(u64::from(s), 8 << 30, 1200 << 20, true), true, false), ReclaimAction::None);
        }
        assert_eq!(
            cold.step(sample(u64::from(RECLAIM_CALM_SAMPLES), 8 << 30, 1200 << 20, true), true, false),
            ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: true }
        );
    }

    #[test]
    fn evict_then_make_resident_never_leaves_object_evicted_on_refusal() {
        use super::{EvictReclaimResult, evict_then_make_resident};
        let mut prio = false;
        let r = evict_then_make_resident(
            || prio = true,
            || Ok::<_, &str>(()),
            || Ok(()),
            || unreachable!(),
            || unreachable!(),
        );
        assert!(prio);
        assert_eq!(r, EvictReclaimResult::EnqueuedDenyOverbudget);

        let r2 = evict_then_make_resident(
            || {},
            || Ok::<_, &str>(()),
            || Err("overbudget"),
            || Ok(()),
            || unreachable!(),
        );
        assert_eq!(r2, EvictReclaimResult::EnqueuedAllowOverbudget);

        let r3 = evict_then_make_resident(
            || {},
            || Ok::<_, &str>(()),
            || Err("overbudget"),
            || Err("async failed"),
            || Ok(()),
        );
        assert_eq!(r3, EvictReclaimResult::SyncFallback);

        let r4 = evict_then_make_resident(
            || {},
            || Err("evict failed"),
            || unreachable!(),
            || unreachable!(),
            || unreachable!(),
        );
        assert_eq!(r4, EvictReclaimResult::EvictFailed("evict failed"));
    }

    #[test]
    fn reclaim_state_detects_silent_shared_spike_and_retires_false_positive() {
        use super::{
            RECLAIM_CALM_SAMPLES, RECLAIM_COOLDOWN, RECLAIM_MAX_COOLDOWN, ReclaimAction, ReclaimSample, ReclaimState,
        };
        let t0 = Instant::now();
        let sample = |secs: u64, shared: u64| ReclaimSample {
            now: t0 + Duration::from_secs(secs),
            local_budget: 12 << 30,
            local_used: 8 << 30,
            shared_used: shared,
            gpu_idle: true,
        };
        let mut st = ReclaimState::new();
        assert_eq!(st.step(sample(0, 180 << 20), true, false), ReclaimAction::None);
        // Shared jumps above 180 + 64 MiB without observed local breach.
        for s in 1..RECLAIM_CALM_SAMPLES {
            assert_eq!(st.step(sample(u64::from(s), 900 << 20), true, false), ReclaimAction::None);
        }
        let mut now_s = u64::from(RECLAIM_CALM_SAMPLES);
        let mut cooldown = RECLAIM_COOLDOWN;
        loop {
            let act = st.step(sample(now_s, 900 << 20), true, false);
            if act == ReclaimAction::None {
                assert!(!st.spilled, "false positive rebased once max backoff showed no drop");
                assert_eq!(st.baseline_shared, Some(900 << 20));
                break;
            }
            st.record_cycle(t0 + Duration::from_secs(now_s), 900 << 20, 1);
            now_s += cooldown.as_secs();
            cooldown = (cooldown * 2).min(RECLAIM_MAX_COOLDOWN);
            assert!(now_s < 1000, "backoff must converge and clear false positive");
        }
    }

    #[test]
    fn priority_only_cycles_back_off_and_an_evening_shared_floor_is_rebased() {
        use super::{RECLAIM_COOLDOWN, RECLAIM_MAX_COOLDOWN, ReclaimAction, ReclaimSample, ReclaimState};
        let t0 = Instant::now();
        // No idle fence, as `crate::cardmem` steps it: refreshes only.
        let sample = |secs: u64, used: u64, shared: u64| ReclaimSample {
            now: t0 + Duration::from_secs(secs),
            local_budget: 13 << 30,
            local_used: used,
            shared_used: shared,
            gpu_idle: false,
        };
        let refresh = ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: false };
        // Day: a calm floor. Dusk: the night's uploads raise the shared
        // floor to stay, the card keeping its headroom.
        let mut st = ReclaimState::new();
        assert_eq!(st.step(sample(0, 9 << 30, 200 << 20), true, false), ReclaimAction::None);
        let mut now_s = 1;
        let mut cycles = 0;
        loop {
            match st.step(sample(now_s, 9 << 30, 700 << 20), true, false) {
                ReclaimAction::None if !st.spilled => break,
                ReclaimAction::None => {}
                act => {
                    assert_eq!(act, refresh);
                    st.record_cycle(t0 + Duration::from_secs(now_s), 700 << 20, 4);
                    cycles += 1;
                }
            }
            now_s += 1;
            assert!(now_s < 600, "priority-only refreshes must back off and rebase");
        }
        // Refreshes 15 s, 30 s and 60 s apart, none showing a drop: the floor
        // is the night's, not a spill.
        assert_eq!(cycles, 3);
        assert_eq!(st.baseline_shared, Some(700 << 20));
        assert_eq!(st.cooldown, RECLAIM_COOLDOWN);
        assert_eq!(st.step(sample(now_s + 1, 9 << 30, 720 << 20), true, false), ReclaimAction::None);

        // A real spill past the budget: refreshes back off to the longest
        // cooldown and keep going; one that shows a drop returns to the
        // shortest.
        let mut st = ReclaimState::new();
        assert_eq!(st.step(sample(0, 9 << 30, 200 << 20), true, false), ReclaimAction::None);
        assert_eq!(st.step(sample(1, 14 << 30, 1200 << 20), true, false), ReclaimAction::None);
        let mut now_s = 2;
        let mut last_shared = 1200 << 20;
        while st.cooldown < RECLAIM_MAX_COOLDOWN {
            if st.step(sample(now_s, 9 << 30, last_shared), true, false) == refresh {
                st.record_cycle(t0 + Duration::from_secs(now_s), last_shared, 4);
            }
            now_s += 1;
            assert!(now_s < 600);
        }
        assert!(st.spilled, "a spill seen past the budget is never rebased away");
        last_shared -= 64 << 20;
        loop {
            if st.step(sample(now_s, 9 << 30, last_shared), true, false) == refresh {
                break;
            }
            now_s += 1;
            assert!(now_s < 900);
        }
        assert_eq!(st.cooldown, RECLAIM_COOLDOWN);
    }
}
