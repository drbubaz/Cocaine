//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). A view heap holds the title's slots in the title's order
//! (slot `i` made from what the title wrote at slot `i`, when it writes it:
//! view creation and descriptor copies), for the indices shaders compute
//! into the heap; then the slots of the lists a draw's view tables are read
//! through (`crate::draw`, `table_lists`): a null slot, the single slots lists and root views take, and the
//! staged views (`super::stage`). A sampler heap holds the title's samplers
//! in the title's order, made again when a draw reads one through a table
//! and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, v2_fast, view_at};
use crate::host::host;
use crate::shadow::UploadUnavailable;

/// The host resource a descriptor views and, for a shared `GPU_UPLOAD`
/// direct slab, a handle on the slice it views (`crate::directslab`): the
/// slice stays leased while the descriptor can be read, so a slot the title
/// has not rewritten never reads memory handed to another buffer, and a
/// live view no longer holds back every other slice of its 4 MiB slab.
/// Adapted from VODKA v0.8.0 (`KeptResource`), GPL-3.0-or-later.
pub(crate) struct KeptResource {
    // Declared first: the handle goes before the reference it is paired
    // with (`crate::directslab`'s count of handles never exceeds them).
    lease: Option<crate::directslab::DirectLease>,
    resource: ID3D12Resource,
}

impl KeptResource {
    /// `resource` (a reference of the caller's own) viewed from byte
    /// `offset`: the slab slice there pinned if `resource` is a direct slab.
    pub(crate) fn viewing(resource: ID3D12Resource, offset: u64) -> Self {
        let lease = crate::directslab::pin_view(&resource, offset);
        Self { lease, resource }
    }

    /// Whether `self` keeps the same resource and the same slab slice as `other`.
    fn same(&self, other: &Self) -> bool {
        self.key() == other.key()
    }

    /// What `self` holds, as one word: its slab slice's lease while it
    /// pins one (distinct for each slice of a slab), else its resource.
    pub(super) fn key(&self) -> usize {
        use windows::core::Interface;
        self.lease.as_ref().map_or(self.resource.as_raw() as usize, crate::directslab::DirectLease::key)
    }

    /// Retire behind the running submissions: a raw resource on its own
    /// (target invalidation and release batching see it), a pinned slice
    /// with its reference.
    pub(super) fn retire(self) {
        if self.lease.is_some() {
            crate::host::retire(self);
        } else {
            crate::host::retire(self.resource);
        }
    }
}

impl From<ID3D12Resource> for KeptResource {
    fn from(resource: ID3D12Resource) -> Self {
        Self { lease: None, resource }
    }
}

impl Clone for KeptResource {
    fn clone(&self) -> Self {
        // The reference before the handle (`crate::directslab`).
        let resource = self.resource.clone();
        Self { lease: self.lease.as_ref().map(crate::directslab::DirectLease::pin), resource }
    }
}

impl std::ops::Deref for KeptResource {
    type Target = ID3D12Resource;

    fn deref(&self) -> &ID3D12Resource {
        &self.resource
    }
}

pub(crate) struct HostHeap {
    // Unregister before releasing the COM heap and allowing VA reuse.
    _range: Option<GpuRange>,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    /// Required for every view heap. Sampler heaps have no view copies.
    shadow: Option<ViewShadow>,
    /// The heap's first shader-visible handle (`GetGPUDescriptorHandleForHeapStart`).
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's.
    count: u32,
    /// Dynamic slots from `dynamic_base` on: [`SINGLES`] in view heaps,
    /// none in sampler heaps.
    dynamic: u32,
    /// The first dynamic slot: the slot after the null slot that ends the
    /// title's ([`HostHeap::title_null`]).
    dynamic_base: u32,
    sampler: bool,
    /// Fixed at adapter selection, just like the shader translation policy.
    pub(super) amd: bool,
    /// View heaps: the title memory the raw view at the first dynamic slot
    /// shows, its first address and its end (both 0: no view), and under
    /// the lock whether its making was tried ([`HostHeap::heap_view`]).
    heap_view: ([std::sync::atomic::AtomicU64; 2], Mutex<bool>),
    /// The record (view index and generation) each slot was last made from
    /// ([`HostHeap::make_from`]). Its lock is held by every making from the
    /// read of the record to the end of its judgement.
    made: crate::renderopt::Made,
    /// Lock-free mirror of fully-published slot keys (`generation << 32 | index`).
    /// Cleared to 0 under `made` lock before mutating a slot and stored with
    /// `Release` only after the D3D12 descriptor and `kept` state are committed.
    made_ready: Box<[std::sync::atomic::AtomicU64]>,
    /// RAM copy of the write-combined strides and membership of the buffer set.
    mirror: Option<Box<crate::renderopt::Mirror>>,
    /// With `mirror`: the kind of null view each title slot was last made
    /// null with by [`HostHeap::make_from`] (`NULL_KIND_*`), so a buffer
    /// view written again over a slot that already reads the same null
    /// writes no descriptor ([`null_kind_with`]). Any other write of the
    /// slot ([`HostHeap::write_cpu`]) clears it. Empty without `mirror`.
    null_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// The buffer null kind (`NULL_KIND_CBV`, `_BUF_SRV`, `_BUF_UAV`) of the
    /// view each title slot was last made with, recorded at its making, so
    /// [`HostHeap::clear_stale`] writes the exact null of a slot whose
    /// view has ended (`view_at` gives `None`) in place of a 2D texture
    /// null (a mismatched null is an RDNA 2 TDR hazard). `NULL_KIND_OTHER`
    /// keeps the old null. Empty for sampler heaps. Adapted from
    /// larp-more-better v0.7.0 (`slot_null_kind`), GPL-3.0-or-later.
    slot_null_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// This host heap among all made in the run, for the title slots left
    /// unmade while their texture pages in ([`PAGING_SLOTS`]): another heap
    /// at the same title address is never taken for this one.
    paging_id: u64,
    /// Sampler keys published only after the corresponding host slot is made.
    sampler_made: Box<[std::sync::atomic::AtomicU64]>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Vec<Mutex<Option<KeptResource>>>,
    /// Title slots (`index < count`) that currently hold a resource in `kept`,
    /// packed as an atomic bitset (~128 KiB for 1M slots) so `replace_kept`
    /// skips locking `self.kept[index]` on `None -> None` transitions (deferred
    /// buffer writes and null heap-pass slots) and `keeps()` stays lock-free.
    kept_title: AtomicSlotSet,
    /// Only one allocator has storage. Select it for the lifetime of this heap.
    fast_pool: Option<v2_fast::AtomicSlotPool>,
    /// The slots of the staged region lent to bundles
    /// ([`HostHeap::dynamic_bundle`]). None with the legacy allocator.
    lent: Option<super::lent::Lent>,
    /// Legacy cursor and bitmap of dynamic slots held by outstanding lists.
    next: Mutex<DynamicSlots>,
    /// Dynamic slots (`index >= dynamic_base`) that currently hold a resource
    /// in `kept`, packed as atomic bitset words so `release()` skips locking
    /// `kept` for single slots held by lists (`make_held`).
    kept_dynamic: Box<[std::sync::atomic::AtomicU64]>,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`larp_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address, its mapping, and a RAM
    /// shadow (`Strides`) that elides unchanged write-combined stores even
    /// when `LARP_OPT_VIEW_MIRROR` is off.
    strides: Option<(u64, Strides)>,
    /// View heaps: the bytes (0, 4, 8 or 12) by which the raw buffer view
    /// at each host slot begins before the console's view it was made from
    /// (`larp_shader::emit::SLOT_SHIFTS`; 0 for any other view), written
    /// with the slot's descriptor ([`HostHeap::set_shift`]): as the
    /// stride table, `SLOT_STRIDES_COUNT` dwords, its GPU address and its
    /// mapping ([`Shifts`], which owns the backing buffer so clones such as
    /// `stage::REGION` never outlive its mapping; larp #5488). Every slot of
    /// the heap lies below that count.
    shifts: Option<(u64, std::sync::Arc<Shifts>)>,
    /// Title slots holding buffer views (lock-free atomic bitset, `larpcity/larp#888`).
    /// Such a view gets its host slot (and its memory a host copy) only when
    /// something reads it: a draw through a table, or [`HostHeap::buffer_slots`]
    /// for shaders that pick buffers from the whole heap.
    buffers: AtomicSlotSet,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them (lock-free 2-level bitset).
    changed: AtomicChangeSet,
    /// Diagnostics: per slot (the title's, then the dynamic ones), why the
    /// placed texture view it was last made from reads nothing
    /// (`crate::nullviews`; 0: it reads its texture, or is no such view).
    #[cfg(feature = "diagnostics")]
    null_why: Vec<std::sync::atomic::AtomicU8>,
    /// View heaps with `LARP_PLANE_MAIN_HEAP`: the ring of slots past the
    /// lists' single slots ([`singles_for_lists`]) the depth-plane pass
    /// writes its views into (`crate::host::PlaneRing`), so it draws with
    /// this heap bound.
    plane_ring: Option<std::sync::Arc<crate::host::PlaneRing>>,
    /// Sampler heaps with `LARP_PLANE_MAIN_HEAP`: the heap, for the
    /// depth-plane pass to bind beside a view heap's ring.
    sampler_hold: Option<std::sync::Arc<crate::host::SamplerHeapHold>>,
    /// Sampler heaps: registration in `crate::sampler` so pre-DLSS samplers
    /// are rewritten live when upscaler render scale changes (adapted from
    /// larp-more-better v0.6.3, GPL-3.0-or-later).
    _live_sampler: Option<std::sync::Arc<crate::sampler::LiveHeap>>,
    /// View heaps with `LARP_ENDED_VIEW_SWEEP`: the title slots each
    /// published key ([`HostHeap::made_ready`]) was made in, so a sweep of
    /// the slots of ended views ([`HostHeap::unmake_reset_views`]) visits
    /// those slots, not the whole heap.
    ready_slots: Option<ReadySlots>,
}

/// The key in `made` of a slot that shows a view made from its record while
/// that record names another texture now ([`HostHeap::make_from`]): a key
/// no record has (generation 0, which no record of a table entry carries
/// and no record of another kind can: their generations carry the kind's
/// bits), and not 0, which is a slot that shows nothing.
const REMADE_AWAY: u64 = u32::MAX as u64;

/// Who makes a title slot's host slot ([`HostHeap::mirror_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    /// The title's write of the slot's record (a device call that makes or
    /// copies a view), on the thread that writes.
    Write,
    /// A draw that reads the slot through a table.
    Draw,
    /// The buffer pass resolving this slot for its own picks.
    HeapPass,
    /// A submission's drain, after the fills it sends ahead of its lists
    /// (`super::mirror_now`).
    Drain,
}

/// An empty record on Radeon can still have a live descriptor while
/// slotfree holds the slot (lemonteaau's larp-amd#209 via vodka-rdna
/// 1d86ea3). Only the heap pass needs to distinguish this from removal.
pub(crate) enum Mirrored {
    Held,
    Resolved(Option<View>),
}

impl Mirrored {
    fn recorded_view(self) -> Option<View> {
        match self {
            Self::Held => None,
            Self::Resolved(view) => view,
        }
    }
}

// Null kinds of a title slot made null for a buffer view not made yet
// ([`HostHeap::null_kind`]). Duplicate-null elision adapted from
// larp-more-better v0.6.1 (`descriptor/host.rs`, GPL-3.0-or-later).
const NULL_KIND_OTHER: u8 = 0;
const NULL_KIND_CBV: u8 = 1;
const NULL_KIND_BUF_SRV: u8 = 2;
const NULL_KIND_BUF_UAV: u8 = 3;

/// The null [`neutral_for`] writes for `view`, where it is one of a few
/// fixed buffer nulls (it then depends on nothing else of the view);
/// [`NULL_KIND_OTHER`] for every other view.
fn null_kind_with(view: &View, is_buffer: impl Fn(&usize) -> bool) -> u8 {
    // `neutral_for` gives these a neutral texture, not a null.
    let neutral = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        _ => 0,
    };
    if neutral == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 || neutral == D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32 {
        return NULL_KIND_OTHER;
    }
    // As `write_null` tells them apart.
    match view {
        View::Constant(..) => NULL_KIND_CBV,
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => NULL_KIND_BUF_SRV,
        View::Placed(false, resource, _) if resource[0] == 1 => NULL_KIND_BUF_SRV,
        View::Unordered(r, _, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => NULL_KIND_BUF_UAV,
        View::Placed(true, resource, _) if resource[0] == 1 => NULL_KIND_BUF_UAV,
        _ => NULL_KIND_OTHER,
    }
}

/// The slot shape `write_null` gives a null of `kind`.
fn null_kind_shape(kind: u8) -> u8 {
    if kind == NULL_KIND_BUF_SRV { 11 } else { 0 }
}

/// The buffer null kind of a view made with slot `shape`, from the view and
/// the shape alone (no lookup of the title object): [`NULL_KIND_OTHER`]
/// where neither tells. Adapted from larp-more-better v0.7.0,
/// GPL-3.0-or-later.
fn made_null_kind(view: &View, shape: u8) -> u8 {
    if matches!(shape & !UAV_SHAPE, 10 | 11) {
        return if shape & UAV_SHAPE != 0 { NULL_KIND_BUF_UAV } else { NULL_KIND_BUF_SRV };
    }
    match view {
        View::Constant(..) => NULL_KIND_CBV,
        View::Shader(_, Some(desc)) if desc[1] == 1 => NULL_KIND_BUF_SRV,
        View::Unordered(_, _, Some(desc)) if desc[1] == 1 => NULL_KIND_BUF_UAV,
        View::Placed(false, resource, _) if resource[0] == 1 => NULL_KIND_BUF_SRV,
        View::Placed(true, resource, _) if resource[0] == 1 => NULL_KIND_BUF_UAV,
        _ => NULL_KIND_OTHER,
    }
}

/// Whether `resource` has a live unordered access view of its depth plane
/// in the view table: a split depth texture can be used from another list
/// before its first bind is recorded, and only such textures need their
/// second (plane) twin made. A view with no description reads plane zero.
/// Adapted from VODKA v0.8.0, GPL-3.0-or-later.
// Post-merge: read by the lazy depth-plane twins (`crate::resource`,
// `crate::barriers`), which the coordinator wires.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn has_registered_depth_plane_uav(resource: usize) -> bool {
    let views = super::VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    views.by_resource.get(&resource).is_some_and(|entries| {
        entries.iter().any(|&i| {
            let Some((view, _)) = views.list.get(i).and_then(|slot| slot.read(None)) else { return false };
            let View::Unordered(r, _, desc) = &view else { return false };
            *r == resource
                && views.index.get(&view) == Some(&i)
                && !desc.as_ref().is_some_and(|words| stencil_plane_uav(&uav_desc(words)))
        })
    })
}

/// Whether `view` is an unordered access view of a depth texture's stencil
/// plane ([`stencil_plane_uav`]); one with no description is of plane zero.
pub(crate) fn of_stencil_plane(view: &View) -> bool {
    matches!(view, View::Unordered(_, _, Some(words)) if stencil_plane_uav(&uav_desc(words)))
}

/// Whether a title unordered access view is of a stencil plane: plane 1,
/// or a stencil view format (22, 47).
fn stencil_plane_uav(desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> bool {
    // SAFETY: the dimension selects the active union member.
    let plane = match desc.ViewDimension {
        D3D12_UAV_DIMENSION_TEXTURE2D => unsafe { desc.Anonymous.Texture2D.PlaneSlice },
        D3D12_UAV_DIMENSION_TEXTURE2DARRAY => unsafe { desc.Anonymous.Texture2DArray.PlaneSlice },
        _ => 0,
    };
    plane == 1 || matches!(desc.Format.0, 22 | 47)
}

/// Writes the null of buffer null `kind` at `at`: its slot shape, or `None`
/// for [`NULL_KIND_OTHER`] (nothing written).
fn null_of_kind(kind: u8, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<u8> {
    match kind {
        NULL_KIND_CBV => {
            let Some(host) = host() else { return Some(0) };
            // SAFETY: a slot of our heap; a zero location makes a null view.
            unsafe { host.device.CreateConstantBufferView(Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC::default()), at) };
            crate::shows::wrote(at, None, "null");
        }
        NULL_KIND_BUF_SRV => null_buffer_view(at),
        NULL_KIND_BUF_UAV => {
            let Some(host) = host() else { return Some(0) };
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                ..Default::default()
            };
            // SAFETY: a slot of our heap; a null resource is allowed with a desc.
            unsafe {
                host.device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&desc), at)
            };
            crate::shows::wrote(at, None, "null");
        }
        _ => return None,
    }
    Some(null_kind_shape(kind))
}

/// Whether a making of a title slot may skip writing its null: the slot
/// was made null last ([`HostHeap::make_from`] keyed it 0) with the same
/// kind, and nothing wrote it since ([`HostHeap::write_cpu`]).
fn elides_null(wanted: u8, was: u8, prev_made: u64, again: bool) -> bool {
    wanted != NULL_KIND_OTHER && was == wanted && prev_made == 0 && !again
}

// Title slots left unmade while their texture pages in: a slot whose
// texture's `crate::residency::settle` timed out reads its neutral view
// and is made (`retry_paging_slots`) once the paging fence signals,
// instead of staying missing until the title rewrites it. Adapted from
// larp-more-better v0.6.1 (`descriptor/host.rs` `PAGING_SLOTS`,
// GPL-3.0-or-later).

/// A host heap ([`HostHeap::paging_id`]) and title slot.
type PagingKey = (u64, u32);

struct PagingSlot<F> {
    /// Which queueing this is: a retry takes only its own.
    ticket: u64,
    /// The title's handle of the slot.
    handle: u64,
    fence: F,
}

/// The slots waiting, by heap and slot (`F`: the paging fence).
struct PagingSlots<F> {
    map: std::collections::HashMap<PagingKey, PagingSlot<F>>,
    next: u64,
}

impl<F> Default for PagingSlots<F> {
    fn default() -> Self {
        Self { map: Default::default(), next: 1 }
    }
}

impl<F> PagingSlots<F> {
    /// Queues `key` (again), replacing an earlier wait; its ticket.
    fn queue(&mut self, key: PagingKey, handle: u64, fence: F) -> u64 {
        let ticket = self.next;
        self.next += 1;
        self.map.insert(key, PagingSlot { ticket, handle, fence });
        ticket
    }

    /// Removes `key`'s entry if `ticket` is still its own (`None`: any).
    fn remove(&mut self, key: PagingKey, ticket: Option<u64>) -> bool {
        if self.map.get(&key).is_none_or(|slot| ticket.is_some_and(|t| t != slot.ticket)) {
            return false;
        }
        self.map.remove(&key);
        true
    }

    /// Drops every slot of host heap `paging_id`.
    fn forget(&mut self, paging_id: u64) {
        self.map.retain(|&(id, _), _| id != paging_id);
    }

    /// The slots whose fence no longer waits: key, ticket, handle, status.
    fn settled(
        &self,
        status: impl Fn(&F) -> crate::residency::Publication,
    ) -> Vec<(PagingKey, u64, u64, crate::residency::Publication)> {
        self.map
            .iter()
            .filter_map(|(&key, slot)| {
                let now = status(&slot.fence);
                (now != crate::residency::Publication::Waiting).then_some((key, slot.ticket, slot.handle, now))
            })
            .collect()
    }
}

static PAGING_SLOTS: Mutex<Option<PagingSlots<crate::residency::PublicationFence>>> = Mutex::new(None);
/// Entries of [`PAGING_SLOTS`]: 0 lets the drain and the makings go by
/// without its lock.
static PAGING_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Runs `f` on [`PAGING_SLOTS`] and publishes its count.
fn with_paging_slots<R>(f: impl FnOnce(&mut PagingSlots<crate::residency::PublicationFence>) -> R) -> R {
    let mut slots = PAGING_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let slots = slots.get_or_insert_with(Default::default);
    let r = f(slots);
    PAGING_COUNT.store(slots.map.len(), std::sync::atomic::Ordering::Release);
    r
}

fn queue_paging_slot(key: PagingKey, handle: u64, fence: crate::residency::PublicationFence) {
    with_paging_slots(|slots| slots.queue(key, handle, fence));
}

fn remove_paging_slot(key: PagingKey, ticket: Option<u64>) -> bool {
    with_paging_slots(|slots| slots.remove(key, ticket))
}

fn forget_paging_slots_of(paging_id: u64) {
    with_paging_slots(|slots| slots.forget(paging_id));
}

/// Whether any title slot waits for its texture's paging.
pub(crate) fn paging_slots_waiting() -> bool {
    PAGING_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// Per submission's drain: the title slots whose texture's paging has
/// finished are made from their record now (a lost device drops them).
pub(crate) fn retry_paging_slots() {
    use crate::residency::Publication;
    let settled = with_paging_slots(|slots| slots.settled(crate::residency::PublicationFence::status));
    for ((id, index), ticket, handle, status) in settled {
        // Taken out first: the making queues the slot again if another
        // texture of its record is still paging in.
        if remove_paging_slot((id, index), Some(ticket)) && status == Publication::Ready {
            super::remake_paging_slot(id, index, handle);
        }
    }
}

/// The wait of a title slot whose memory another host copy answers for now,
/// before the slot is made again ([`HostHeap::follow_copy`]): until no list
/// runs any more that was recorded before the pass that first brought the
/// other copy up to date. Such a list could read the slot, and with it
/// bytes the copy does not hold yet.
#[derive(Clone, Copy)]
struct Follow {
    /// The copy the slot waits for (`crate::shadow::Shadow::id`).
    copy: u64,
    /// The frame a heap pass last found it waiting in.
    seen: u64,
    /// From this frame on those lists have been sent.
    sent: u64,
    /// The last submission started by then.
    until: Option<u64>,
}

/// The title slots in that wait, by heap and slot.
struct Following {
    waits: std::collections::BTreeMap<PagingKey, Follow>,
    /// The frame waits no pass asks about were last dropped in.
    swept: u64,
}

static FOLLOWING: Mutex<Following> = Mutex::new(Following::new());

/// Frames after which a wait no heap pass asked about is dropped: the title
/// wrote the slot's record meanwhile, or let the heap go.
const FOLLOW_FORGET: u64 = 8;

/// `LARP_HEAP_SLOT_FOLLOW` (on unless `0`, `off`, `false` or `no`): a buffer
/// view's slot is made again when its memory gets another host copy
/// ([`HostHeap::follow_copy`]). Read once.
fn slots_follow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::abtest::pick("LARP_HEAP_SLOT_FOLLOW", *ON.get_or_init(|| crate::optimization("LARP_HEAP_SLOT_FOLLOW")))
}

impl Following {
    const fn new() -> Self {
        Self { waits: std::collections::BTreeMap::new(), swept: 0 }
    }

    /// Whether the wait of slot `key` for the copy `copy` is over at `frame`,
    /// with the swap chain's `buffers` and the submissions started and
    /// finished (`crate::host::submissions`). As a piece's storage waits
    /// (`crate::pieces`): the lists recorded a frame or two earlier are sent
    /// first, then what was sent by then finishes. Another copy than the one
    /// it waited for begins the wait anew.
    fn due(&mut self, key: PagingKey, copy: u64, frame: u64, buffers: u64, (started, finished): (u64, u64)) -> bool {
        if self.swept != frame {
            self.swept = frame;
            self.waits.retain(|_, wait| frame.saturating_sub(wait.seen) <= FOLLOW_FORGET);
        }
        let anew = Follow { copy, seen: frame, sent: frame.saturating_add(buffers.max(3)), until: None };
        let wait = self.waits.entry(key).or_insert(anew);
        if wait.copy != copy {
            *wait = anew;
        }
        wait.seen = frame;
        let due = frame >= wait.sent && *wait.until.get_or_insert(started) <= finished;
        if due {
            self.waits.remove(&key);
        }
        due
    }
}

/// Title slot `index` was made again and shows the copy of `[address,
/// address + len)` now (`empty`: it showed nothing before). Counted, and
/// said at 1, 2, 4, 8 ...: without it a shader that picks the slot would have
/// read old bytes until the title wrote the record again. (Whether one still
/// picks it is not known here: the title may have let go of the memory.)
#[cold]
fn followed(index: u32, address: u64, len: u64, empty: bool) {
    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            n,
            slot = index,
            address = format_args!("{address:#x}"),
            len,
            empty,
            "buffer views picked by index: the memory of a slot's view had another host copy than the one the slot \
             showed, made again (said at 1, 2, 4, 8 ...)"
        );
    }
}

/// The title slot making on this thread ([`HostHeap::make_from`]) and
/// whether a texture of it is still paging in ([`settle_view`]).
#[derive(Default)]
enum Capture {
    /// Not making a title slot: a view no sent list reads.
    #[default]
    Off,
    Armed,
    Blocked(Option<crate::residency::PublicationFence>),
}

thread_local! {
    static PAGING_CAPTURE: std::cell::Cell<Capture> = const { std::cell::Cell::new(Capture::Off) };
}

/// Arms [`PAGING_CAPTURE`] over one title slot's making.
struct PagingCapture(Option<Capture>);

impl PagingCapture {
    fn arm() -> Self {
        Self(Some(PAGING_CAPTURE.replace(Capture::Armed)))
    }

    /// `Some(fence)`: a texture of the view was still paging in, so the
    /// slot must not count as made (the fence `None`: the device is lost).
    fn finish(mut self) -> Option<Option<crate::residency::PublicationFence>> {
        let before = self.0.take().unwrap_or_default();
        match PAGING_CAPTURE.replace(before) {
            Capture::Blocked(fence) => Some(fence),
            Capture::Armed | Capture::Off => None,
        }
    }
}

impl Drop for PagingCapture {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PAGING_CAPTURE.set(before);
        }
    }
}

/// Before a view of `texture` is written: waits, bounded, for its paging
/// (`crate::residency::settle`). In a title slot's making a timeout leaves
/// the view unmade (`false`) and the slot to [`retry_paging_slots`]; any
/// other view is written, the lists that read it go behind the paging.
fn settle_view(texture: &ID3D12Resource) -> bool {
    let title_slot = PAGING_CAPTURE.with(|c| {
        let now = c.take();
        let armed = !matches!(now, Capture::Off);
        c.set(now);
        armed
    });
    match crate::residency::settle(texture, title_slot) {
        Ok(()) => true,
        Err(fence) if title_slot => {
            PAGING_CAPTURE.set(Capture::Blocked(fence));
            false
        }
        Err(_) => true,
    }
}

/// Lock-free atomic bitset of title descriptor slots (`HostHeap::buffers`).
struct AtomicSlotSet {
    bits: Box<[std::sync::atomic::AtomicU64]>,
    len: u32,
}

impl AtomicSlotSet {
    fn new(len: u32) -> Self {
        let words = (len as usize).div_ceil(64);
        Self {
            bits: (0..words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            len,
        }
    }

    #[inline]
    fn insert(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].fetch_or(mask, std::sync::atomic::Ordering::AcqRel) & mask) == 0
    }

    #[inline]
    fn remove(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].fetch_and(!mask, std::sync::atomic::Ordering::AcqRel) & mask) != 0
    }

    #[inline]
    fn contains(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].load(std::sync::atomic::Ordering::Acquire) & mask) != 0
    }

    fn collect_all(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (w, word) in self.bits.iter().enumerate() {
            let bits = word.load(std::sync::atomic::Ordering::Acquire);
            if bits == 0 {
                continue;
            }
            append_slots(&mut out, w, bits);
        }
        out
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn collect_from(&self, from: u32, most: usize) -> Vec<u32> {
        if from >= self.len || most == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(most.min(64));
        let start_word = (from >> 6) as usize;
        let first_mask = !0u64 << (from & 63);
        for (offset, word) in self.bits[start_word..].iter().enumerate() {
            let mut bits = word.load(std::sync::atomic::Ordering::Acquire);
            if offset == 0 {
                bits &= first_mask;
            }
            if bits == 0 {
                continue;
            }
            let base = ((start_word + offset) as u32) << 6;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                out.push(base + b);
                if out.len() == most {
                    return out;
                }
            }
        }
        out
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn count(&self) -> usize {
        self.bits
            .iter()
            .map(|w| w.load(std::sync::atomic::Ordering::Relaxed).count_ones() as usize)
            .sum()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.bits.iter().all(|w| w.load(std::sync::atomic::Ordering::Acquire) == 0)
    }
}

/// The slots of `held` published (`ready`) as made from a view that has
/// `ended` (index and generation), each with its key.
fn holding_ended(
    held: &AtomicSlotSet,
    ready: &[std::sync::atomic::AtomicU64],
    ended: impl Fn(u32, u32) -> bool,
) -> Vec<(u32, u64)> {
    held.collect_all()
        .into_iter()
        .filter_map(|index| {
            let key = ready.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire);
            (key != 0 && ended(key as u32, (key >> 32) as u32)).then_some((index, key))
        })
        .collect()
}

/// A fully dirty word is common after a sequential table update. Reserve
/// and write its 64 indices in one go. Keep sparse words proportional to
/// the number of changed slots and never round up the final partial word.
#[inline]
fn append_slots(out: &mut Vec<u32>, word: usize, mut bits: u64) {
    let base = (word as u32) << 6;
    if bits == u64::MAX {
        out.extend((0..64).map(|i| base + i));
        return;
    }
    while bits != 0 {
        out.push(base + bits.trailing_zeros());
        bits &= bits - 1;
    }
}

/// Lock-free 2-level atomic change bitset (`HostHeap::changed`).
///
/// Writers set the leaf bit first (`SeqCst`) and then ensure the coarse
/// summary bit is set; drainers clear the summary word first (`SeqCst`) and
/// then swap each flagged leaf word (`SeqCst`). By `SeqCst` total order, any
/// leaf write that lands after a drainer's leaf swap sees either the cleared
/// summary bit (and re-sets it) or a concurrent writer's fresh summary bit, so
/// no change can ever be lost.
struct AtomicChangeSet {
    bits: Box<[std::sync::atomic::AtomicU64]>,
    summary: Box<[std::sync::atomic::AtomicU64]>,
    len: u32,
}

impl AtomicChangeSet {
    fn new(len: u32) -> Self {
        let words = (len as usize).div_ceil(64);
        let summary_words = words.div_ceil(64);
        Self {
            bits: (0..words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            summary: (0..summary_words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            len,
        }
    }

    #[inline]
    fn insert(&self, index: u32) {
        use std::sync::atomic::Ordering;
        if index >= self.len {
            return;
        }
        let word = (index >> 6) as usize;
        let mask = 1u64 << (index & 63);
        self.bits[word].fetch_or(mask, Ordering::SeqCst);
        let sw = word >> 6;
        let smask = 1u64 << (word & 63);
        if self.summary[sw].load(Ordering::SeqCst) & smask == 0 {
            self.summary[sw].fetch_or(smask, Ordering::SeqCst);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    #[inline]
    fn contains(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].load(std::sync::atomic::Ordering::Acquire) & mask) != 0
    }

    fn drain(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering;
        let mut out = Vec::new();
        for (sw, summary_word) in self.summary.iter().enumerate() {
            if summary_word.load(Ordering::Acquire) == 0 {
                continue;
            }
            let mut sm = summary_word.swap(0, Ordering::SeqCst);
            let word_base = sw << 6;
            while sm != 0 {
                let bit = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                let word_idx = word_base + bit;
                let bits = self.bits[word_idx].swap(0, Ordering::SeqCst);
                append_slots(&mut out, word_idx, bits);
            }
        }
        out
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.bits.iter().all(|w| w.load(std::sync::atomic::Ordering::Acquire) == 0)
    }
}

/// `buffer` names the maker of a live buffer, or is None for a removal.
/// The heap pass updates this very pick from the view it just made. Skip
/// only its own insertion: a title write may already have queued the same
/// slot since the pass took the changes. Adapted from iceboerg00/larp-amd
/// 9fc9808c (larp-amd-refined d7f9d664, GPL-3.0), scoped to the producer.
fn queue_buffer_change(changed: &AtomicChangeSet, index: u32, buffer: Option<By>) {
    if buffer != Some(By::HeapPass) {
        changed.insert(index);
    }
}

/// Replaces `kept[index]` with `resource`. When `title_bits` is supplied
/// (title slots `index < count`, never touched by dynamic `release`), a
/// `None -> None` transition returns immediately without locking `kept[index]`,
/// and `title_bits` is only mutated when occupancy flips.
fn replace_kept_slot<T>(
    kept_slots: &[Mutex<Option<T>>],
    title_bits: Option<&AtomicSlotSet>,
    index: u32,
    resource: Option<T>,
    same: impl FnOnce(&T, &T) -> bool,
    mark_dynamic: impl FnOnce(bool),
) -> Option<T> {
    let has = resource.is_some();
    if !has && title_bits.is_some_and(|bits| !bits.contains(index)) {
        return None;
    }
    let Some(slot) = kept_slots.get(index as usize) else {
        return None;
    };
    let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
    // A mip range can change without replacing the resource. The existing
    // reference already protects every reader of this slot (a slab's other
    // slice is another resource: its lease differs).
    if let (Some(old), Some(new)) = (&*kept, &resource)
        && same(old, new)
    {
        if title_bits.is_none() {
            mark_dynamic(true);
        }
        return None;
    }
    let had = kept.is_some();
    let old = std::mem::replace(&mut *kept, resource);
    if let Some(bits) = title_bits {
        if had != has {
            if has {
                bits.insert(index);
            } else {
                bits.remove(index);
            }
        }
    } else {
        mark_dynamic(has);
    }
    drop(kept);
    old
}

/// The title slots each published key of a view heap ([`HostHeap::made_ready`],
/// `generation << 32 | view index`) was made in (`LARP_ENDED_VIEW_SWEEP`,
/// default on; adapted from larp-more-better v0.6.3's O(ended) sweep,
/// GPL-3.0-or-later): a sweep of the slots of views that ended
/// ([`HostHeap::unmake_reset_views`]) looks up the ended keys instead of
/// reading all of the heap's million slots under the submission lock.
///
/// Slots are added before their key is published and never taken out when
/// it is replaced: a sweep checks each slot's key again under its lock, as
/// the whole-heap sweep does. A shard whose map has grown past its bound
/// drops the slots that no longer show the key they are listed under.
struct ReadySlots {
    shards: Box<[Mutex<ReadyShard>]>,
}

/// One shard of [`ReadySlots`]: listed slots by key, and the size past
/// which it is pruned next.
struct ReadyShard {
    by_key: crate::host::FastMap<u64, ReadyList>,
    listed: usize,
    prune_at: usize,
}

/// The slots listed under a key: almost always one.
#[derive(Debug, PartialEq, Eq)]
enum ReadyList {
    One(u32),
    Many(Vec<u32>),
}

const READY_SHARDS: usize = 256;
/// The fewest slots a shard lists before its first pruning.
const READY_PRUNE_MIN: usize = 1024;

impl ReadySlots {
    fn new() -> Self {
        Self {
            shards: (0..READY_SHARDS)
                .map(|_| Mutex::new(ReadyShard { by_key: Default::default(), listed: 0, prune_at: READY_PRUNE_MIN }))
                .collect(),
        }
    }

    fn shard(&self, key: u64) -> std::sync::MutexGuard<'_, ReadyShard> {
        // The view index's low bits: consecutive views spread over the shards.
        self.shards[key as usize % READY_SHARDS].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Slot `index` is about to show `key`. `shows`: what a slot shows now,
    /// for pruning.
    fn note(&self, key: u64, index: u32, shows: impl Fn(u32) -> u64) {
        let mut shard = self.shard(key);
        let added = match shard.by_key.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(ReadyList::One(index));
                true
            }
            std::collections::hash_map::Entry::Occupied(mut o) => match o.get_mut() {
                ReadyList::One(at) if *at == index => false,
                ReadyList::One(at) => {
                    let first = *at;
                    *o.get_mut() = ReadyList::Many(vec![first, index]);
                    true
                }
                ReadyList::Many(slots) if slots.contains(&index) => false,
                ReadyList::Many(slots) => {
                    slots.push(index);
                    true
                }
            },
        };
        if added {
            shard.listed += 1;
            if shard.listed > shard.prune_at {
                shard.prune(key, &shows);
            }
        }
    }

    /// The slots listed under `key`, each with the key.
    fn slots_of(&self, key: u64, out: &mut Vec<(u32, u64)>) {
        match self.shard(key).by_key.get(&key) {
            Some(ReadyList::One(at)) => out.push((*at, key)),
            Some(ReadyList::Many(slots)) => out.extend(slots.iter().map(|&at| (at, key))),
            None => {}
        }
    }
}

impl ReadyShard {
    /// Drops the slots that show another key than the one they are listed
    /// under, keeping `keep` (being published) whatever its slot shows now.
    fn prune(&mut self, keep: u64, shows: &impl Fn(u32) -> u64) {
        let mut listed = 0;
        self.by_key.retain(|&key, list| {
            if key == keep {
                listed += match list {
                    ReadyList::One(_) => 1,
                    ReadyList::Many(slots) => slots.len(),
                };
                return true;
            }
            match list {
                ReadyList::One(at) => {
                    let alive = shows(*at) == key;
                    listed += usize::from(alive);
                    alive
                }
                ReadyList::Many(slots) => {
                    slots.retain(|&at| shows(at) == key);
                    listed += slots.len();
                    match slots.as_slice() {
                        [] => false,
                        [one] => {
                            *list = ReadyList::One(*one);
                            true
                        }
                        _ => true,
                    }
                }
            }
        });
        self.listed = listed;
        // Amortized: the shard grows to twice what is still shown first.
        self.prune_at = (2 * listed).max(READY_PRUNE_MIN);
    }
}

/// Commit under the slot lock after replacing the descriptor and its hold.
/// The writer cleared `ready` before touching either. A failed upload leaves
/// both keys clear, even when the same record was previously ready.
fn publish_mirror_key(
    made: &mut crate::renderopt::MadeSlot<'_>,
    ready: &std::sync::atomic::AtomicU64,
    changed: &AtomicChangeSet,
    index: u32,
    publication: Result<u64, UploadUnavailable>,
) {
    let Ok(key) = publication else {
        made.set(0);
        // The pass took its batch before making any slots. Explicitly queue
        // this one for the next pass even when note_buffer skipped our write.
        queue_buffer_change(changed, index, None);
        return;
    };
    made.set(key);
    if key != 0 && key != REMADE_AWAY {
        ready.store(key, std::sync::atomic::Ordering::Release);
    }
}

/// Drains `changed` lock-free via its 2-level summary bitset.
fn drain_buffer_changes(changed: &AtomicChangeSet) -> Vec<u32> {
    changed.drain()
}

/// Updates lock-free `buffers` membership for title slot `index` (serialized
/// by the caller's `self.made.lock(index)`) and notifies `changed`. When
/// `mirror` is active, both non-buffer-to-non-buffer and buffer-to-buffer
/// steady-state writes skip touching `buffers`.
fn update_buffer_membership(
    buffers: &AtomicSlotSet,
    changed: &AtomicChangeSet,
    mirror: Option<&crate::renderopt::Mirror>,
    index: u32,
    is_buffer: bool,
    by: Option<By>,
) {
    if is_buffer {
        if mirror.map_or_else(|| !buffers.contains(index), |m| !m.is_buffer(index)) {
            buffers.insert(index);
            if let Some(mirror) = mirror {
                mirror.set_buffer(index, true);
            }
        }
        queue_buffer_change(changed, index, by);
        return;
    }
    if mirror.map_or_else(|| !buffers.contains(index), |m| !m.is_buffer(index)) {
        return;
    }
    let was = buffers.remove(index);
    if let Some(mirror) = mirror {
        mirror.set_buffer(index, false);
    }
    if was {
        queue_buffer_change(changed, index, None);
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slots of a view heap the title gave back to its pool
/// ([`HostHeap::buffer_slot_freed`]), and those of them that held a buffer
/// view, since the last frame-rate line.
pub(crate) static FREED_SLOTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    let (stride, raw, format) = unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format)
        }
    };
    Some((stride, raw, format.0 as u32))
}

fn stride_from_elements(elements: Option<(u32, bool, u32)>) -> Option<u32> {
    let (stride, raw, format) = elements?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    })
}

fn kind_from_elements(elements: Option<(u32, bool, u32)>) -> u32 {
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match elements {
        Some((0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62)) => VIEW_INTEGER,
        Some((0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64)) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

#[cfg(test)]
fn view_stride(view: &View) -> Option<u32> {
    stride_from_elements(view_elements(view))
}

// t255 layout adapted from lemonteaau's iceboerg00/larp-amd#209 via
// VGLALALA/vodka-rdna 1d86ea3. Keep the original flags and slot tracking:
// a CBV has a discriminator on AMD, but never a raw buffer's element stride.
fn stride_word(stride: Option<u32>, kind: u32, constant: bool, amd: bool) -> u32 {
    match stride {
        Some(bytes) => bytes | kind,
        None if amd && constant => larp_shader::emit::SLOT_STRIDE_CBV,
        None => 0,
    }
}

#[cfg(test)]
fn view_kind(view: &View) -> u32 {
    kind_from_elements(view_elements(view))
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
type RangeInfo = (u64, u64, u64, bool);
static GPU_RANGES: Mutex<Vec<RangeInfo>> = Mutex::new(Vec::new());

/// One registration per HostHeap, even if two devices report the same range.
struct GpuRange(RangeInfo);

impl GpuRange {
    fn register(gpu: u64, size: u32, step: u32, sampler: bool) -> Self {
        let range = (gpu, u64::from(size) * u64::from(step), u64::from(step), sampler);
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push(range);
        Self(range)
    }
}

impl Drop for GpuRange {
    fn drop(&mut self) {
        let mut ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = ranges.iter().position(|r| *r == self.0) {
            ranges.swap_remove(i);
        }
    }
}

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus the lists' slots ([`SINGLES`],
/// [`STAGED`]) fits, and the last slot is the null slot every view index at
/// or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

// vkd3d can accept a larger heap even though replacement shaders still
// require the portable layout (PR #204).
fn probe_large_heap(wine: bool, amd: bool, uncapped: Option<&str>) -> bool {
    !wine && (!amd || uncapped.is_some_and(|v| v.trim() == "1"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // WARP validates against its own translation settings. Opening a
        // gameplay device here would silently switch to hardware limits.
        if crate::shader_cache::offline_warp() {
            return;
        }
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        // The replacement lighting shaders use the portable heap's fixed slots.
        // On Radeon, translating for the larger heap also crashes amdxc64
        // on RT resolves (vodka-rdna 1e96b93). Other drivers keep the probe.
        let probe = probe_large_heap(
            crate::host::on_wine(),
            larp_shader::emit::host_is_amd(),
            std::env::var("LARP_UNCAPPED_VIEWS").ok().as_deref(),
        );
        let views = if probe && fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            "host view heaps: hold {views} views, view indices are clamped to the null slot at the end from the first \
             shader on"
        );
        larp_shader::emit::set_view_heap_limit(views - 1);
        let end = title_end(views);
        tracing::debug!(
            title_slots = end,
            "descriptor tables as lists of view slots: the title's slots end at {end}, a null slot; {SINGLES} single \
             slots and {STAGED} staged views follow"
        );
        larp_shader::emit::set_view_title_limit(end);
    });
}

/// Keep the title clamp and raw heap-view index baked into shaders fixed.
/// Only the split inside this reservation is private to the host. Promoted
/// descriptor bundles need contiguous runs and cannot fall back to staging,
/// while an unstaged view can still be made in a list's own slots.
const LIST_SLOTS: u32 = (1 << 17) + (1 << 18);

/// The dynamic slots of a view heap: promoted bundles, single slots for
/// constants and unstaged views, the views of scratch chunks, the root
/// UAVs' one-view tables and the runs of title memory's copies
/// (`crate::memory`). A list holds the slots it took until its submissions
/// have run, or it is reset or released.
///
/// Keep the long-standing split until peak use in demanding scenes is
/// measured ([`note_singles_peak`]): moving slots from the staged region
/// trades staged views for bundle room. When these run low, bundles are lent
/// what that region has not used (`super::lent`).
const SINGLES: u32 = 1 << 17;

/// The slots of the view heap made first that hold the staged views
/// (`super::stage`), past the single slots.
const STAGED: u32 = LIST_SLOTS - SINGLES;

const _: () = assert!(SINGLES == 131_072 && STAGED == 262_144);

/// The single slots of a view heap the lists take, and where the depth-plane
/// pass's ring ([`crate::host::PlaneRing`], `LARP_PLANE_MAIN_HEAP`) starts
/// among them: with the ring, its [`crate::host::PLANE_RING_SLOTS`] slots
/// are the last of the [`SINGLES`], never handed to a list.
fn singles_for_lists(plane_ring: bool) -> (u32, Option<u32>) {
    if plane_ring {
        let lists = SINGLES - crate::host::PLANE_RING_SLOTS;
        (lists, Some(lists))
    } else {
        (SINGLES, None)
    }
}

/// The most single slots any view heap had taken at once since the start
/// (fixed slots included), for headroom reports.
static SINGLES_PEAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The highest eighth of the single slots already reported in the log.
static SINGLES_PEAK_EIGHTH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The lifetime peak of single slots in use, and the capacity per heap.
#[cfg(any(feature = "diagnostics", test))]
fn singles_peak() -> (u32, u32) {
    (SINGLES_PEAK.load(std::sync::atomic::Ordering::Relaxed), SINGLES)
}

/// A view heap reached a new peak of `used` of its `capacity` single slots.
/// Logs once for each new eighth from half full on, so release logs show
/// the real headroom without a per-frame cost.
#[cold]
fn note_singles_peak(used: u32, capacity: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if SINGLES_PEAK.fetch_max(used, Relaxed) >= used || capacity == 0 {
        return;
    }
    let eighth = (u64::from(used) * 8 / u64::from(capacity)) as u32;
    if eighth >= 4 && SINGLES_PEAK_EIGHTH.fetch_max(eighth, Relaxed) < eighth {
        tracing::info!(
            used,
            capacity,
            staged = STAGED,
            staged_used = super::stage::handed_out(),
            "dynamic descriptor slots: new peak, {}% of the single slots in use",
            u64::from(used) * 100 / u64::from(capacity),
        );
    }
}

/// Where the title's slots end in a host view heap of
/// `size` slots whose last one is null. The slot there is null too, what
/// an index a shader computes into the heap past the title's reads
/// (`larp_shader::emit::set_view_title_limit`); the single slots and
/// the staged views follow it.
pub(super) fn title_end(size: u32) -> u32 {
    size.saturating_sub(2 + LIST_SLOTS)
}

/// Diagnostics: the highest title slot a device call wrote (plus one; 0:
/// none), and the writes at or past the host's title slots.
#[cfg(feature = "diagnostics")]
pub(crate) static DEVICE_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The most samplers a host sampler heap takes, and what shaders clamp a
/// computed sampler index to.
const SAMPLERS: u32 = 2048;

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // (A view heap's memory is in no pool of the account: the
            // system's figures around its making say what it takes.)
            if !sampler {
                host.log_video_memory(&format!("right before a view heap of {count} is made"));
            }
            // SAFETY: plain heap creation.
            let heap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            if !sampler {
                host.log_video_memory("right after that view heap is made");
            }
            heap
        };
        // A view heap: a null slot, the single slots and the staged views
        // past the title's.
        let extra = if sampler { 0 } else { 1 + SINGLES + STAGED };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the lists' ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            larp_shader::emit::view_heap_limit()
        };
        let (heap, count, size) = if sampler {
            // A sampler heap of the most a host takes, whatever the title's
            // count: shaders that pick a sampler by an index they compute
            // clamp it to 2,047 (`larp_shader::emit::Shader::heap_handle`),
            // and an index past a smaller heap read what the host had after
            // it. Under vkd3d-proton that stopped the card (an MMU fault in
            // the draw of PS_DecorationBlend, whose title heap has 128
            // samplers; its breadcrumbs named the draw). The slots past the
            // title's hold a plain sampler.
            let size = count.max(SAMPLERS);
            match make(size) {
                Ok(heap) => (heap, count, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            // The title's slots end where the translator was told.
            let end = title_end(size);
            if count > end {
                tracing::warn!(count, end, "host view heap: title slots past {end} read a null slot");
            }
            let fitted = count.min(end);
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "host view heap: not made");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        // Bundle allocation assumes that a published view heap can copy every
        // slot. Refuse it before registration if we cannot provide legal sources.
        let shadow = ViewShadow::for_heap(sampler, step, || {
            // SAFETY: same type and size as the visible heap, CPU-only.
            unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: size,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
            }
        })
        .inspect_err(|e| tracing::warn!(error = %e, size, "host view heap: CPU shadow unavailable"))
        .ok()?;
        crate::hostmem::descriptor_heap(&host.device, &heap);
        tracing::debug!(count, sampler, "host descriptor heap: made");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let table = |what: &'static str| {
            (!sampler)
                .then(|| {
                    let bytes = u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4;
                    // Read by shaders, only written by the CPU: in the card's
                    // memory, as the lists' scratch memory.
                    let made = host.card_mapped_buffer(crate::hostmem::Pool::Bind, bytes);
                    let (buffer, data) = match made {
                        Some(made) => made,
                        None => host.upload_buffer(crate::hostmem::Pool::Bind, bytes)?,
                    };
                    // SAFETY: the buffer's whole mapping; a live buffer.
                    let gpu = unsafe {
                        std::ptr::write_bytes(data, 0, bytes as usize);
                        buffer.GetGPUVirtualAddress()
                    };
                    crate::host::name(&buffer, || what.to_owned());
                    Some((buffer, gpu, data as usize))
                })
                .flatten()
        };
        let raw_strides = table("element strides by view heap slot");
        let mirror = (!sampler).then(|| {
            let words = if raw_strides.is_some() {
                count.min(larp_shader::emit::SLOT_STRIDES_COUNT) as usize
            } else {
                0
            };
            crate::renderopt::Mirror::new(words, count as usize)
        }).flatten();
        let strides = raw_strides.map(|(buffer, gpu, data)| {
            // `Mirror` owns the stride shadow array when `LARP_OPT_VIEW_MIRROR`
            // is enabled; otherwise `Strides::held` owns it so unchanged WC
            // stores are still elided with zero duplicate allocation.
            let held_len = if mirror.is_some() {
                0
            } else {
                count.min(larp_shader::emit::SLOT_STRIDES_COUNT) as usize
            };
            (gpu, Strides::with_len(buffer, data as *mut u32, held_len))
        });
        let shifts = table("raw view shifts by view heap slot")
            .map(|(buffer, gpu, data)| (gpu, std::sync::Arc::new(Shifts::new(buffer, data as *mut u32))));
        // A view heap: [0, count) the title's, `title_null` null, the single
        // slots (the depth-plane pass's ring last), the staged views, null to
        // the end.
        let (dynamic, dynamic_base, ring_at) = if sampler {
            (0, count, None)
        } else {
            let end = if null == 0 { count } else { title_end(size) };
            let (dynamic, ring) = singles_for_lists(crate::perf_flags::plane_main_heap());
            (dynamic, end + 1, ring)
        };
        let plane_ring = ring_at.map(|at| {
            let first = dynamic_base + at;
            crate::host::PlaneRing::new(
                heap.clone(),
                cpu + first as usize * step as usize,
                gpu + u64::from(first) * u64::from(step),
                step,
            )
        });
        let sampler_hold = (sampler && crate::perf_flags::plane_main_heap())
            .then(|| crate::host::SamplerHeapHold::new(heap.clone()));
        let live_sampler = sampler.then(|| crate::sampler::note_heap(&heap)).flatten();
        #[cfg(feature = "diagnostics")]
        let slots_end = if sampler { count } else { dynamic_base + SINGLES + STAGED };
        // `kept` covers title slots, `title_null`, and dynamic `SINGLES`; the
        // `STAGED` region holds its own resources in `super::stage::Staged`
        // and never touches `HostHeap::kept`.
        let kept_len = if sampler { count } else { dynamic_base + SINGLES };
        // The dynamic slots that are never handed out.
        let fixed = if cfg!(feature = "diagnostics") && larp_shader::emit::loop_report() { 2 } else { 1 };
        let fast_pool = (!sampler && dynamic != 0 && v2_fast::env_enabled()).then(|| {
            let pool = v2_fast::AtomicSlotPool::new(dynamic);
            assert!(pool.reserve(fixed + super::lent::held_back(dynamic)));
            pool
        });
        let h = HostHeap {
            _range: None,
            heap,
            cpu,
            shadow,
            gpu,
            step,
            count,
            dynamic,
            dynamic_base,
            sampler,
            amd: larp_shader::emit::host_is_amd(),
            heap_view: Default::default(),
            made: crate::renderopt::Made::new(count as usize),
            made_ready: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            mirror,
            sampler_made: (0..if sampler { count } else { 0 })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            null_kind: Box::default(),
            slot_null_kind: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU8::new(NULL_KIND_OTHER))
                .collect(),
            paging_id: {
                static NEXT_HEAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT_HEAP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            kept: (0..kept_len).map(|_| Mutex::new(None)).collect(),
            kept_title: AtomicSlotSet::new(if sampler { 0 } else { count }),
            // (A view heap's first dynamic slot is the heap view's for good:
            // `HostHeap::heap_view`; with the loop report its second is
            // the report's, `crate::loopreport`.)
            next: Mutex::new(DynamicSlots::new(if fast_pool.is_some() { 0 } else { dynamic }, fixed)),
            kept_dynamic: (0..if fast_pool.is_none() { (dynamic as usize).div_ceil(64) } else { 0 })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            lent: fast_pool.as_ref().and_then(|_| super::lent::Lent::new(dynamic)),
            fast_pool,
            strides,
            shifts,
            buffers: AtomicSlotSet::new(if sampler { 0 } else { count }),
            changed: AtomicChangeSet::new(if sampler { 0 } else { count }),
            #[cfg(feature = "diagnostics")]
            null_why: (0..if sampler { 0 } else { slots_end })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
            plane_ring,
            sampler_hold,
            _live_sampler: live_sampler,
            ready_slots: (!sampler && crate::perf_flags::ended_view_sweep()).then(ReadySlots::new),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Initialize every
        // view slot and only the title slots of a sampler heap, preserving
        // the linear fallbacks in count..size.
        let mut h = h;
        if h.mirror.is_some() {
            h.null_kind = (0..count).map(|_| std::sync::atomic::AtomicU8::new(NULL_KIND_OTHER)).collect();
        }
        let started = std::time::Instant::now();
        initialize_slots(
            sampler,
            count,
            size,
            // SAFETY: a live sampler heap, indices in count..size.
            |i, desc| unsafe { host.device.CreateSampler(desc, h.cpu(i)) },
            |total| h.fill_null(kind, total),
        )
        .inspect_err(|e| tracing::warn!(error = %e, "host descriptor heap: its slots not made null"))
        .ok()?;
        // A failed null-fill allocation must be retried like a failed visible
        // heap. Register only complete heaps, including the staging region.
        h._range = Some(GpuRange::register(gpu, size, step, sampler));
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap: its slots made null");
        if let Some(shadow) = &h.shadow {
            let shifts = h.shifts.as_ref().map(|s| s.1.clone());
            super::stage::use_region(&h.heap, h.cpu, h.step, dynamic_base + SINGLES, STAGED, shifts, shadow);
            #[cfg(feature = "diagnostics")]
            crate::shows::heap(h.cpu, h.step, [dynamic_base, dynamic_base + SINGLES, slots_end]);
            #[cfg(feature = "diagnostics")]
            crate::loopreport::show(&h, dynamic_base);
        }
        if let Some(ring) = &h.plane_ring {
            crate::host::note_plane_ring(ring);
        }
        if let Some(hold) = &h.sampler_hold {
            crate::host::note_sampler_heap(hold);
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        let block_size = null_fill_block_size(total);
        if block_size == 0 {
            return Ok(());
        }
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: block_size,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < block_size {
                let n = filled.min(block_size - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            copy_null_blocks(
                total,
                block_size,
                self.shadow.as_ref(),
                |i, n| host.device.CopyDescriptorsSimple(n, self.cpu(i), start, kind),
                |shadow, i, n| host.device.CopyDescriptorsSimple(n, shadow.at(i), start, kind),
            );
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

fn initialize_slots(
    sampler: bool,
    count: u32,
    size: u32,
    mut write_sampler: impl FnMut(u32, &D3D12_SAMPLER_DESC),
    fill_null: impl FnOnce(u32) -> windows::core::Result<()>,
) -> windows::core::Result<()> {
    if sampler {
        let desc = fallback_sampler();
        for i in count..size {
            write_sampler(i, &desc);
        }
        fill_null(count)
    } else {
        fill_null(size)
    }
}

fn copy_null_blocks<S>(
    total: u32,
    block_size: u32,
    shadow: Option<&S>,
    mut copy_visible: impl FnMut(u32, u32),
    mut copy_shadow: impl FnMut(&S, u32, u32),
) {
    debug_assert!(block_size > 0);
    let mut done = 0;
    while done < total {
        let n = block_size.min(total - done);
        copy_visible(done, n);
        if let Some(shadow) = shadow {
            copy_shadow(shadow, done, n);
        }
        done += n;
    }
}

fn null_fill_block_size(total: u32) -> u32 {
    total.min(1 << 16)
}

/// Linear clamp for computed indices past the title's sampler slots.
fn fallback_sampler() -> D3D12_SAMPLER_DESC {
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = point_sampler();
    // SAFETY: a slot of a sampler heap of ours.
    crate::sampler::clear_slot(at, || unsafe { host.device.CreateSampler(&desc, at) });
}

fn point_sampler() -> D3D12_SAMPLER_DESC {
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    }
}

/// Diagnostics: what recording a draw's table entries costs, per frame
/// ([`drawstat::line`]). Counted on the recording thread with no shared
/// write (a thread's counts join the totals every 256 binds,
/// [`drawstat::flush`]: a list's tables are given back on another thread);
/// times are processor ticks, two reads a span, so that the counting does
/// not show in the frame time.
#[cfg(feature = "diagnostics")]
pub(crate) mod drawstat {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Binds of a stage's tables (one per stage of a draw or dispatch),
    /// and ticks in them.
    pub(crate) const TABLES: usize = 0;
    pub(crate) const TABLES_T: usize = 1;
    /// Entries looked at in the title's own slots (`HostHeap::mirror` for
    /// a draw), those made anew, buffer views among them, ticks making.
    pub(crate) const LOOKED: usize = 2;
    pub(crate) const MADE: usize = 3;
    pub(crate) const MADE_BUFFERS: usize = 4;
    pub(crate) const MADE_T: usize = 5;
    /// Times the heap's lock was held by another thread, ticks blocked.
    pub(crate) const LOCK_WAITS: usize = 6;
    pub(crate) const LOCK_T: usize = 7;
    /// Asks that a view's memory be readable (`crate::draw`, `readable`),
    /// ticks.
    pub(crate) const READABLE: usize = 8;
    pub(crate) const READABLE_T: usize = 9;
    /// The asks by what they found: a buffer view of a copy whose card
    /// buffer is the layer's (its copy held, nothing else), a buffer view
    /// with a refresh step recorded, a buffer view with no host copy, a
    /// texture view, an unordered texture view, none of these (14 unused).
    pub(crate) const BUFFER_OWNED: usize = 10;
    pub(crate) const BUFFER_REFRESH: usize = 11;
    pub(crate) const BUFFER_NONE: usize = 12;
    pub(crate) const TEXTURE: usize = 13;
    pub(crate) const TEXTURE_UNORDERED: usize = 15;
    pub(crate) const OTHER: usize = 16;
    /// Finds made for root shader resource views (with [`FINDS`]).
    pub(crate) const FIND_ROOT_SRV: usize = 17;
    /// Dynamic slots taken by the one-view tables of root UAVs.
    pub(crate) const SLOTS_ROOT_UAVS: usize = 18;
    /// Stage binds through lists (`crate::draw`, `table_lists`) and their
    /// ticks; binds of stages that name table entries and read none through
    /// lists; binds dropped (a table nothing described, no scratch memory,
    /// no single slot).
    pub(crate) const LIST_BINDS: usize = 19;
    pub(crate) const LIST_T: usize = 20;
    pub(crate) const LIST_NONE: usize = 21;
    pub(crate) const LIST_DROPPED: usize = 22;
    /// View tables bound at those binds.
    pub(crate) const LIST_TABLES: usize = 23;
    /// Entries built or walked again: a staged view's slot, a constant
    /// view's place, another single slot, the null slot; and the staged
    /// views of a view heap without the staged region (made at a single
    /// slot).
    pub(crate) const LIST_STAGED: usize = 24;
    pub(crate) const LIST_CONSTANT: usize = 25;
    pub(crate) const LIST_SINGLE: usize = 26;
    pub(crate) const LIST_NULL: usize = 27;
    pub(crate) const LIST_ELSEWHERE: usize = 28;
    /// Single slots taken.
    pub(crate) const LIST_SINGLES: usize = 29;
    /// Host copies the bind path asked for by address (`crate::draw`'s
    /// `Asker`): finds made, [`FIND_KINDS`] kinds from
    /// here (a vertex buffer, an index buffer, a root constant view, a root
    /// view's bias, a table's constant view, indirect arguments or count, a
    /// table's buffer view resolved again: one or two finds; a buffer view
    /// staged: its making's find).
    pub(crate) const FINDS: usize = 30;
    pub(crate) const FIND_KINDS: usize = 8;
    /// Answers taken from a staged view's resolved copy, and from a draw
    /// state's memo, in place of a find; and asks for bytes of the fed
    /// heap, answered with its one copy ([`RESOLVED_FED`]).
    pub(crate) const RESOLVED_STAGED: usize = 38;
    pub(crate) const RESOLVED_MEMO: usize = 39;
    /// The check: those answers compared with a find,
    /// and those different: with no change told since the answer's stamp
    /// that could account for it (a staged view's: none met its range; a
    /// memo's: none at all), and after one.
    pub(crate) const CHECK_COMPARED: usize = 40;
    pub(crate) const CHECK_DIFFERENT: usize = 41;
    pub(crate) const CHECK_DIFFERENT_TOLD: usize = 42;
    /// Texture reads (`crate::draw`'s `readable`) whose host side was found
    /// (asked once, or kept by their staged view); the check:
    /// staged views' kept textures (`super::TextureUse`) compared with what
    /// a use finds now, and those different; draws whose targets were noted
    /// as used, and those that skipped the note (the list's last uses
    /// unchanged); the check: textures of skipped notes
    /// looked up in the list's last uses, and those last used otherwise.
    /// Asks of `readable` answered by a staged view's kept texture, of any
    /// kind ([`TEXTURE_KEPT`]).
    pub(crate) const TEXTURE_RESOLVED: usize = 43;
    pub(crate) const TEXTURE_CHECK_COMPARED: usize = 44;
    pub(crate) const TEXTURE_CHECK_DIFFERENT: usize = 45;
    pub(crate) const TARGETS_NOTED: usize = 46;
    pub(crate) const TARGETS_SKIPPED: usize = 47;
    pub(crate) const TARGETS_COMPARED: usize = 48;
    pub(crate) const TARGETS_DIFFERENT: usize = 49;
    /// Views at a bind (`crate::draw`'s `list_entry`, `Seen`; 50 to 52
    /// unused): refresh steps asked by `readable`; host copies held by a
    /// list (`HostList::hold_copy`,
    /// every asker), first and again; the check: entries
    /// named with no more work checked, and those whose refresh, copy hold
    /// or open-lock note the list does not have.
    pub(crate) const REFRESHES: usize = 53;
    pub(crate) const COPIES_HELD: usize = 54;
    pub(crate) const COPIES_HELD_AGAIN: usize = 55;
    pub(crate) const REPEAT_COMPARED: usize = 56;
    pub(crate) const REPEAT_DIFFERENT: usize = 57;
    /// Staged entries by `crate::draw`'s `Sight`: answered by the kept
    /// views' table, by a carried slot, by the fallback, made now; first
    /// and later sights in a list.
    pub(crate) const SIGHTS: usize = 58;
    /// Tables' constant views (`crate::draw`'s `table_constants`): of those
    /// read in the heap view by offset, the ones not on 256 bytes; those in
    /// the fed heap that the heap view does not show (or off 16 bytes) and
    /// that are not bound in its card buffer; filled into
    /// the list's scratch memory at submission; raw views made at a single
    /// slot (every one not read in the heap view).
    pub(crate) const CONSTANTS_OFF_256: usize = 64;
    pub(crate) const CONSTANTS_NOT_VIEWED: usize = 65;
    pub(crate) const CONSTANTS_FILLED: usize = 66;
    pub(crate) const CONSTANTS_MADE: usize = 67;
    /// Tables' entries built whose record and the kind the layout names them
    /// as do not agree on constants: named as constants with another view's
    /// record (the stage reads that view's slot as a raw view of constants);
    /// a constant view's record in the heap view named as another kind (the
    /// stage reads the null slot).
    pub(crate) const CONSTANTS_OTHER_RECORD: usize = 68;
    pub(crate) const CONSTANTS_OTHER_KIND: usize = 69;
    /// Tables' constant views with no address or no bytes (the title's
    /// null constant view), read through a raw view that reads zeros.
    pub(crate) const CONSTANTS_NULL: usize = 70;
    /// `crate::draw`'s `readable` asked for a buffer view of a copy whose
    /// card buffer is the layer's (a table's entry once per list and view,
    /// standing while the list does; an unordered view whose writes are
    /// declared, and a view outside a list, at every use): with the list's
    /// hold of the copy new, and held already; of them, reads of a buffer
    /// object's copy (a table's entry asked again after a write lock on an
    /// object opens). Unordered views through a copy whose shader writes do
    /// not stay (asked at every use), of any copy.
    pub(crate) const OWNED_FIRST: usize = 71;
    pub(crate) const OWNED_AGAIN: usize = 72;
    pub(crate) const OWNED_OBJECT: usize = 73;
    pub(crate) const UNORDERED_DECLARED: usize = 74;
    pub(crate) const RESOLVED_FED: usize = 75;
    pub(crate) const TEXTURE_KEPT: usize = 76;
    const N: usize = 77;

    static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    /// The fewest dynamic slots free after some were taken (`u64::MAX`:
    /// none taken), since the last report.
    static FEWEST_FREE: AtomicU64 = AtomicU64::new(u64::MAX);
    thread_local! {
        static LOCAL: [Cell<u64>; N] = const { [const { Cell::new(0) }; N] };
    }
    /// A moment to measure ticks against.
    static BASE: std::sync::OnceLock<(std::time::Instant, u64)> = std::sync::OnceLock::new();

    /// The processor's tick count.
    pub(crate) fn ticks() -> u64 {
        // SAFETY: reads the time stamp counter.
        #[allow(unused_unsafe)]
        unsafe {
            core::arch::x86_64::_rdtsc()
        }
    }

    pub(crate) fn add(what: usize, n: u64) {
        LOCAL.with(|l| l[what].set(l[what].get() + n));
    }

    /// `free` dynamic slots are left after some were taken.
    pub(crate) fn free_left(free: u32) {
        FEWEST_FREE.fetch_min(u64::from(free), Relaxed);
    }

    /// A span of the thread's time: counted once and its ticks added when
    /// dropped.
    pub(crate) struct Span(usize, usize, u64);

    pub(crate) fn span(count: usize, time: usize) -> Span {
        Span(count, time, ticks())
    }

    impl Drop for Span {
        fn drop(&mut self) {
            let t = ticks().wrapping_sub(self.2);
            add(self.0, 1);
            add(self.1, t);
            if self.0 == TABLES && LOCAL.with(|l| l[TABLES].get()) >= 256 {
                flush();
            }
        }
    }

    /// The thread's counts into the totals.
    fn flush() {
        BASE.get_or_init(|| (std::time::Instant::now(), ticks()));
        LOCAL.with(|l| {
            for (cell, total) in l.iter().zip(&TOTAL) {
                let n = cell.replace(0);
                if n != 0 {
                    total.fetch_add(n, Relaxed);
                }
            }
        });
    }

    /// The lines, per frame.
    pub(crate) fn line(frames: f64) {
        let v: Vec<f64> = TOTAL.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
        // Milliseconds per tick, from the ticks since the first flush.
        let per_tick = BASE.get().map_or(0.0, |(at, t)| {
            let ticks = ticks().wrapping_sub(*t).max(1) as f64;
            at.elapsed().as_secs_f64() * 1e3 / ticks
        });
        let ms = |i: usize| v[i] * per_tick;
        tracing::debug!(
            "  views for draws per frame, all recording threads: {:.0} binds' tables {:.1} ms; {:.0} entries looked at in the title's slots, {:.0} of them made anew ({:.0} buffer views, {:.1} ms), {:.0} waits for the heap's lock {:.1} ms; {:.0} asks that a view's memory be readable {:.1} ms: buffer views of memory the layer owns {:.0}, with a refresh step {:.0}, with no host copy {:.0}, texture views {:.0}, unordered texture views {:.0}, others {:.0}",
            v[TABLES],
            ms(TABLES_T),
            v[LOOKED],
            v[MADE],
            v[MADE_BUFFERS],
            ms(MADE_T),
            v[LOCK_WAITS],
            ms(LOCK_T),
            v[READABLE],
            ms(READABLE_T),
            v[BUFFER_OWNED],
            v[BUFFER_REFRESH],
            v[BUFFER_NONE],
            v[TEXTURE],
            v[TEXTURE_UNORDERED],
            v[OTHER],
        );
        tracing::debug!(
            "  texture reads on the bind path per frame: {:.0} with their host side found; {:.0} asks answered by a \
             staged view's kept texture; check: {:.0} kept textures \
             compared with what a use finds now, {:.1} different; targets noted as used at {:.0} draws, not at {:.0} \
             (their list's last uses unchanged); check: {:.0} compared, {:.1} different",
            v[TEXTURE_RESOLVED],
            v[TEXTURE_KEPT],
            v[TEXTURE_CHECK_COMPARED],
            v[TEXTURE_CHECK_DIFFERENT],
            v[TARGETS_NOTED],
            v[TARGETS_SKIPPED],
            v[TARGETS_COMPARED],
            v[TARGETS_DIFFERENT],
        );
        let fewest = match FEWEST_FREE.swap(u64::MAX, Relaxed) {
            u64::MAX => "none were taken".to_owned(),
            free => format!("the fewest free were {free}"),
        };
        let (peak, singles) = super::singles_peak();
        tracing::debug!(
            "  dynamic slots taken per frame: {:.0} by the one-view tables of root UAVs; since the last report {fewest}; \
             most in use since the start {peak} of {singles}",
            v[SLOTS_ROOT_UAVS],
        );
        tracing::debug!(
            "  descriptor tables as lists of view slots per frame: {:.0} stage binds through lists {:.1} ms, {:.0} binds of \
             stages that name table entries and read none through lists, {:.0} binds dropped (a table nothing described, \
             no scratch memory or single slot); {:.0} view tables bound at them; entries built or walked again: {:.0} \
             staged views, {:.0} constant views, {:.0} other single slots, {:.0} null ({:.0} staged views of a view heap \
             without the staged region); {:.0} single slots taken",
            v[LIST_BINDS],
            ms(LIST_T),
            v[LIST_NONE],
            v[LIST_DROPPED],
            v[LIST_TABLES],
            v[LIST_STAGED],
            v[LIST_CONSTANT],
            v[LIST_SINGLE],
            v[LIST_NULL],
            v[LIST_ELSEWHERE],
            v[LIST_SINGLES],
        );
        crate::tablefill::line(frames);
        tracing::debug!(
            "  tables' constant views per frame: {:.0} entries built or walked again; {:.0} with no address or no bytes, read as zeros; \
             {:.0} read by a raw view made at a single slot ({:.0} of them filled into scratch memory at submission, the \
             rest read in a copy on the card), the others in the heap view by offset, {:.0} of those not on 256 bytes; \
             {:.0} in the fed heap that the heap view does not show or off 16 bytes; entries named as constants with \
             another view's record {:.1}, constant views in the heap view named as another kind {:.1}",
            v[LIST_CONSTANT],
            v[CONSTANTS_NULL],
            v[CONSTANTS_MADE],
            v[CONSTANTS_FILLED],
            v[CONSTANTS_OFF_256],
            v[CONSTANTS_NOT_VIEWED],
            v[CONSTANTS_OTHER_RECORD],
            v[CONSTANTS_OTHER_KIND],
        );
        let finds = &v[FINDS..FINDS + FIND_KINDS];
        tracing::debug!(
            "  host copies by address on the bind path per frame: {:.0} answered by a staged view's resolved copy, {:.0} by \
             a draw state's memo, {:.0} by the fed heap's one copy; {:.0} asked of the copies' table (vertex buffers {:.0}, index \
             buffers {:.0}, root constant views {:.0}, root shader resource views {:.0}, root view biases {:.0}, tables' \
             constant views {:.0}, indirect \
             arguments and counts {:.0}, tables' buffer views resolved again {:.0} and buffer views staged {:.0}, one to \
             three finds each); check: {:.0} compared, {:.1} different with no change told \
             since the answer's stamp that meets it, {:.1} different after such a change",
            v[RESOLVED_STAGED],
            v[RESOLVED_MEMO],
            v[RESOLVED_FED],
            finds.iter().sum::<f64>() + v[FIND_ROOT_SRV],
            finds[0],
            finds[1],
            finds[2],
            v[FIND_ROOT_SRV],
            finds[3],
            finds[4],
            finds[5],
            finds[6],
            finds[7],
            v[CHECK_COMPARED],
            v[CHECK_DIFFERENT],
            v[CHECK_DIFFERENT_TOLD],
        );
        let sights = &v[SIGHTS..SIGHTS + 6];
        tracing::debug!(
            "  views at a bind per frame (staged entries of tables' lists): {:.0} answered by the kept views' table, {:.0} \
             by the slot their record carried, {:.0} by the fallback (the thread's views of per-frame memory made at a \
             bind, views of placed memory kept by address), {:.0} made now; {:.0} first sights in their list, {:.0} \
             repeat sights; refresh steps asked {:.0} (asked again after the list's refreshes are emptied); asks for a \
             buffer view of \
             memory the layer owns (a table's entry once per list and view) {:.0} with the list's hold of their copy \
             new, {:.0} with it held already, {:.0} of them reads of a buffer object's copy (a table's entry again \
             after a write lock on an object opens); {:.0} unordered views through a copy whose writes do not stay \
             (asked at every use); host copies held by lists (every asker) {:.0} first, \
             {:.0} again; check: {:.0} entries named with no more work compared, {:.1} \
             whose refresh, copy hold or open-lock note the list did not have",
            sights[0],
            sights[1],
            sights[2],
            sights[3],
            sights[4],
            sights[5],
            v[REFRESHES],
            v[OWNED_FIRST],
            v[OWNED_AGAIN],
            v[OWNED_OBJECT],
            v[UNORDERED_DECLARED],
            v[COPIES_HELD],
            v[COPIES_HELD_AGAIN],
            v[REPEAT_COMPARED],
            v[REPEAT_DIFFERENT],
        );
        let [highest, past] = super::DEVICE_WRITES.each_ref().map(|c| c.load(Relaxed));
        tracing::debug!(
            "  title slots device calls wrote, since the start: the highest {} (the host's title slots end at {}), {past} writes at or past that end",
            highest.saturating_sub(1),
            larp_shader::emit::view_title_limit(),
        );
    }
}

/// Bitmask with bits `[lo, hi)` set (`0 <= lo < hi <= 64`).
#[inline]
fn word_mask(lo: usize, hi: usize) -> u64 {
    let width = hi - lo;
    let bits = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
    bits << lo
}

/// Packed bitset allocator for dynamic descriptor slots (`1` = taken, `0` = free).
/// The 16 KiB bitmap (131,072 slots), its summary of full words, free
/// count, peak and failed-run cache change under one lock.
struct DynamicSlots {
    next: u32,
    len: u32,
    free: u32,
    /// The most slots taken at once (fixed slots included).
    peak: u32,
    /// Shortest failed search since a release could have made a run that
    /// long. Until then free runs can only shrink, so avoid repeating a
    /// full bitmap scan. A release lifts it only when the free run it
    /// joins is at least this long ([`DynamicSlots::clear_range_count`]).
    too_long: u32,
    words: Box<[u64]>,
    /// A bit per word of `words`, set while that word is full (all 64
    /// slots taken; the padding past `len` counts as taken): 32 words for
    /// 131,072 slots, so a search passes a full stretch 64 words at a time.
    full: Box<[u64]>,
}

impl DynamicSlots {
    fn new(len: u32, fixed: u32) -> Self {
        let mut words = vec![0u64; (len as usize).div_ceil(64)].into_boxed_slice();
        let rem = (len as usize) % 64;
        if rem != 0
            && let Some(last) = words.last_mut()
        {
            *last |= !0u64 << rem;
        }
        let full = vec![0u64; words.len().div_ceil(64)].into_boxed_slice();
        let fixed = fixed.min(len);
        let mut slots = Self {
            next: 0,
            len,
            free: len - fixed,
            peak: fixed,
            too_long: u32::MAX,
            words,
            full,
        };
        for w in 0..slots.words.len() {
            slots.note_word(w);
        }
        if fixed > 0 {
            slots.set_range(0, fixed as usize);
            slots.next = if fixed == len { 0 } else { fixed };
        }
        slots
    }

    /// Keeps word `w`'s bit of the summary ([`DynamicSlots::full`]).
    #[inline]
    fn note_word(&mut self, w: usize) {
        let bit = 1u64 << (w % 64);
        if self.words[w] == u64::MAX {
            self.full[w / 64] |= bit;
        } else {
            self.full[w / 64] &= !bit;
        }
    }

    /// The first word in `from..to` with a free slot, by the summary.
    #[inline]
    fn open_word(&self, from: usize, to: usize) -> Option<usize> {
        let mut w = from;
        while w < to {
            let open = !self.full[w / 64] & (!0u64 << (w % 64));
            if open != 0 {
                let found = (w / 64) * 64 + open.trailing_zeros() as usize;
                return (found < to).then_some(found);
            }
            w = (w / 64 + 1) * 64;
        }
        None
    }

    /// `preferred` slots if a batch that size can be had ([`batch_size`]),
    /// else `n`: one pass over the bitmap finds both.
    fn take_batch(&mut self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        let batch = batch_size(n, preferred, self.free, self.len);
        if batch > n && n == 0 {
            return self.take(batch as usize).map(|first| (first as u32, batch));
        }
        if batch > n && batch <= self.free && batch < self.too_long {
            let (want, min) = self.find_runs(batch as usize, n as usize);
            if let Some(first) = want {
                self.take_at(first, batch as usize);
                return Some((first as u32, batch));
            }
            // No run of `batch` anywhere: the cache says so until a
            // release joins one. The search for `batch` passed every run
            // of `n` on its way, so it is not searched for again.
            self.too_long = batch;
            return match min {
                Some(first) => {
                    self.take_at(first, n as usize);
                    Some((first as u32, n))
                }
                None => {
                    self.too_long = n;
                    None
                }
            };
        }
        self.take(n as usize).map(|first| (first as u32, n))
    }

    fn take(&mut self, n: usize) -> Option<usize> {
        if n == 0 || n > self.free as usize || n >= self.too_long as usize {
            return None;
        }
        let Some(first) = self.find_and_take(n) else {
            self.too_long = n as u32;
            return None;
        };
        self.free -= n as u32;
        Some(first)
    }

    /// Takes the `n` free slots from `first` (found by [`find_runs`]).
    ///
    /// [`find_runs`]: DynamicSlots::find_runs
    fn take_at(&mut self, first: usize, n: usize) {
        self.set_range(first, n);
        self.next = ((first + n) % self.len as usize) as u32;
        self.free -= n as u32;
    }

    fn find_and_take(&mut self, n: usize) -> Option<usize> {
        if n == 1 {
            return self.take_one();
        }
        let first = self.find_runs(n, n).0?;
        self.set_range(first, n);
        self.next = ((first + n) % self.len as usize) as u32;
        Some(first)
    }

    /// The first free run of `want` slots from `next` round to it, and the
    /// first of `min` (no more than `want`), each where a search for it
    /// alone would find it. A run never lies across the end of the slots.
    fn find_runs(&self, want: usize, min: usize) -> (Option<usize>, Option<usize>) {
        let next = self.next as usize;
        let len = self.len as usize;
        let (found, first_min) = self.find_runs_in(next, len, want, min);
        if found.is_some() {
            return (found, first_min);
        }
        // The second search reaches `want - 1` past `next`: a run that lies
        // across `next` starts before it and is missed by the first.
        let (found, second_min) = self.find_runs_in(0, (next + want - 1).min(len), want, min);
        // A search for `min` alone would end `min - 1` past `next`.
        let min_end = (next + min - 1).min(len);
        (found, first_min.or(second_min.filter(|&at| at + min <= min_end)))
    }

    /// One free run of `n` slots in `start..end`: its first slot.
    #[cfg(test)]
    fn find_run_in(&self, start: usize, end: usize, n: usize) -> Option<usize> {
        self.find_runs_in(start, end, n, n).0
    }

    /// The first free run of `want` slots in `start..end`, and the first of
    /// `min` (`min <= want`) found on the way to it (or to the end).
    fn find_runs_in(&self, start: usize, end: usize, want: usize, min: usize) -> (Option<usize>, Option<usize>) {
        debug_assert!(min <= want && min > 0);
        if end.saturating_sub(start) < min {
            return (None, None);
        }
        let mut first_min = None;
        let mut run = 0usize;
        let mut pos = start;
        let end_word = end.div_ceil(64);
        // `free` more free slots at `pos`, after `run` of them: the wanted
        // run's first slot if it is had.
        let grow = |first_min: &mut Option<usize>, run: &mut usize, pos: &mut usize, free: usize| -> Option<usize> {
            if first_min.is_none() && *run + free >= min {
                *first_min = Some(*pos - *run);
            }
            if *run + free >= want {
                return Some(*pos - *run);
            }
            *run += free;
            *pos += free;
            None
        };
        while pos < end {
            let w = pos / 64;
            let b = pos % 64;
            let word = self.words[w];
            if word == u64::MAX {
                // A full stretch: on to the next word with a free slot.
                run = 0;
                pos = self.open_word(w + 1, end_word).map_or(end, |open| open * 64);
                continue;
            }
            if b == 0 && word == 0 {
                let avail = (end - pos).min(64);
                if let Some(at) = grow(&mut first_min, &mut run, &mut pos, avail) {
                    return (Some(at), first_min);
                }
                continue;
            }
            let limit = (end - w * 64).min(64);
            let mut rem = limit - b;
            let mut bits = word >> b;
            while rem > 0 {
                if bits & 1 != 0 {
                    let taken = (bits.trailing_ones() as usize).min(rem);
                    run = 0;
                    pos += taken;
                    rem -= taken;
                    bits = if taken >= 64 { 0 } else { bits >> taken };
                } else {
                    let free = (bits.trailing_zeros() as usize).min(rem);
                    if let Some(at) = grow(&mut first_min, &mut run, &mut pos, free) {
                        return (Some(at), first_min);
                    }
                    rem -= free;
                    bits = if free >= 64 { 0 } else { bits >> free };
                }
            }
        }
        (None, first_min)
    }

    fn take_one(&mut self) -> Option<usize> {
        let len = self.len as usize;
        if len == 0 {
            return None;
        }
        let start = self.next as usize;
        let start_w = start / 64;
        let start_b = start % 64;
        let words = self.words.len();
        let head = (!self.words[start_w]) & (!0u64 << start_b);
        let first_free = |w: usize| w * 64 + (!self.words[w]).trailing_zeros() as usize;
        let idx = if head != 0 {
            start_w * 64 + head.trailing_zeros() as usize
        } else if let Some(w) = self.open_word(start_w + 1, words) {
            first_free(w)
        } else if let Some(w) = self.open_word(0, start_w) {
            first_free(w)
        } else if start_b > 0 {
            let tail = (!self.words[start_w]) & ((1u64 << start_b) - 1);
            if tail == 0 {
                return None;
            }
            start_w * 64 + tail.trailing_zeros() as usize
        } else {
            return None;
        };
        self.words[idx / 64] |= 1u64 << (idx % 64);
        self.note_word(idx / 64);
        self.next = if idx + 1 == len { 0 } else { (idx + 1) as u32 };
        Some(idx)
    }

    fn set_range(&mut self, start: usize, len: usize) {
        let mut pos = start;
        let end = start + len;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            self.words[w] |= word_mask(lo, hi);
            self.note_word(w);
            pos = w * 64 + hi;
        }
    }

    /// Clears all of `start..end` (the tests' release): how many were taken.
    #[cfg(test)]
    fn clear_range_count(&mut self, start: usize, end: usize) -> u32 {
        let mut given = 0u32;
        let mut pos = start;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            let mask = word_mask(lo, hi);
            let prev = self.words[w];
            given += (prev & mask).count_ones();
            self.words[w] = prev & !mask;
            self.note_word(w);
            pos = w * 64 + hi;
        }
        if given > 0 {
            self.free += given;
            self.lift_too_long(start, end);
        }
        given
    }

    /// Clears the slots of `masks` (per word from `start`'s, as
    /// [`DynamicSlots::taken_masks`] read them), and no other slot of
    /// `start..end`: one free when the masks were read may have been taken
    /// since. How many were taken.
    fn clear_masks(&mut self, start: usize, end: usize, masks: &[u64]) -> u32 {
        let first = start / 64;
        let mut given = 0u32;
        for (k, &mask) in masks.iter().enumerate() {
            let w = first + k;
            given += (self.words[w] & mask).count_ones();
            self.words[w] &= !mask;
            self.note_word(w);
        }
        if given > 0 {
            self.free += given;
            self.lift_too_long(start, end);
        }
        given
    }

    /// Slots of `start..end` were given back: the failed search's size
    /// ([`DynamicSlots::too_long`]) stands unless the free run they joined
    /// reaches it (counted no further than it). With all of `start..end`
    /// free that run is the only one that grew; otherwise it is lifted.
    fn lift_too_long(&mut self, start: usize, end: usize) {
        if self.too_long == u32::MAX {
            return;
        }
        if !self.range_free(start, end) {
            self.too_long = u32::MAX;
            return;
        }
        let need = self.too_long as usize;
        let inside = end - start;
        let joined =
            inside + self.free_before(start, need.saturating_sub(inside)) + self.free_from(end, need.saturating_sub(inside));
        if joined >= need {
            self.too_long = u32::MAX;
        }
    }

    /// Whether every slot of `start..end` is free.
    fn range_free(&self, start: usize, end: usize) -> bool {
        let mut pos = start;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            if self.words[w] & word_mask(lo, hi) != 0 {
                return false;
            }
            pos = w * 64 + hi;
        }
        true
    }

    /// Free slots just before `pos`, counted up to `cap` at least (whole
    /// words at a time).
    fn free_before(&self, pos: usize, cap: usize) -> usize {
        let mut count = 0;
        let mut at = pos;
        while at > 0 && count < cap {
            let w = (at - 1) / 64;
            let hi = (at - 1) % 64 + 1;
            // Bits `0..hi` of the word, at the top.
            let bits = self.words[w] << (64 - hi);
            let zeros = if bits == 0 { hi } else { (bits.leading_zeros() as usize).min(hi) };
            count += zeros;
            at -= zeros;
            if zeros < hi {
                break;
            }
        }
        count
    }

    /// Free slots from `pos` on, counted up to `cap` at least (whole words
    /// at a time; the padding past `len` is taken).
    fn free_from(&self, pos: usize, cap: usize) -> usize {
        let len = self.len as usize;
        let mut count = 0;
        let mut at = pos;
        while at < len && count < cap {
            let w = at / 64;
            let b = at % 64;
            let bits = self.words[w] >> b;
            let zeros = if bits == 0 { 64 - b } else { (bits.trailing_zeros() as usize).min(64 - b) };
            count += zeros;
            at += zeros;
            if zeros < 64 - b {
                break;
            }
        }
        count.min(len.saturating_sub(pos))
    }

    /// The allocated slots of `start..end`, a mask per word from `start`'s
    /// (what [`take_kept`] takes resources from).
    fn taken_masks(&self, start: usize, end: usize) -> smallvec::SmallVec<[u64; 8]> {
        let mut masks = smallvec::SmallVec::new();
        let mut pos = start;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            masks.push(word_mask(lo, hi) & self.words[w]);
            pos = w * 64 + hi;
        }
        masks
    }

    /// Takes resources from slots that are still allocated.
    #[cfg(test)]
    fn take_kept<T>(
        &self,
        start: usize,
        end: usize,
        base: usize,
        kept_bits: &[std::sync::atomic::AtomicU64],
        kept: &[Mutex<Option<T>>],
    ) -> Vec<T> {
        take_kept(start, &self.taken_masks(start, end), base, kept_bits, kept)
    }
}

/// Whether any slot of `masks` (per word from `start`'s, [`DynamicSlots::taken_masks`])
/// holds a resource by `kept_bits`.
fn any_kept(start: usize, masks: &[u64], kept_bits: &[std::sync::atomic::AtomicU64]) -> bool {
    let first = start / 64;
    masks
        .iter()
        .enumerate()
        .any(|(k, &mask)| mask != 0 && kept_bits[first + k].load(std::sync::atomic::Ordering::Acquire) & mask != 0)
}

/// Takes the resources of the slots of `masks` (per word from `start`'s)
/// out of `kept`. The slots stay allocated meanwhile (the caller clears
/// them after), so no next owner's resource is taken; no allocator lock is
/// held, so a slot's lock waits for nothing but its own.
fn take_kept<T>(
    start: usize,
    masks: &[u64],
    base: usize,
    kept_bits: &[std::sync::atomic::AtomicU64],
    kept: &[Mutex<Option<T>>],
) -> Vec<T> {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    let mut old = Vec::new();
    let first = start / 64;
    for (k, &mask) in masks.iter().enumerate() {
        let w = first + k;
        let word = &kept_bits[w];
        if mask == 0 || word.load(Acquire) & mask == 0 {
            continue;
        }
        let mut set = word.fetch_and(!mask, AcqRel) & mask;
        while set != 0 {
            let bit = set.trailing_zeros() as usize;
            set &= set - 1;
            let slot = &kept[base + w * 64 + bit];
            if let Some(resource) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                old.push(resource);
            }
        }
    }
    old
}

/// Rounds [`release_range`] takes resources again when a slot's resource
/// was kept between its look and the allocator's lock.
const RELEASE_ROUNDS: u32 = 4;

/// Gives back dynamic slots `start..end` of `next` ([`HostHeap::release`]):
/// the resources their slots kept, to be retired.
///
/// The slots that are allocated are read under the allocator's lock. Those
/// holding resources have them taken out with the allocator unlocked (each
/// slot's lock alone, never under the one every list's taking waits for),
/// and only then are the slots cleared: the next owner, which can take a
/// slot only once it is clear, never has its resource taken. Only the
/// slots read as allocated are cleared, so a slot of the range that was
/// free and was taken meanwhile stays its taker's. Most releases hold none
/// and clear at once, under one lock.
fn release_range<T>(
    next: &Mutex<DynamicSlots>,
    start: usize,
    end: usize,
    base: usize,
    kept_bits: &[std::sync::atomic::AtomicU64],
    kept: &[Mutex<Option<T>>],
) -> Vec<T> {
    let mut old = Vec::new();
    let mut guard = next.lock().unwrap_or_else(|e| e.into_inner());
    let masks = guard.taken_masks(start, end);
    let mut rounds = 0;
    while rounds < RELEASE_ROUNDS && any_kept(start, &masks, kept_bits) {
        drop(guard);
        old.extend(take_kept(start, &masks, base, kept_bits, kept));
        rounds += 1;
        guard = next.lock().unwrap_or_else(|e| e.into_inner());
    }
    guard.clear_masks(start, end, &masks);
    old
}

/// Consecutive slots can be copied as one simple range. A wrap to zero
/// starts a new range even when it follows the largest possible index.
#[inline]
fn consecutive_slots(slots: &[u32]) -> bool {
    slots.windows(2).all(|pair| pair[0].checked_add(1) == Some(pair[1]))
}

// Up to 1.5 KiB of source handles and sizes on the scattered path.
const BUNDLE_RANGES: usize = 128;

/// Fill one D3D12 gather. The stack limit applies to source ranges, not
/// descriptors. Visit each consumed slot once for its shift and shape.
#[inline]
fn bundle_batch(
    slots: &[u32],
    handles: &mut [D3D12_CPU_DESCRIPTOR_HANDLE; BUNDLE_RANGES],
    sizes: &mut [u32; BUNDLE_RANGES],
    at: impl Fn(u32) -> D3D12_CPU_DESCRIPTOR_HANDLE,
    mut metadata: impl FnMut(u32, u32),
) -> (usize, usize) {
    let mut ranges = 0;
    let mut next = None;
    for (i, &from) in slots.iter().enumerate() {
        if next == Some(from) {
            sizes[ranges - 1] += 1;
        } else {
            if ranges == handles.len() {
                return (i, ranges);
            }
            handles[ranges] = at(from);
            sizes[ranges] = 1;
            ranges += 1;
        }
        next = from.checked_add(1);
        metadata(i as u32, from);
    }
    (slots.len(), ranges)
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        self.dynamic_batch(n, n).map(|(first, _)| first)
    }

    /// Acquire one contiguous range, `preferred` slots or at least `n`.
    pub(crate) fn dynamic_batch(&self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        self.batch(n, preferred).or_else(|| self.refused(n))
    }

    /// [`HostHeap::dynamic_batch`] for a promoted bundle. With few slots left
    /// it takes exactly `n` of the lent ones, and those left go to single
    /// views, which fit nowhere else (`super::lent`).
    pub(crate) fn dynamic_bundle(&self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        let low = matches!((&self.fast_pool, &self.lent), (Some(pool), Some(lent)) if lent.low(pool.free()));
        super::lent::bundle(low, || self.batch(n, preferred), || self.take_lent(n)).or_else(|| self.refused(n))
    }

    fn take_lent(&self, n: u32) -> Option<(u32, u32)> {
        let at = self.lent.as_ref()?.take(n, || {
            let first = super::stage::lend(&self.heap, super::lent::LOAN);
            tracing::info!(
                slots = first.map_or(0, |_| super::lent::LOAN),
                staged_used = super::stage::handed_out(),
                "dynamic descriptor slots: few left, or LARP_DESC_LEND=always: the staged region lends slots to bundles"
            );
            first
        })?;
        Some((at, n))
    }

    /// No run of `n` slots is free: the bind that asked for it waits for some
    /// (`super::room`), or its draw is left out. Said at the first and at each
    /// doubling: one such draw and thousands a minute are not the same.
    #[cold]
    fn refused(&self, n: u32) -> Option<(u32, u32)> {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static REFUSED: AtomicU64 = AtomicU64::new(0);
        super::room::note_short();
        let refused = REFUSED.fetch_add(1, Relaxed) + 1;
        if refused.is_power_of_two() {
            let free = self.fast_pool.as_ref().map_or_else(
                || self.next.lock().unwrap_or_else(|e| e.into_inner()).free,
                v2_fast::AtomicSlotPool::free,
            );
            let (lent, lent_free) = self.lent.as_ref().map_or((0, 0), super::lent::Lent::slots);
            tracing::warn!(refused, n, free, capacity = self.dynamic, lent, lent_free, "dynamic descriptor slots: no free run");
        }
        None
    }

    /// A failed speculative batch isn't a dropped draw. Retry the exact
    /// request if the larger range was unavailable.
    fn batch(&self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        let _zone = larp_tracy::zone_fine!("tables: take dynamic slots");
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let (taken, free, used, new_peak) = if let Some(pool) = &self.fast_pool {
            let batch = batch_size(n, preferred, pool.free(), self.dynamic);
            let taken = pool.alloc(batch).map(|at| (at, batch)).or_else(|| {
                if batch == n { None } else { pool.alloc(n).map(|at| (at, n)) }
            });
            let free = pool.free();
            let used = self.dynamic - free;
            (taken, free, used, used > SINGLES_PEAK.load(std::sync::atomic::Ordering::Relaxed))
        } else {
            let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let taken = guard.take_batch(n, preferred);
            let free = guard.free;
            let used = guard.len - free;
            let new_peak = used > guard.peak;
            if new_peak {
                guard.peak = used;
            }
            drop(guard);
            (taken, free, used, new_peak)
        };
        if new_peak {
            note_singles_peak(used, self.dynamic);
        }
        let Some((first, n)) = taken else {
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        #[cfg(feature = "diagnostics")]
        drawstat::free_left(free);
        #[cfg(not(feature = "diagnostics"))]
        let _ = free;
        Some((self.dynamic_base + first, n))
    }

    /// Where the `size` bytes at title address `address` (a table's
    /// constant view's constants, a buffer view's bytes) lie in the heap
    /// view, in units of 16 bytes, if they lie in it on 16 bytes: what a
    /// list's dword names with `larp_shader::emit::CONSTANTS_IN_HEAP`
    /// or `BYTES_IN_HEAP`.
    ///
    /// The heap view is a raw view of the title's graphics heap fed in the
    /// card's memory (`crate::heapfeed`: its card buffer, from the heap's
    /// title buffer's start), at the first dynamic slot of a view heap
    /// (`larp_shader::emit::heap_view_slot`, the same number in every
    /// translated shader). It is made once, at the first ask after the card
    /// buffer is made, and never made again or let go: an offset a list
    /// names stands for the run. Memory outside it has no offset (none),
    /// nor has any memory before the card buffer is made, when the heap is
    /// not fed, or when the slot is not the one shaders know.
    pub(crate) fn heap_view(&self, address: u64, size: u32) -> Option<u32> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let (range, tried) = &self.heap_view;
        let within = |start: u64, end: u64| {
            (address >= start && address + u64::from(size) <= end && (address - start).is_multiple_of(16))
                .then(|| ((address - start) / 16) as u32)
        };
        // (The end is stored last: with it, the start is there.)
        let end = range[1].load(Acquire);
        let start = range[0].load(Acquire);
        if end != 0 {
            return within(start, end);
        }
        // (Tried and not made.)
        if start == u64::MAX {
            return None;
        }
        if self.sampler || self.dynamic == 0 {
            return None;
        }
        if self.dynamic_base != larp_shader::emit::heap_view_slot() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    "heap view: none in a view heap whose first dynamic slot {} is not the slot shaders read it at ({}), \
                     its tables' constants are read through views made at each bind",
                    self.dynamic_base,
                    larp_shader::emit::heap_view_slot()
                );
            });
            return None;
        }
        let mut tried = tried.lock().unwrap_or_else(|e| e.into_inner());
        if *tried {
            let (end, start) = (range[1].load(Acquire), range[0].load(Acquire));
            return if end != 0 { within(start, end) } else { None };
        }
        // The heap fed in the card's memory (`crate::heapfeed`): a raw view
        // of its card buffer, from the heap's title buffer's start. Its
        // callers ask only for bytes of a fed copy, so the card buffer is
        // made; none if it is not (a later ask makes the view).
        let Some((buffer, from, len)) = crate::heapfeed::card_buffer() else {
            return None;
        };
        *tried = true;
        let len = len.min(larp_shader::emit::CONSTANTS_REACH);
        self.raw_at(self.dynamic_base, &buffer, 0, len);
        tracing::debug!(
            "heap view: a raw view of {from:#x}+{len:#x} of the title's graphics heap fed in the card's memory at \
             view heap slot {}; tables' constants there are read through it by offset",
            self.dynamic_base
        );
        range[0].store(from, Release);
        range[1].store(from + len, Release);
        within(from, from + len)
    }

    /// The null slot that ends the title's slots in a view heap, what a
    /// list's entry of no view names.
    pub(crate) fn title_null(&self) -> u32 {
        self.dynamic_base - 1
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Whether this is a sampler heap's host heap.
    pub(crate) fn is_sampler(&self) -> bool {
        self.sampler
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.0)
    }

    /// The GPU address of the table of raw view shifts by host slot (view
    /// heaps; see the field).
    pub(crate) fn shifts_gpu(&self) -> Option<u64> {
        self.shifts.as_ref().map(|s| s.0)
    }

    /// The table of raw view shifts by host slot (see the field).
    pub(crate) fn shifts_buffer(&self) -> Option<&ID3D12Resource> {
        self.shifts.as_ref().map(|s| &s.1.buffer)
    }

    /// Host slot `index` now holds a view that begins `shift` bytes before
    /// the console's view it was made from (0: any view but a raw buffer
    /// view made so; see the field). Written with the slot's descriptor,
    /// before any list that reads it is submitted.
    pub(crate) fn set_shift(&self, index: u32, shift: u32) {
        write_shift(self.shifts.as_ref().map(|s| &*s.1), index, shift);
    }

    /// Reads the cached raw-buffer view shift (0, 4, 8 or 12; `SHIFT_STRUCTURE`
    /// for RTAS slots) for host slot `index` directly from system RAM.
    #[inline]
    pub(crate) fn slot_shift(&self, index: u32) -> u8 {
        self.shifts
            .as_ref()
            .and_then(|s| s.1.held.get(index as usize))
            .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Records the encoded DXIL SRV/UAV shape of host slot `index`.
    #[inline]
    pub(crate) fn set_slot_shape(&self, index: u32, shape: u8) {
        write_slot_shape(self.shifts.as_ref().map(|s| &*s.1), index, shape);
    }

    /// Reads the recorded encoded DXIL SRV/UAV shape for host slot `index`.
    #[inline]
    pub(crate) fn slot_shape(&self, index: u32) -> u8 {
        self.shifts
            .as_ref()
            .and_then(|s| s.1.shape.get(index as usize))
            .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.1.buffer)
    }

    /// Makes host slot `index` (title slot `handle`) null again if it shows
    /// `texture` (a texture of `crate::texevents` whose memory the title
    /// released), at the end of its linger. True if it did.
    ///
    /// The linger's end is decided without this lock
    /// (`crate::texevents::lingered`), and a making on a recording thread
    /// may come between that and this: one that begins a hold of the slot
    /// on the released texture it shows, or makes the slot again of that
    /// texture. Made null after it, the slot would read null to every bind
    /// until the hold ends. Every making holds this lock from its read of
    /// the record to the end of its judgement, so the registry is asked
    /// again under it whether the linger is still over
    /// (`crate::texevents::linger_over`), and the slot is made null only
    /// then: the decision and the null are one step to every making.
    pub(crate) fn unmake_shown(&self, index: u32, handle: u64, texture: &ID3D12Resource) -> bool {
        use windows::core::Interface;
        if index >= self.count {
            return false;
        }
        let mut made = self.made.lock(index);
        let shows = self.kept.get(index as usize).is_some_and(|k| {
            k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|kept| kept.as_raw() == texture.as_raw())
        });
        if !shows {
            return false;
        }
        if !crate::texevents::linger_over(handle) {
            #[cfg(feature = "diagnostics")]
            super::RECORDS[super::LINGER_REFUSED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            let [tag, i, generation] = super::read_record::<3>(handle);
            crate::texevents::nulled_naming((tag == VIEW_TAG).then(|| view_at(i, generation)).flatten().as_ref());
        }
        self.unmake(&mut made, index);
        true
    }

    /// Only a published title slot made from an expired object view can
    /// qualify. Dynamic slots, address-only records and registry holds have
    /// independent lifetimes. The caller has drained the host queues.
    /// With `LARP_ENDED_VIEW_SWEEP` (default on) only the slots listed
    /// under the keys ([`ReadySlots`]) are visited; off, every title slot.
    pub(super) fn unmake_reset_views(&self, start: u64, step: u64, keys: &std::collections::HashSet<u64>) -> u32 {
        match &self.ready_slots {
            Some(slots) => {
                let mut candidates = Vec::with_capacity(keys.len());
                for &key in keys {
                    slots.slots_of(key, &mut candidates);
                }
                self.unmake_reset_slots(start, step, keys, candidates.into_iter())
            }
            None => self.unmake_reset_slots(
                start,
                step,
                keys,
                self.made_ready
                    .iter()
                    .enumerate()
                    .map(|(i, ready)| (i as u32, ready.load(std::sync::atomic::Ordering::Acquire))),
            ),
        }
    }

    /// [`HostHeap::unmake_reset_views`] over `candidates`: title slots, each
    /// with the key it may show.
    fn unmake_reset_slots(
        &self,
        start: u64,
        step: u64,
        keys: &std::collections::HashSet<u64>,
        candidates: impl Iterator<Item = (u32, u64)>,
    ) -> u32 {
        let mut cleared = 0;
        for (index, key) in candidates {
            if key == 0 || !keys.contains(&key) {
                continue;
            }
            let Some(ready) = self.made_ready.get(index as usize) else { continue };
            if ready.load(std::sync::atomic::Ordering::Acquire) != key {
                continue;
            }
            cleared += u32::from(self.clear_ended(index, key, start + step * u64::from(index)));
        }
        cleared
    }

    /// Every published title slot that holds a resource for a view that has
    /// ended, whichever it was (`super::let_go_of_ended`, with no list left
    /// that could read one). Of the slots that hold something, those of live
    /// views cost a lookup each, with no lock.
    pub(super) fn let_go_of_ended(&self, start: u64, step: u64) -> u32 {
        holding_ended(&self.kept_title, &self.made_ready, |i, generation| view_at(i, generation).is_none())
            .into_iter()
            .map(|(index, key)| u32::from(self.clear_ended(index, key, start + step * u64::from(index))))
            .sum()
    }

    /// Title slot `index`, found published as `key`, made null if that view
    /// has ended. The title handle here is only a registry key.
    fn clear_ended(&self, index: u32, key: u64, handle: u64) -> bool {
        // A recording thread could have remade this slot after the
        // caller's check.
        let mut made = self.made.lock(index);
        let ended = made.get() == key
            && view_at(key as u32, (key >> 32) as u32).is_none()
            && crate::texevents::linger_over(handle)
            && self.keeps(index);
        if ended {
            self.clear_stale(&mut made, index);
        }
        ended
    }

    /// Invalidate the draw fast path before replacing the descriptor.
    /// make_null clears the shift and retires the old resource via keep.
    /// note_buffer also invalidates the stride and the cached buffer picks.
    fn clear_stale(&self, made: &mut crate::renderopt::MadeSlot<'_>, index: u32) {
        let old_key = made.get();
        made.set(0);
        self.made_ready[index as usize].store(0, std::sync::atomic::Ordering::Release);
        let saved = self
            .slot_null_kind
            .get(index as usize)
            .map_or(NULL_KIND_OTHER, |k| k.swap(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed));
        // The view has ended (`view_at` gives `None`): the null of the kind
        // recorded at its making, not a 2D texture null.
        if saved != NULL_KIND_OTHER
            && (old_key == 0 || old_key == REMADE_AWAY || view_at(old_key as u32, (old_key >> 32) as u32).is_none())
        {
            self.note_buffer(index, None);
            self.make_null_of_kind(index, saved);
            return;
        }
        if self.amd {
            let was_buffer = !self.sampler && self.mirrored_buffer(index);
            let old = (old_key != 0 && old_key != REMADE_AWAY)
                .then(|| view_at(old_key as u32, (old_key >> 32) as u32))
                .flatten();
            self.note_buffer(index, None);
            self.make_null(index, old.as_ref(), was_buffer);
        } else {
            self.make_null(index, None, false);
            self.note_buffer(index, None);
        }
    }

    /// Whether title slot `index` holds a host resource for what it shows.
    pub(crate) fn keeps(&self, index: u32) -> bool {
        if !self.sampler && index < self.count {
            return self.kept_title.contains(index);
        }
        self.kept.get(index as usize).is_some_and(|k| k.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }

    /// Runs `f`, a write of a slot's record, under the lock every making
    /// holds over its read of the record and its judgement
    /// (`super::event_record`).
    pub(crate) fn apart<R>(&self, index: u32, f: impl FnOnce() -> R) -> R {
        if index >= self.count {
            return f();
        }
        let _made = match self.made.try_lock(index) {
            Some(made) => made,
            None => {
                #[cfg(feature = "diagnostics")]
                super::RECORDS[super::EVENT_WRITES_WAITED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.made.lock(index)
            }
        };
        f()
    }

    /// Resets host slot `index` to a neutral 2D texture or a matching null view.
    fn unmake(&self, made: &mut crate::renderopt::MadeSlot<'_>, index: u32) {
        let key = made.get();
        if key == 0 {
            return;
        }
        made.set(0);
        if let Some(slot) = self.made_ready.get(index as usize) {
            slot.store(0, std::sync::atomic::Ordering::Release);
        }
        if let Some(slot) = self.sampler_made.get(index as usize) {
            slot.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let at = self.write_cpu(index);
        let (stand_in, shape) = match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => neutral_for(&view, at),
            None => {
                null_view(at);
                (None, 2)
            }
        };
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, shape);
        self.keep(index, stand_in.map(KeptResource::from));
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.collect_all()
    }

    /// Up to `most` of the title slots that hold buffer views, from slot
    /// `from` up, in order.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slots_from(&self, from: u32, most: usize) -> Vec<u32> {
        self.buffers.collect_from(from, most)
    }

    /// How many title slots hold buffer views.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slot_count(&self) -> usize {
        self.buffers.count()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        drain_buffer_changes(&self.changed)
    }

    /// Whether title slot `index` is among those the next
    /// [`HostHeap::buffer_changes`] gives.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_changed(&self, index: u32) -> bool {
        self.changed.contains(index)
    }

    fn mirrored_buffer(&self, index: u32) -> bool {
        if index >= self.count {
            return false;
        }
        match &self.mirror {
            Some(mirror) => mirror.is_buffer(index),
            None => self.buffers.contains(index),
        }
    }

    /// Count frees immediately. A held slot stays in the buffer pass until
    /// the return to the title pool invalidates the slot and its metadata.
    pub(crate) fn buffer_slot_freed(&self, index: u32, held: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        FREED_SLOTS[0].fetch_add(1, Relaxed);
        if held {
            if self.mirrored_buffer(index) {
                FREED_SLOTS[1].fetch_add(1, Relaxed);
            }
            return;
        }
        if index >= self.count || self.mirror.as_ref().is_some_and(|m| !m.is_buffer(index)) {
            return;
        }
        if self.buffers.contains(index) {
            FREED_SLOTS[1].fetch_add(1, Relaxed);
            self.changed.insert(index);
        }
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    fn note_buffer(&self, index: u32, publication: Option<(&View, By)>) {
        let elements = publication.and_then(|(view, _)| view_elements(view));
        self.note_buffer_with(index, publication, elements, None);
    }

    fn note_buffer_with(
        &self,
        index: u32,
        publication: Option<(&View, By)>,
        elements: Option<(u32, bool, u32)>,
        res_is_buffer: Option<bool>,
    ) {
        if self.sampler {
            return;
        }
        let view = publication.map(|(view, _)| view);
        // Counted: slots written with a placed texture view, and with a
        // view of a texture object.
        match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Some(View::Shader(r, _))
                if !res_is_buffer.unwrap_or_else(|| crate::resource::buffer_bytes(*r as crate::object::This).is_some()) =>
            {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            _ => {}
        }
        if let Some((_, strides)) = &self.strides {
            let stride = stride_from_elements(elements);
            let kind = kind_from_elements(elements);
            let stride_val = stride_word(stride, kind, matches!(view, Some(View::Constant(..))), self.amd);
            write_stride_with(Some(strides), self.mirror.as_deref(), index, stride_val);
        }
        update_buffer_membership(
            &self.buffers,
            &self.changed,
            self.mirror.as_deref(),
            index,
            elements.is_some(),
            publication.map(|(_, by)| by),
        );
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.dynamic_base) else {
            return;
        };
        let start = at as usize;
        let end = at.saturating_add(n).min(self.dynamic) as usize;
        if start >= end {
            if let Some(lent) = &self.lent {
                lent.give(first, n);
            }
            return;
        }
        let old = if let Some(pool) = &self.fast_pool {
            let mut old = Vec::new();
            // Take the hold while the bit still belongs to this allocation.
            pool.release_with(at, n, |slot| {
                let index = (self.dynamic_base + slot) as usize;
                if let Some(resource) = self.kept[index].lock().unwrap_or_else(|e| e.into_inner()).take() {
                    old.push(resource);
                }
            });
            old
        } else {
            release_range(&self.next, start, end, self.dynamic_base as usize, &self.kept_dynamic, &self.kept)
        };
        for resource in old {
            resource.retire();
        }
    }

    /// Why slot `index` reads nothing although made from a placed texture
    /// view or a buffer view, or that its buffer view is structured and
    /// read raw (`crate::nullviews`; 0: it does not, or holds no such view).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn null_why(&self, index: u32) -> u8 {
        self.null_why.get(index as usize).map_or(0, |w| w.load(std::sync::atomic::Ordering::Relaxed))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn set_null_why(&self, index: u32, why: u8) {
        if let Some(w) = self.null_why.get(index as usize)
            && w.load(std::sync::atomic::Ordering::Relaxed) != why
        {
            w.store(why, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// [`HostHeap::make_null`] for a title slot with the exact null of
    /// buffer null `kind` ([`null_of_kind`]).
    fn make_null_of_kind(&self, index: u32, kind: u8) {
        let Some(shape) = null_of_kind(kind, self.write_cpu(index)) else {
            self.make_null(index, None, false);
            return;
        };
        self.publish_slot(index);
        self.set_slot_shape(index, shape);
        if let Some(k) = self.null_kind.get(index as usize) {
            k.store(kind, std::sync::atomic::Ordering::Relaxed);
        }
        self.set_shift(index, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, 0);
        if !self.held_by_lists(index) {
            self.keep(index, None);
        }
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    fn make_null(&self, index: u32, old: Option<&View>, was_buffer: bool) {
        if self.sampler {
            if let Some(slot) = self.sampler_made.get(index as usize) {
                slot.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            self.null_sampler(index);
            self.set_slot_shape(index, 0);
        } else if let Some(old) = old {
            // The title object can already be gone. Use the recorded slot
            // class, never its former resource pointer, to choose the null.
            let shape = write_null(old, self.write_cpu(index), |_| was_buffer);
            self.publish_slot(index);
            self.set_slot_shape(index, shape);
        } else if was_buffer {
            null_buffer_view(self.write_cpu(index));
            self.publish_slot(index);
            self.set_slot_shape(index, 11);
        } else {
            null_view(self.write_cpu(index));
            self.publish_slot(index);
            self.set_slot_shape(index, 2);
        }
        self.set_shift(index, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, 0);
        if !self.held_by_lists(index) {
            self.keep(index, None);
        }
    }

    /// Whether slot `index` keeps nothing itself: a slot past the title's.
    /// What a list's single slot shows is held by the list, and what
    /// another user kept in the slot went when the slot was given back
    /// ([`HostHeap::release`]).
    fn held_by_lists(&self, index: u32) -> bool {
        index >= self.count
    }

    /// Makes slot `index` (a single slot of a list) from `view`, falling back
    /// to a neutral texture or a matching null view. Returns the resource for
    /// the list to hold and what was published. An upload error publishes nothing.
    pub(crate) fn make_held(&self, index: u32, view: &View) -> Result<HeldView, UploadUnavailable> {
        self.make_held_with(index, view, make_shaped)
    }

    /// Makes slot `index` (a single slot of a list) from `view`, forcing a
    /// typed buffer UAV to be created as a raw (`DXGI_FORMAT_R32_TYPELESS |
    /// D3D12_BUFFER_UAV_FLAG_RAW`, `UAV_SHAPE | 11`) view so promoted
    /// `RWByteAddressBuffer` bindings never fall back to null.
    pub(crate) fn make_held_raw_uav(&self, index: u32, view: &View) -> Result<HeldView, UploadUnavailable> {
        self.make_held_with(index, view, make_raw_uav)
    }

    fn make_held_with(
        &self,
        index: u32,
        view: &View,
        make: impl FnOnce(&View, D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<(Kept, u32, u8)>,
    ) -> Result<HeldView, UploadUnavailable> {
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::clear();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let at = self.write_cpu(index);
        let (kind, (kept, shift, shape)) = HeldViewKind::resolve(view, make(view, at)?, || {
            let (resource, shape) = neutral_for(view, at);
            (resource.map(KeptResource::from), 0, shape)
        });
        self.publish_slot(index);
        self.set_shift(index, shift);
        self.set_slot_shape(index, shape);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, crate::nullviews::last());
        #[cfg(feature = "diagnostics")]
        if kind == HeldViewKind::Made && let Some(resource) = &kept {
            crate::host::shown_after_let_go(resource, index, "held by a list");
        }
        Ok((kept, kind))
    }

    /// Makes slot `index` (as [`HostHeap::make_held`]) a null view of the
    /// kind `view` is.
    pub(crate) fn make_null_for(&self, index: u32, view: &View) {
        let shape = null_for_shaped(view, self.write_cpu(index));
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, shape);
    }

    /// Notes whether dynamic slot `index` currently holds a resource in `kept`.
    #[inline]
    fn mark_kept_dynamic(&self, index: u32, kept: bool) {
        let Some(rel) = index.checked_sub(self.dynamic_base) else { return };
        if let Some(pool) = &self.fast_pool {
            if kept {
                pool.mark_kept(rel);
            } else {
                pool.clear_kept(rel);
            }
            return;
        }
        if rel < self.dynamic {
            let w = (rel as usize) / 64;
            let bit = 1u64 << ((rel as usize) % 64);
            if kept {
                self.kept_dynamic[w].fetch_or(bit, std::sync::atomic::Ordering::Release);
            } else {
                self.kept_dynamic[w].fetch_and(!bit, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<KeptResource>) {
        if let Some(old) = self.replace_kept(index, resource) {
            old.retire();
        }
    }

    /// Install the new hold before publishing the slot. A running submission
    /// may still read the displaced resource, so the caller must retire it.
    fn replace_kept(&self, index: u32, resource: Option<KeptResource>) -> Option<KeptResource> {
        #[cfg(feature = "diagnostics")]
        if let Some(resource) = &resource {
            crate::host::shown_after_let_go(resource, index, "kept by the slot");
        }
        let title_bits = (!self.sampler && index < self.count).then_some(&self.kept_title);
        replace_kept_slot(
            &self.kept,
            title_bits,
            index,
            resource,
            KeptResource::same,
            |has| self.mark_kept_dynamic(index, has),
        )
    }

    /// Slot `index` now views `resource`. A slot that held it already is
    /// left as it is: the views made at a bind are nearly all of one buffer
    /// (the fed heap's), and a reference taken and the old one
    /// retired for each is a count all recording threads write, and with a
    /// submission running a lock they share and an allocation.
    fn keep_shown(&self, index: u32, resource: &ID3D12Resource) {
        use windows::core::Interface;
        #[cfg(feature = "diagnostics")]
        crate::host::shown_after_let_go(resource, index, "kept by the slot");
        if let Some(slot) = self.kept.get(index as usize) {
            let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
            // A pinned slab slice is another view's: this one holds a plain
            // reference, which holds the slab's retirements back.
            if kept.as_ref().is_some_and(|k| k.lease.is_none() && k.as_raw() == resource.as_raw()) {
                self.mark_kept_dynamic(index, true);
                return;
            }
            let had = kept.is_some();
            let old = kept.replace(resource.clone().into());
            if !had && !self.sampler && index < self.count {
                self.kept_title.insert(index);
            }
            self.mark_kept_dynamic(index, true);
            drop(kept);
            // As in `keep`.
            if let Some(old) = old {
                old.retire();
            }
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        self.raw_at_fast(index, buffer, offset, len, true, true);
    }

    /// [`HostHeap::raw_at`] for a freshly allocated dynamic view slot
    /// (VODKA v0.7.7, GPL-3.0-or-later). Without `write_shadow` the view is
    /// created straight into the shader-visible slot, leaving the shadow
    /// stale: every future `copy_bundle` source needs
    /// `write_shadow`. Without `keep_in_slot` the list must already hold the
    /// buffer through GPU completion, including on cache hits.
    pub(crate) fn raw_at_fast(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
        write_shadow: bool,
        keep_in_slot: bool,
    ) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        if let Some(kind) = self.null_kind.get(index as usize) {
            kind.store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
        }
        // Both heaps accept SRV creation via a CPU handle. Only the CPU-only
        // shadow is a valid source for CopyDescriptors(Simple).
        write_raw_srv(
            self.cpu(index),
            self.shadow.as_ref().filter(|_| write_shadow).map(|s| s.at(index)),
            |at| crate::byteviews::srv(&host.device, buffer, &desc, 4, at),
            publish_view_descriptor,
        );
        self.set_shift(index, 0);
        self.set_slot_shape(index, 11);
        if keep_in_slot {
            self.keep_shown(index, buffer);
        } else {
            #[cfg(feature = "diagnostics")]
            crate::host::shown_after_let_go(buffer, index, "kept by list state");
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.write_cpu(index));
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, 11);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a null SRV matching `encoded_shape`
    /// (`1,2,4,5,6,7,10,11`, bit `0x80` = uint component type), reading zeros.
    pub(crate) fn null_srv_of_shape(&self, index: u32, encoded_shape: u8) {
        let shape = encoded_shape & 0x7F;
        if shape == 11 {
            self.null_raw_at(index);
            return;
        }
        let Some(host) = host() else { return };
        let is_uint = encoded_shape & 0x80 != 0;
        let fmt = if shape == 10 {
            if is_uint {
                DXGI_FORMAT_R32G32B32A32_UINT
            } else {
                DXGI_FORMAT_R32G32B32A32_FLOAT
            }
        } else if is_uint {
            DXGI_FORMAT_R8G8B8A8_UINT
        } else {
            DXGI_FORMAT_R8G8B8A8_UNORM
        };
        let (dim, anon) = match shape {
            1 => (
                D3D12_SRV_DIMENSION_TEXTURE1D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
            4 => (
                D3D12_SRV_DIMENSION_TEXTURE3D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
            5 => (
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
            6 => (
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            ),
            7 => (
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            ),
            10 => (
                D3D12_SRV_DIMENSION_BUFFER,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { NumElements: 1, ..Default::default() },
                },
            ),
            _ => (
                D3D12_SRV_DIMENSION_TEXTURE2D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: dim,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: anon,
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device
                .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), self.write_cpu(index))
        };
        self.publish_slot(index);
        crate::shows::wrote(self.cpu(index), None, "null");
        self.set_shift(index, 0);
        self.set_slot_shape(index, shape);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a null UAV of DXIL shape
    /// `encoded_shape` (`1,2,4,6,7,10,11`, bit `0x80` = uint component type):
    /// stores through it are dropped, loads read zeros.
    pub(crate) fn null_uav_of_shape(&self, index: u32, encoded_shape: u8) {
        let Some(host) = host() else { return };
        let base = encoded_shape & 0x3F;
        let (desc, recorded_shape) = if base == 11 {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 1,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            (desc, UAV_SHAPE | 11)
        } else if base == 10 {
            let is_uint = encoded_shape & 0x80 != 0;
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: if is_uint {
                    DXGI_FORMAT_R32G32B32A32_UINT
                } else {
                    DXGI_FORMAT_R32G32B32A32_FLOAT
                },
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 1,
                        ..Default::default()
                    },
                },
            };
            (desc, UAV_SHAPE | 10)
        } else {
            let dim = shape_uav_dimension(base);
            (null_uav_desc(Some(dim.0 as u32)), uav_dimension_shape(dim))
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.write_cpu(index),
            )
        };
        self.publish_slot(index);
        crate::shows::wrote(self.cpu(index), None, "null");
        self.set_shift(index, 0);
        self.set_slot_shape(index, recorded_shape);
        self.keep(index, None);
    }

    #[inline]
    fn copy_slot_metadata(&self, to: u32, from: u32) {
        self.set_shift(to, u32::from(self.slot_shift(from)));
        self.set_slot_shape(to, self.slot_shape(from));
    }

    /// Copies `from_slots` into consecutive dynamic slots starting at `first`
    /// in the CPU shadow, publishing the completed run to the visible heap.
    pub(crate) fn copy_bundle(&self, first: u32, from_slots: &[u32]) {
        let Some(&from) = from_slots.first() else { return };
        let Some(shadow) = &self.shadow else { return };
        let Some(host) = host() else { return };
        if consecutive_slots(from_slots) {
            let n = from_slots.len() as u32;
            let dst = shadow.at(first);
            // SAFETY: the dynamic run is disjoint from the consecutive
            // sources. Keep the CPU copy valid for future chained copies.
            unsafe {
                host.device.CopyDescriptorsSimple(n, dst, shadow.at(from), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                host.device.CopyDescriptorsSimple(n, self.cpu(first), dst, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            }
            for k in 0..n {
                self.copy_slot_metadata(first + k, from + k);
            }
            return;
        }
        let mut src_handles = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); BUNDLE_RANGES];
        let mut src_sizes = [1u32; BUNDLE_RANGES];
        let mut done = 0;
        while done < from_slots.len() {
            let dst_base = first + done as u32;
            let (n, ranges) = bundle_batch(
                &from_slots[done..], &mut src_handles, &mut src_sizes, |from| shadow.at(from),
                |k, from| self.copy_slot_metadata(dst_base + k, from),
            );
            done += n;
            let dst_start = shadow.at(dst_base);
            let dst_count = n as u32;
            // SAFETY: the new dynamic run is disjoint from the source slots.
            // Both copies read only CPU descriptors, including chained copies.
            unsafe {
                if ranges == 1 {
                    host.device.CopyDescriptorsSimple(
                        dst_count, dst_start, src_handles[0], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                } else {
                    host.device.CopyDescriptors(
                        1,
                        &dst_start,
                        Some(&dst_count),
                        ranges as u32,
                        src_handles.as_ptr(),
                        Some(src_sizes.as_ptr()),
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            }
        }
        // SAFETY: the entire dynamic run is now initialized in the CPU
        // shadow. It cannot be consumed by the list before this returns.
        unsafe {
            host.device.CopyDescriptorsSimple(
                done as u32, self.cpu(first), shadow.at(first), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.write_cpu(index),
            );
            crate::shows::wrote(self.cpu(index), Some(buffer), "as a root view's raw buffer view")
        };
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, 0);
        self.keep_shown(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        self.set_shift(index, 0);
        self.set_slot_shape(index, 0);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.write_cpu(index),
            )
        };
        self.publish_slot(index);
        crate::shows::wrote(self.cpu(index), None, "null");
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    pub(crate) fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// Where a write of slot `index` goes (the shadow, published by
    /// [`HostHeap::publish_slot`]). Every write of a title slot of the heap's
    /// own comes here, so it forgets the slot's null kind.
    #[inline]
    fn write_cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // The slot writer owns both markers. Most real-to-real updates
        // already have both clear, so leave their cache lines shared.
        if let Some(kind) = self.null_kind.get(index as usize)
            && kind.load(std::sync::atomic::Ordering::Relaxed) != NULL_KIND_OTHER
        {
            kind.store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(kind) = self.slot_null_kind.get(index as usize)
            && kind.load(std::sync::atomic::Ordering::Relaxed) != NULL_KIND_OTHER
        {
            kind.store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
        }
        self.shadow.as_ref().map_or_else(|| self.cpu(index), |shadow| shadow.at(index))
    }

    /// The null kind title slot `index` holds ([`HostHeap::null_kind`]).
    #[inline]
    fn null_kind_of(&self, index: u32) -> u8 {
        self.null_kind.get(index as usize).map_or(NULL_KIND_OTHER, |k| k.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Forgets the title slots of this heap left for their textures' paging
    /// (the title heap is going).
    pub(crate) fn forget_paging_slots(&self) {
        forget_paging_slots_of(self.paging_id);
    }

    pub(crate) fn paging_id(&self) -> u64 {
        self.paging_id
    }

    #[inline]
    fn publish_slot(&self, index: u32) {
        if let Some(shadow) = &self.shadow {
            publish_view_descriptor(self.cpu(index), shadow.at(index));
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// again, changed or not (`super::remake`), as `by` makes it: as
    /// [`HostHeap::mirror_by`], with the record taken for changed
    /// ([`HostHeap::make_from`]'s `again`).
    pub(crate) fn remake(&self, index: u32, handle: u64, by: By) {
        self.remake_in(index, handle, by, None);
    }

    /// [`HostHeap::remake`] as one of a batch (`super::remake_batch`,
    /// VODKA v0.7.7): identical registry texture SRVs the batch made are
    /// copied from its private CPU-only heap ([`RemakeBatch`]).
    pub(super) fn remake_in(&self, index: u32, handle: u64, by: By, batch: Option<&mut RemakeBatch>) {
        #[cfg(feature = "diagnostics")]
        super::RECORDS[super::REMADE].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = self.make_from(index, handle, by, true, batch);
    }

    /// [`HostHeap::mirror_by`] for a draw (`for_draw`), else as at the
    /// title's write of the record.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_by(index, handle, if for_draw { By::Draw } else { By::Write })
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws ([`By::Draw`] and [`By::HeapPass`]),
    /// which also copy their data: a host copy is made on first use.
    pub(crate) fn mirror_by(&self, index: u32, handle: u64, by: By) -> Option<View> {
        self.make_from(index, handle, by, false, None).recorded_view()
    }

    /// Report the hold under the same slot lock that judged the record.
    /// A second check after unlocking could race the return to the pool.
    #[cfg(test)]
    pub(crate) fn mirror_for_heap_pass(&self, index: u32, handle: u64) -> Mirrored {
        self.make_from(index, handle, By::HeapPass, false, None)
    }

    /// Like [`HostHeap::mirror_for_heap_pass`], also returning the watched
    /// buffer copy resolved by `make_inner` when it built the buffer view, so
    /// the heap pass skips a second `find_in_list` and `resource::buffer_bytes`
    /// lookup. `None` in the second element means the caller should fall back
    /// to [`buffer_copy_watched`] (fast path hit, non-buffer, refused view, or
    /// read outside the buffer extent).
    pub(crate) fn mirror_for_heap_pass_watched(
        &self,
        index: u32,
        handle: u64,
    ) -> (Mirrored, Option<WatchedBufferCopy>) {
        let (made, watched) = self.make_from_inner(index, handle, By::HeapPass, false, None, true);
        match made {
            // (With the copy given the slot was made on it just now.)
            Mirrored::Resolved(Some(view)) if watched.is_none() && slots_follow() => {
                self.follow_copy(index, handle, view)
            }
            made => (made, watched),
        }
    }

    /// The heap pass's answer for slot `index`, whose record stands and
    /// names `view`: the copy that answers for the view's memory now, as
    /// [`buffer_copy_watched`] gives it, with the slot made again where it
    /// shows another one.
    ///
    /// The copy can change under a record that stands: the title registers
    /// or releases a buffer there, a window of loose memory is cut where the
    /// GPU's buffer begins, a copy moves into the card's memory. From then on
    /// the pass brings the new copy up to date and lets go of the old one,
    /// whose buffer the slot went on showing with the bytes of that moment
    /// (or nothing, if there was no copy when it was made) until the title
    /// wrote the record again: for an object it loads once, until the next
    /// load. The slot waits first ([`Follow`]), so no list reads the new copy
    /// before it holds the title's bytes.
    fn follow_copy(&self, index: u32, handle: u64, view: View) -> (Mirrored, Option<WatchedBufferCopy>) {
        let found = match buffer_copy_watched(&view) {
            Ok(Some(found)) => found,
            Ok(None) => return (Mirrored::Resolved(Some(view)), None),
            // No memory for its copy now. The pass keeps nothing of the slot
            // then, so no change of its memory names it: it is looked at
            // again at the next pass.
            Err(_) => {
                queue_buffer_change(&self.changed, index, None);
                return (Mirrored::Resolved(Some(view)), None);
            }
        };
        let Some((copy, address, len)) = &found.0 else {
            return (Mirrored::Resolved(Some(view)), Some(found));
        };
        if self.shows_copy(index, copy) {
            return (Mirrored::Resolved(Some(view)), Some(found));
        }
        let due = FOLLOWING.lock().unwrap_or_else(|e| e.into_inner()).due(
            (self.paging_id, index),
            copy.id(),
            crate::frame::current(),
            crate::slotfree::swap_buffers(),
            crate::host::submissions(),
        );
        if !due {
            queue_buffer_change(&self.changed, index, None);
            return (Mirrored::Resolved(Some(view)), Some(found));
        }
        let empty = !self.kept_title.contains(index);
        let again = self.make_from_inner(index, handle, By::HeapPass, true, None, true);
        // (A view the host refuses shows nothing still.)
        if self.shows_copy(index, copy) {
            followed(index, *address, *len, empty);
        }
        again
    }

    /// Whether host slot `index` shows the host copy `copy`; not if it
    /// shows nothing.
    fn shows_copy(&self, index: u32, copy: &crate::shadow::Shadow) -> bool {
        use windows::core::Interface;
        let shown = self.kept.get(index as usize).and_then(|kept| {
            let kept = kept.lock().unwrap_or_else(|e| e.into_inner());
            let kept = kept.as_ref()?;
            Some((kept.resource.as_raw() as usize, kept.lease.as_ref().map(crate::directslab::DirectLease::key)))
        });
        shown.is_some_and(|(buffer, slice)| copy.shown_by(buffer, slice))
    }

    /// [`HostHeap::mirror_by`]; `again`: the record is taken for changed
    /// whether it is or not ([`HostHeap::remake`]).
    ///
    /// The record is read under the lock over `made` and judged under it
    /// to the end: a making that read it before the lock could make the
    /// slot from a record older than the one a making on another thread
    /// made it from meanwhile, and the layer's writes of a record the
    /// slot's own (`super::event_record`) are made under it.
    ///
    /// `made` keeps the key of the record each slot was last made from: 0
    /// for a slot null or left for later, [`REMADE_AWAY`] for one that
    /// shows a view made from its record although that record names
    /// another texture now (kept on it by a hold, `crate::texevents::hold`):
    /// any making of the record makes the slot, and a record of no view
    /// makes it null.
    fn make_from(&self, index: u32, handle: u64, by: By, again: bool, batch: Option<&mut RemakeBatch>) -> Mirrored {
        self.make_from_inner(index, handle, by, again, batch, false).0
    }

    fn make_from_inner(
        &self,
        index: u32,
        handle: u64,
        by: By,
        again: bool,
        batch: Option<&mut RemakeBatch>,
        want_watched: bool,
    ) -> (Mirrored, Option<WatchedBufferCopy>) {
        let _zone = larp_tracy::zone_fine!("views: mirror a title slot");
        let for_draw = matches!(by, By::Draw | By::HeapPass);
        // Diagnostics: the title slots device calls write (they must lie
        // below the host's own regions).
        #[cfg(feature = "diagnostics")]
        if !for_draw {
            use std::sync::atomic::Ordering::Relaxed;
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "host view heap: a title slot past its end, not made"
                );
            }
            return (Mirrored::Resolved(None), None);
        }
        // Revalidate after the generation lookup. A concurrent remake clears
        // ready before replacing the descriptor and republishes only on success.
        let fast_draw = for_draw && !again && v2_fast::env_enabled();
        if fast_draw {
            use std::sync::atomic::Ordering::Acquire;
            let ready = &self.made_ready[index as usize];
            let key = ready.load(Acquire);
            if key != 0 && key != REMADE_AWAY {
                let [tag, i, generation] = super::mirror_header(handle, true);
                if tag == VIEW_TAG && key == (u64::from(generation) << 32 | u64::from(i))
                    && let Some(view) = view_at(i, generation)
                    && ready.load(Acquire) == key
                {
                    #[cfg(feature = "diagnostics")]
                    drawstat::add(drawstat::LOOKED, 1);
                    return (Mirrored::Resolved(Some(view)), None);
                }
            }
        }
        // Original VODKA lock-free fast path for already-published draw slots:
        // avoids serializing all translator threads on `self.made` mutex when
        // the slot is unchanged (`for_draw && !again`).
        #[cfg(not(feature = "diagnostics"))]
        if for_draw && !again && !fast_draw {
            let [tag, i, generation] = super::mirror_header(handle, false);
            if tag == VIEW_TAG {
                let key = u64::from(generation) << 32 | u64::from(i);
                if key != 0
                    && self.made_ready[index as usize].load(std::sync::atomic::Ordering::Acquire) == key
                    && let Some(view) = view_at(i, generation)
                {
                    return (Mirrored::Resolved(Some(view)), None);
                }
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let mut made = self.made.lock(index);
        // For a draw, the wait is timed only when another thread holds
        // the lock.
        #[cfg(feature = "diagnostics")]
        let mut made = {
            let free = if for_draw {
                drawstat::add(drawstat::LOOKED, 1);
                self.made.try_lock(index)
            } else {
                None
            };
            free.unwrap_or_else(|| {
                let _blocked = for_draw.then(|| drawstat::span(drawstat::LOCK_WAITS, drawstat::LOCK_T));
                self.made.lock(index)
            })
        };
        let [tag, i, generation] = super::read_record::<3>(handle);
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        // A slot the title freed while it showed a texture of
        // `crate::texevents`' registry keeps showing it until the title's
        // pool has it back, for the lists that may pick it by an index from
        // before the free (`crate::texevents::freed_held`; made null then
        // by `crate::slotfree`). Asked only of a making that would change
        // the slot.
        let current = if view.is_some() { key } else { 0 };
        if (again || made.get() != current) && crate::texevents::freed_held(handle, view.as_ref(), for_draw) {
            return (Mirrored::Resolved(view), None);
        }
        if self.amd && view.is_none() && crate::slotfree::waits(handle) {
            return (Mirrored::Held, None);
        }
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if made.get() != 0 {
                #[cfg(feature = "diagnostics")]
                {
                    let buffer = self.buffers.contains(index);
                    let was = made.get();
                    let what = || match view_at(was as u32, (was >> 32) as u32) {
                        _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                        // The title makes views of no resource (null views): nothing to describe.
                        Some(View::Shader(0, _)) | Some(View::Unordered(0, _, _)) => {
                            "a view of no resource (a null view of the title's)".to_string()
                        }
                        // (A view in the table is of a resource the title has not released.)
                        Some(View::Shader(r, _)) | Some(View::Unordered(r, _, _)) => {
                            format!("a view of an object, {}", crate::resource::shape(r as crate::object::This))
                        }
                        Some(View::Placed(_, resource, _)) => format!(
                            "a placed view: resource dimension {} {}x{} format {}",
                            resource[0], resource[4], resource[6], resource[8]
                        ),
                        Some(_) => "a view of another kind".to_string(),
                        None => "a view that has ended".to_string(),
                    };
                    let showed = crate::slotfree::nulled(handle, buffer, what, || {
                        let kept =
                            self.kept.get(index as usize).is_some_and(|k| k.lock().unwrap_or_else(|e| e.into_inner()).is_some());
                        let from = match view_at(was as u32, (was >> 32) as u32) {
                            _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                            Some(View::Placed(buffer, resource, desc)) => {
                                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                format!(
                                    "a placed view (buffer {buffer}, resource dimension {}, view dimension {}) at {at:#x}, \
                                     a mip handle {}",
                                    resource[0],
                                    desc[1],
                                    crate::mips::is_handle(at)
                                )
                            }
                            Some(View::Shader(_, desc)) => {
                                format!("a view of an object, view dimension {:?}", desc.map(|d| d[1]))
                            }
                            Some(_) => "a view of another kind".to_string(),
                            None => "a view that has ended".to_string(),
                        };
                        format!(
                            "by {by:?}{}, made from {from}; a host resource kept {kept}; its null reason before {}",
                            if again { " (made again)" } else { "" },
                            self.null_why(index)
                        )
                    });
                    // The texture the slot lets go of with this null
                    // (`crate::host::let_go_at_null`).
                    let kept = self
                        .kept
                        .get(index as usize)
                        .and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).clone());
                    if let (Some(showed), Some(texture)) = (showed, kept) {
                        crate::host::let_go_at_null(&texture, index, handle, &showed, || {
                            use windows::core::Interface;
                            let mut first = Vec::new();
                            let mut n = 0;
                            for (i, k) in self.kept.iter().enumerate() {
                                if i != index as usize
                                    && k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|k| k.as_raw() == texture.as_raw())
                                {
                                    n += 1;
                                    if first.len() < 8 {
                                        first.push(i as u32);
                                    }
                                }
                            }
                            (n, first)
                        });
                    }
                }
                self.clear_stale(&mut made, index);
                crate::texevents::not_shown(handle);
            } else {
                if for_draw || (by == By::Drain && self.amd) {
                    // A deferred view can have a stride or CBV marker even
                    // when it never got a made key or a retained resource.
                    self.note_buffer(index, None);
                }
                if !for_draw {
                    crate::texevents::not_held(handle);
                }
            }
            return (Mirrored::Resolved(None), None);
        };
        let mut watched = None;
        // The words the slot was made from, copied into it while it shows a
        // texture released since: they name the one placed there now
        // (`super::copied_view_remake`).
        let stale = !again
            && !for_draw
            && made.get() == key
            && super::copied_view_remake()
            && crate::texevents::placed_again(handle);
        if stale {
            super::placed_again_made(handle, "its record was copied again");
        }
        let again = again || stale;
        if !again && made.get() == key {
            // The title wrote back the view the slot shows: a hold of the
            // slot for another record is over.
            if !for_draw {
                crate::texevents::record_as_made(handle);
            }
        } else {
            // A record of `crate::texevents` whose texture's copy may not
            // have run before a list that reads this slot: the slot keeps
            // showing the same texture at its old levels until it has
            // (`crate::texevents::hold`; made then by the drain).
            let event = crate::texevents::takes(&view);
            let mut making = None;
            // (What the registry had for the record when that was decided:
            // the slot is made of it.)
            let mut judged = None;
            let mut res_buffer_bytes = None;
            let mut is_buffer = false;
            if event {
                match crate::texevents::hold(handle, key, &view, for_draw) {
                    crate::texevents::Hold::Keep => {
                        // Made again and kept: the slot shows what it was
                        // made of from this record, which names another
                        // texture now; the making that ends the hold makes
                        // it ([`REMADE_AWAY`]).
                        if again && made.get() == key {
                            made.set(REMADE_AWAY);
                            let ready = &self.made_ready[index as usize];
                            if ready.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                                ready.store(0, std::sync::atomic::Ordering::Release);
                            }
                            if let Some(slot) = self.sampler_made.get(index as usize)
                                && slot.load(std::sync::atomic::Ordering::Relaxed) != 0
                            {
                                slot.store(0, std::sync::atomic::Ordering::Relaxed);
                            }
                            #[cfg(feature = "diagnostics")]
                            super::RECORDS[super::REMADE_KEPT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        return (Mirrored::Resolved(Some(view)), None);
                    }
                    crate::texevents::Hold::Make(m, found) => (making, judged) = (m, Some(found)),
                }
            } else {
                // Resolve `resource::buffer_bytes` once and share it across
                // `is_buffer`, `null_kind_with`, `note_buffer_with`, and
                // `watched_from_found` (cutting 3-4 redundant lookups per
                // buffer write or heap-pass slot).
                res_buffer_bytes = match &view {
                    View::Shader(r, _) | View::Unordered(r, _, _) => {
                        crate::resource::buffer_bytes(*r as crate::object::This).map(|(data, width)| (data as usize, width))
                    }
                    _ => None,
                };
                is_buffer = match &view {
                    View::Shader(..) | View::Unordered(..) => res_buffer_bytes.is_some(),
                    _ => view.is_buffer(),
                };
                // A record that is not the registry's (a buffer view, a
                // structure view, another texture's): the slot shows no
                // texture of the registry from here on, and a hold of it
                // is over. (A buffer view in a slot made from nothing, as
                // buffer views written are, showed no texture: the registry
                // is not asked.)
                if is_buffer && made.get() == 0 {
                    crate::texevents::not_held(handle);
                } else {
                    crate::texevents::not_shown(handle);
                }
            }
            let res_is_buffer = (!event).then_some(res_buffer_bytes.is_some());
            // Clear an old stride before a texture replaces the buffer.
            // Publish a live stride only after installing the new view: on
            // Radeon, and with the mirror (`LARP_OPT_VIEW_MIRROR`), so no
            // wave reads a texture still in the slot as a buffer (ordering
            // from larp-more-better v0.6.1, GPL-3.0-or-later).
            let elements = view_elements(&view);
            let publish_late = (self.amd || self.mirror.is_some())
                && (matches!(view, View::Constant(..)) || elements.is_some());
            if !publish_late {
                self.note_buffer_with(index, Some((&view, by)), elements, res_is_buffer);
            }
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture gets its copy (`super::make_waiting`), or
            // here when a draw reads the slot through a table. One the
            // title fills and has stated written does not wait: the copy
            // is made here, and its making queues its fill from the
            // statement ahead of the next submission's lists
            // (`crate::texevents` `object_made`); until then the copy holds
            // the zeros a null slot reads. Not inside a submission's drain,
            // whose lists that fill would be sent behind: there the slot
            // waits and the next submission makes copy and slot
            // (`super::stated_late`).
            let waiting = if for_draw || is_buffer { None } else { view.waiting_texture() };
            let waiting = waiting.filter(|&texture| {
                let object = texture as crate::object::This;
                if !crate::resource::title_fills(object) || !crate::texevents::object_told(object) {
                    return true;
                }
                if by == By::Drain {
                    super::stated_late(texture);
                }
                #[cfg(feature = "diagnostics")]
                super::MAKINGS[if by == By::Drain { super::COPY_LEFT_BY_DRAIN } else { super::COPY_AT_WRITE }]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                by == By::Drain
            });
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
                // A statement recorded between the question above and the
                // slot's waiting found no slot to make the copy for
                // (`crate::texevents` `feed`): asked again now that the
                // slot waits, and the next submission makes the copy.
                let object = texture as crate::object::This;
                if by != By::Drain && crate::resource::title_fills(object) && crate::texevents::object_told(object) {
                    super::stated_late(texture);
                }
            }
            let later = !for_draw && (is_buffer || waiting.is_some());
            // `LARP_BUFFER_AHEAD`: a buffer view written now is made at its
            // first draw, which finds (or makes) its host copy then. Its
            // memory is handed to the background maker now, so the draw
            // thread finds the copy made (handed after the slot's lock).
            let ahead = if later && waiting.is_none() && crate::bufahead::on() { ahead_range(&view) } else { None };
            let sampler_slot = self.sampler_made.get(index as usize);
            if let Some(slot) = sampler_slot
                && slot.load(std::sync::atomic::Ordering::Relaxed) != 0
            {
                slot.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            let ready = &self.made_ready[index as usize];
            if ready.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                ready.store(0, std::sync::atomic::Ordering::Release);
            }
            let mut publication = Ok(if later { 0 } else { key });
            #[cfg(feature = "diagnostics")]
            let _making = for_draw.then(|| {
                drawstat::add(drawstat::MADE_BUFFERS, u64::from(is_buffer));
                drawstat::span(drawstat::MADE, drawstat::MADE_T)
            });
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews as n;
                n::clear();
                n::path(if for_draw { n::PATH_DRAW } else { n::PATH_WRITTEN });
            }
            // Check duplicate-null elision before `write_cpu` clears
            // `null_kind[index]` so steady-state deferred buffer writes leave
            // both `null_kind` and `slot_null_kind` cache lines clean.
            let prev_made = made.get();
            let null_kind = if later && !self.sampler {
                null_kind_with(&view, |_| res_buffer_bytes.is_some())
            } else {
                NULL_KIND_OTHER
            };
            let elided = later && !self.sampler && elides_null(null_kind, self.null_kind_of(index), prev_made, again);
            let mut made_found = None;
            let (kept, paging) = if later {
                if !elided {
                    let _ = self.write_cpu(index);
                }
                (None, None)
            } else {
                let at = self.write_cpu(index);
                // A texture still paging in leaves the slot for later.
                let capture = PagingCapture::arm();
                // With the bytes a raw buffer view begins early by.
                let kept = if let Some(title) = super::structure_address(&view) {
                    // A structure view: the host top level at its address
                    // (`crate::rt`, programs that pick it from the heap), its
                    // shift the mark those programs trace only a slot with.
                    crate::rt::show(handle, title, at)
                        .map(|k| (Some(KeptResource::from(k)), larp_shader::emit::SHIFT_STRUCTURE, 0u8))
                } else if let Some(found) = judged {
                    // A placed texture of the registry (every such record was
                    // judged above): the texture `crate::texevents::hold` found
                    // for it, under which it noted the slot in the same step,
                    // so a mip handle's exchange or a release after the
                    // judgement finds the slot and acts on it once this making
                    // lets the lock go.
                    let event = make_event_found(at, found.take(), batch.and_then(|b| b.cache.as_mut()));
                    match (&event, making) {
                        // No entry for it yet: the slot reads null and is not
                        // counted made, so the record's event, which writes
                        // the same words, makes it. (Or the texture could not
                        // be shown.) It shows nothing of the registry.
                        (None, _) => {
                            publication = Ok(0);
                            crate::texevents::unshown(handle);
                        }
                        (Some(_), Some(m)) => crate::texevents::slot_made(m),
                        (Some(_), None) => {}
                    }
                    event.map(|(kept, _, shape)| (kept, 0, shape))
                } else {
                    match make_inner(&view, at) {
                        Ok(Some((kept, shift, shape, found))) => {
                            if want_watched {
                                made_found = found;
                            }
                            Some((kept, shift, shape))
                        }
                        Ok(None) => None,
                        Err(error) => {
                            publication = Err(error);
                            None
                        }
                    }
                };
                (kept, capture.finish())
            };
            if paging.is_some()
                && let Ok(key) = &mut publication
            {
                // Not made: the record makes it again once it is resident.
                *key = 0;
            }
            let (stand_in, fallback_shape) = if elided {
                (None, null_kind_shape(null_kind))
            } else if kept.is_none() && !self.sampler {
                let at = self.shadow.as_ref().map_or_else(|| self.cpu(index), |shadow| shadow.at(index));
                neutral_for(&view, at)
            } else {
                (None, 0)
            };
            if !elided {
                self.publish_slot(index);
                if null_kind != NULL_KIND_OTHER
                    && let Some(kind) = self.null_kind.get(index as usize)
                {
                    kind.store(null_kind, std::sync::atomic::Ordering::Relaxed);
                }
            }
            // A shader view the title placed at an object's memory, made
            // at its write.
            #[cfg(feature = "diagnostics")]
            if by == By::Write && !event && matches!(&view, View::Placed(false, resource, _) if resource[0] != 1) {
                use std::sync::atomic::Ordering::Relaxed;
                super::MAKINGS[super::PLACED_AT_WRITE].fetch_add(1, Relaxed);
                if kept.is_none() {
                    super::MAKINGS[super::PLACED_AT_WRITE_NULL].fetch_add(1, Relaxed);
                }
            }
            let shift = kept.as_ref().map_or(0, |k| k.1);
            let shape = kept.as_ref().map_or(fallback_shape, |k| k.2);
            let slot_null = kept.as_ref().map_or(NULL_KIND_OTHER, |k| made_null_kind(&view, k.2));
            let kept = kept.map(|k| k.0);
            // A title slot keeps why it reads nothing for the draws that
            // read it later; a texture not copied yet is copied by then.
            #[cfg(feature = "diagnostics")]
            self.set_null_why(index, Some(crate::nullviews::last()).filter(|&w| w != crate::nullviews::NOT_FILLED).unwrap_or(0));
            let displaced = self.replace_kept(index, kept.flatten().or(stand_in.map(KeptResource::from)));
            self.set_slot_shape(index, shape);
            if let Some(sk) = self.slot_null_kind.get(index as usize)
                && sk.load(std::sync::atomic::Ordering::Relaxed) != slot_null
            {
                sk.store(slot_null, std::sync::atomic::Ordering::Relaxed);
            }
            // Write shift after `replace_kept` so `set_shift` and
            // `note_buffer_with` (both write-combined stores) are not
            // separated by `self.kept[index]`'s LOCK instruction.
            self.set_shift(index, shift);
            if publish_late {
                // The descriptor before its stride. The slotfree fence
                // protects reuse by the GPU, including writes to
                // write-combined mappings.
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                self.note_buffer_with(index, Some((&view, by)), elements, res_is_buffer);
            }
            if let (Some(slots), Ok(key)) = (&self.ready_slots, &publication)
                && *key != 0
                && *key != REMADE_AWAY
            {
                // Listed before it is published: a sweep that finds the key
                // published finds the slot listed.
                let made_ready = &self.made_ready;
                slots.note(*key, index, |at| {
                    made_ready.get(at as usize).map_or(0, |r| r.load(std::sync::atomic::Ordering::Relaxed))
                });
            }
            publish_mirror_key(&mut made, ready, &self.changed, index, publication);
            let paged = paging.is_some();
            match paging {
                Some(Some(fence)) => queue_paging_slot((self.paging_id, index), handle, fence),
                // Overwritten: an earlier wait for paging is over.
                None if paging_slots_waiting() => {
                    remove_paging_slot((self.paging_id, index), None);
                }
                _ => {}
            }
            if let Some(slot) = sampler_slot
                && matches!(view, View::Sampler(_) | View::ConsoleSampler(_))
            {
                slot.store(made.get(), std::sync::atomic::Ordering::Release);
            }
            // The descriptor, its hold and both fast paths are now published.
            // Keep the old reference locally until after unlocking, so neither
            // the retirement queue nor a final COM release blocks this stripe.
            drop(made);
            if let Some(old) = displaced {
                old.retire();
            }
            if let Some((address, len)) = ahead {
                hand_ahead(address, len);
            }
            if publication.is_err() && by == By::HeapPass {
                // Drop any old pick. Looking up the copy again here could
                // associate a new upload with the neutral descriptor.
                return (Mirrored::Resolved(None), None);
            }
            if want_watched && !paged {
                watched = watched_from_found(&view, made_found, res_buffer_bytes);
            }
        }
        (Mirrored::Resolved(Some(view)), watched)
    }

    /// Skips the heap's making lock when the sampler already shows this record.
    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn mirror_sampler_fast(&self, index: u32, handle: u64) {
        if let Some(slot) = self.sampler_made.get(index as usize) {
            let [tag, i, generation] = super::read_record::<3>(handle);
            let key = u64::from(generation) << 32 | u64::from(i);
            if tag == VIEW_TAG && key != 0 && slot.load(std::sync::atomic::Ordering::Acquire) == key {
                return;
            }
        }
        let _ = self.mirror(index, handle, false);
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let kept = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner());
        let shown = kept.as_ref()?;
        Some(windows::core::Interface::as_raw(&**shown) == windows::core::Interface::as_raw(buffer))
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        if index >= self.count {
            return None;
        }
        let key = self.made.lock(index).get();
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }

    /// What a shader that picks title slot `index` of this view heap reads
    /// there, in a line (diagnostics, `LARP_DUMP_DRAW_BYTES` `slot@`):
    /// whether the host slot is null (it holds no resource: a null view,
    /// which reads zeros), else the resource it views (dimension, size,
    /// levels, format); the view it was made from, and whether that is the
    /// one the title's slot (`handle`) holds now; why a placed texture view
    /// reads nothing; and for a texture of `crate::texevents` whether its
    /// first copy has drained. As now, on the
    /// thread that records the draw; slots that wait for a texture's host
    /// copy are made at submission (`crate::descriptor::make_waiting`).
    /// What [`HostHeap::describe_pick`] says of title slot `index`, as
    /// numbers to tell a change by (`crate::pickwatch`): the view the host
    /// slot was made from (0 none), the resource it holds (0 none), the
    /// view the title's slot (`handle`) holds now (0 none of ours), and its
    /// texture's state if the registry's (1 its first copy drained, 2 not,
    /// 3 no entry; 0 not the registry's). All 0 with 4 for a slot past the
    /// title's or a sampler heap.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn pick_key(&self, index: u32, handle: Option<u64>) -> (u64, usize, u64, u8) {
        let end = larp_shader::emit::view_title_limit();
        if self.sampler || index >= self.count || (end != 0 && index >= end) {
            return (0, 0, 0, 4);
        }
        let made = if index < self.count { self.made.lock(index).get() } else { 0 };
        let kept = self
            .kept
            .get(index as usize)
            .and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|r| windows::core::Interface::as_raw(&**r) as usize))
            .unwrap_or(0);
        let title = handle.filter(|&h| h != 0).map_or(0, |h| {
            let [tag, i, generation] = super::read_record::<3>(h);
            if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
        });
        let ready = match view_at(title as u32, (title >> 32) as u32).filter(crate::texevents::takes) {
            Some(view) => match crate::texevents::peek_ready(&view) {
                Some(true) => 1,
                Some(false) => 2,
                None => 3,
            },
            None => 0,
        };
        (made, kept, title, ready)
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_pick(&self, index: u32, handle: Option<u64>) -> String {
        use std::fmt::Write as _;
        if self.sampler {
            return "a sampler heap".to_owned();
        }
        // A computed index is clamped to the end of the host's title slots
        // (`larp_shader::emit::view_title_limit`), a null slot.
        let end = larp_shader::emit::view_title_limit();
        if end != 0 && index >= end {
            return format!(
                "CLAMPED: past the host's title slots (they end at {end}; the title's heap has {}): the program reads \
                 the null slot, zeros",
                self.count
            );
        }
        if index >= self.count {
            return format!(
                "past the title's {} slots: one of the host's own (the null slot ends the title's)",
                self.count
            );
        }
        let made = if index < self.count { self.made.lock(index).get() } else { 0 };
        let kept = self.kept.get(index as usize).and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).clone());
        let mut text = String::new();
        match &kept {
            None => text.push_str("NULL (holds no resource: reads zeros)"),
            Some(resource) => {
                // SAFETY: a live resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let _ = write!(
                    text,
                    "holds {:?} {}x{}x{} levels {} format {}",
                    d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0
                );
            }
        }
        // The view in the title's slot now, and the one the host slot was
        // made from.
        let title = handle.filter(|&h| h != 0).map(|h| {
            let [tag, i, generation] = super::read_record::<3>(h);
            (tag == VIEW_TAG).then_some(u64::from(generation) << 32 | u64::from(i))
        });
        match made {
            0 => text.push_str("; made from nothing (never made, left null, or waiting)"),
            key => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; made from {words}");
            }
        }
        match title {
            None => text.push_str("; no title slot"),
            Some(None) => text.push_str("; the title's slot holds no view of ours"),
            Some(Some(key)) if key == made => text.push_str("; the title's slot holds that view"),
            Some(Some(key)) => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; the title's slot holds ANOTHER view: {words}");
            }
        }
        let why = self.null_why(index);
        if why == crate::nullviews::MISMATCH {
            let _ = write!(text, "; {}", crate::nullviews::name(why));
        } else if why != 0 {
            let _ = write!(text, "; reads nothing: {}", crate::nullviews::name(why));
        }
        // How far its texture is filled.
        let current = title.flatten().and_then(|key| view_at(key as u32, (key >> 32) as u32));
        if let Some(view) = current.as_ref().filter(|v| crate::texevents::takes(v)) {
            let _ = write!(
                text,
                "; registry texture: {}",
                match crate::texevents::peek_ready(view) {
                    Some(true) => "first copy drained",
                    Some(false) => "first copy NOT drained",
                    None => "NO entry of that description at its address",
                }
            );
        }
        text
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// Bytes per element of a typed shader view of a buffer, which begins on a
/// whole element of its host buffer; 0 for a raw or a structured one, which
/// may begin at any address on 4 bytes ([`raw_window`]).
fn typed_element(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 || buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        return 0;
    }
    element_size(desc)
}

/// The copy buffer view `view` reads its `[address, address + len)` from:
/// `main`, the one its buffer is found by, or the window of the same bytes
/// it is made on where it begins off an element of `main`
/// (`crate::shadow::on_grid`, as [`buffer_srv_on`] asks it).
fn copy_on_grid(view: &View, main: crate::shadow::Found, address: u64, len: u64) -> crate::shadow::Found {
    let words: Option<&[u32; 10]> = match view {
        View::Shader(_, Some(desc)) => Some(desc),
        View::Placed(false, _, desc) => desc[..10].try_into().ok(),
        _ => None,
    };
    let element = words.map_or(0, |words| typed_element(&srv_desc(words)));
    match crate::shadow::on_grid(&main, address, len, element) {
        Some(window) => crate::shadow::Found::Shared(window),
        None => main,
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    buffer_extent_with_read_end(view, None)
}

/// The title memory whose host copy buffer view `view` reads, for
/// `LARP_BUFFER_AHEAD` ([`crate::bufahead::written`]): a constant view's
/// range, else the whole buffer the view is of ([`buffer_extent`]: what a
/// copy is made for). Adapted from larp-more-better v0.6.3
/// (descriptor/host.rs `ahead_range`, GPL-3.0-or-later).
fn ahead_range(view: &View) -> Option<(u64, u64)> {
    match *view {
        View::Constant(address, size) => Some((address, u64::from(size))),
        _ => buffer_extent(view),
    }
    .filter(|&(address, len)| address != 0 && len != 0)
}

/// Pages of title memory ([`AHEAD_PAGE`]) this thread handed to
/// `LARP_BUFFER_AHEAD` this frame, by a direct-mapped slot: (page + 1,
/// frame). A title's constant ring writes thousands of views a frame into
/// a few buffers; one hand a page a frame is all the maker needs (one copy
/// covers its buffer), and the rest skip its lock.
const AHEAD_PAGE: u32 = 16;
const AHEAD_SLOTS: usize = 256;

thread_local! {
    static AHEAD_HANDED: std::cell::RefCell<[(u64, u64); AHEAD_SLOTS]> =
        const { std::cell::RefCell::new([(0, 0); AHEAD_SLOTS]) };
}

/// Hands `[address, address + len)` to the background maker
/// ([`crate::bufahead::written`]) unless this thread handed its first page
/// this frame ([`AHEAD_HANDED`]).
fn hand_ahead(address: u64, len: u64) {
    if !ahead_is_new(address, crate::frame::current()) {
        return;
    }
    crate::bufahead::written(address, len);
}

/// Whether `address`'s page is new to this thread in `frame` (noted if so).
fn ahead_is_new(address: u64, frame: u64) -> bool {
    let page = address >> AHEAD_PAGE;
    let slot = (page ^ page >> 8) as usize % AHEAD_SLOTS;
    AHEAD_HANDED.with_borrow_mut(|handed| {
        let entry = &mut handed[slot];
        if *entry == (page + 1, frame) {
            return false;
        }
        *entry = (page + 1, frame);
        true
    })
}

fn buffer_extent_with_read_end(view: &View, read_end: Option<u64>) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        // The resource description's width, cut to the buffer it pads
        // (`crate::shadow::view_extent`).
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let read_end = read_end.unwrap_or_else(|| {
                buffer_range(view).map_or(base.saturating_add(width), |(at, len)| at.saturating_add(len))
            });
            Some((base, crate::shadow::view_extent(base, width, read_end)))
        }
        _ => None,
    }
}

pub(crate) type BufferCopy = (crate::shadow::Found, u64, u64);
pub(crate) type WatchedBufferCopy = (Option<BufferCopy>, (u64, u64));

/// Builds the exact [`buffer_copy_watched`] answer from the `found` triple
/// already returned by `make_inner`, avoiding a second `find_in_list` and
/// `resource::buffer_bytes` lookup whenever the view starts inside its buffer
/// extent.
fn watched_from_found(
    view: &View,
    found: Option<(crate::shadow::Found, u64, u64)>,
    res_bytes: Option<(usize, u64)>,
) -> Option<WatchedBufferCopy> {
    let (shadow, base, width) = found?;
    let ((address, len), extent) = buffer_range_and_extent_with(view, |_| res_bytes)?;
    let (ext_base, ext_width) = extent?;
    if ext_base != base || ext_width != width {
        return None;
    }
    if address >= base && address - base < width.max(1) {
        let end = address.saturating_add(len);
        let watch = (base.min(address), base.saturating_add(width.max(1)).max(end));
        let shadow = copy_on_grid(view, shadow, address, len);
        return Some((Some((shadow, address, len)), watch));
    }
    None
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn try_buffer_copy(view: &View) -> MakeResult<BufferCopy> {
    Ok(buffer_copy_watched(view)?.and_then(|(copy, _)| copy))
}

pub(crate) fn buffer_copy(view: &View) -> Option<BufferCopy> {
    try_buffer_copy(view).ok().flatten()
}

/// Computes `(range, extent)` for a buffer view in a single pass, resolving
/// `resource::buffer_bytes` once instead of twice for non-placed views.
fn buffer_range_and_extent_with<B>(
    view: &View,
    buffer_bytes: B,
) -> Option<((u64, u64), Option<(u64, u64)>)>
where
    B: FnOnce(usize) -> Option<(usize, u64)>,
{
    match view {
        View::Shader(r, Some(desc)) => {
            let (data, width) = buffer_bytes(*r)?;
            let base = data as u64;
            let d = srv_desc(desc);
            let element = element_size(&d);
            // SAFETY: a buffer view's union member.
            let buffer = unsafe { d.Anonymous.Buffer };
            let len = u64::from(buffer.NumElements) * element;
            if len == 0 {
                return None;
            }
            Some(((base + buffer.FirstElement * element, len), Some((base, width))))
        }
        View::Unordered(r, _, Some(desc)) => {
            let (data, width) = buffer_bytes(*r)?;
            let base = data as u64;
            let (address, len) = unordered_range(base, desc)?;
            if len == 0 {
                return None;
            }
            Some(((address, len), Some((base, width))))
        }
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().ok()?;
            let (address, len) = if *unordered {
                unordered_range(base, words)?
            } else {
                let d = srv_desc(words);
                let element = element_size(&d);
                // SAFETY: a buffer view's union member.
                let buffer = unsafe { d.Anonymous.Buffer };
                (base + buffer.FirstElement * element, u64::from(buffer.NumElements) * element)
            };
            if len == 0 {
                return None;
            }
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let end = address.saturating_add(len);
            Some(((address, len), Some((base, crate::shadow::view_extent(base, width, end)))))
        }
        _ => None,
    }
}

/// The host copy as [`try_buffer_copy`] gives it, if the view's memory has
/// one, with the title memory `[start, end)` whose host copies decide the
/// answer: the range the view reads together with the whole buffer it is
/// of. While no change of the copies there is told
/// (`super::stage::changed`), the answer stands. `None` for other views and
/// empty ranges.
pub(crate) fn buffer_copy_watched(
    view: &View,
) -> MakeResult<(Option<BufferCopy>, (u64, u64))> {
    let Some(((address, len), extent)) = buffer_range_and_extent_with(view, |r| {
        crate::resource::buffer_bytes(r as crate::object::This).map(|(data, width)| (data as usize, width))
    }) else {
        return Ok(None);
    };
    let end = address.saturating_add(len);
    let watch = extent.map_or((address, end), |(base, width)| {
        (base.min(address), base.saturating_add(width.max(1)).max(end))
    });
    if let Some((base, width)) = extent
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = find_in_list(base, width)?
    {
        let shadow = copy_on_grid(view, shadow, address, len);
        return Ok(Some((Some((shadow, address, len)), watch)));
    }
    let found = find_in_list(address, len)?.map(|shadow| (shadow, address, len));
    Ok(Some((found, watch)))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
pub(super) type Kept = Option<KeptResource>;

pub(crate) type HeldView = (Kept, HeldViewKind);

/// Classify before substituting the fallback. A neutral texture can have
/// both a live resource and exactly the shape requested by the shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldViewKind {
    Made,
    DescribedNull,
    Placeholder,
}

impl HeldViewKind {
    pub(crate) fn resolve<T>(view: &View, made: Option<T>, fallback: impl FnOnce() -> T) -> (Self, T) {
        match made {
            Some(descriptor) => (Self::Made, descriptor),
            None if super::stage::of_nothing(view) || matches!(view, View::Constant(0, _) | View::Constant(_, 0)) => {
                (Self::DescribedNull, fallback())
            }
            None => (Self::Placeholder, fallback()),
        }
    }
}

/// An untyped buffer view (`first`, `count` elements of `element` bytes,
/// `offset` bytes into its host copy: a structured view and its stride, or
/// the title's raw view and 4) as a raw view: its first dword, its dwords,
/// and the bytes (0, 4, 8 or 12) by which it begins before the view's own.
/// Translated shaders read every untyped buffer through raw handles, at
/// `element * stride + offset` for a structured access (the stride from
/// the used-resource entry, or from the table by heap slot for a buffer
/// picked by index), and D3D12 leaves a raw read through a structured view
/// undefined. A raw view must begin on 16 bytes of its buffer
/// (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`); the console's untyped views begin
/// on any dword (the instance culling's index lists begin on 4). So the raw
/// view begins
/// on the 16 bytes at or below the view's start, with as many more dwords,
/// and the shader adds that shift to every byte offset through the slot and
/// takes it from the sizes it reports (`larp_shader::emit::SLOT_SHIFTS`,
/// [`HostHeap::set_shift`]): it reads the view's own bytes, and the ones
/// before them are outside it. `None` where the bytes do not start on 4 or
/// are not whole dwords. A view of no elements has no dwords (and is
/// refused: left null, as the console's descriptor of no records reads
/// nothing).
fn raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
    if element == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(element);
    if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
        return None;
    }
    let shift = start % 16;
    let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
    Some(((start - shift) / 4, dwords, shift as u32))
}

/// A view heap's table of element strides ([`HostHeap::note_buffer_with`]):
/// the dwords shaders read, mapped in write-combined memory, and a RAM shadow
/// of what each slot holds so unchanged values never store to WC memory and
/// stall the next locked instruction (even when `LARP_OPT_VIEW_MIRROR=0`).
pub(crate) struct Strides<B = ID3D12Resource> {
    buffer: B,
    card: *mut u32,
    held: Box<[std::sync::atomic::AtomicU32]>,
}
// SAFETY: `buffer` owns the mapping for as long as `Strides` lives; a slot's
// dword has one writer at a time (under `HostHeap::made.lock(index)`).
unsafe impl Send for Strides<ID3D12Resource> {}
// SAFETY: as above.
unsafe impl Sync for Strides<ID3D12Resource> {}

impl<B> Strides<B> {
    #[cfg(test)]
    pub(super) fn held_for_test(&self, index: u32) -> u32 {
        self.held[index as usize].load(std::sync::atomic::Ordering::Relaxed)
    }

    fn with_len(buffer: B, card: *mut u32, len: usize) -> Self {
        let held = (0..len).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
        Self { buffer, card, held }
    }
}

/// Writes `value` for slot `index` into `strides`'s write-combined mapping
/// only when its RAM shadow (`mirror` when active, else `strides.held`) differs.
/// Returns `true` if a WC store was issued.
#[inline]
pub(super) fn write_stride_with<B>(
    strides: Option<&Strides<B>>,
    mirror: Option<&crate::renderopt::Mirror>,
    index: u32,
    value: u32,
) -> bool {
    let Some(strides) = strides else {
        return false;
    };
    if let Some(mirror) = mirror {
        if index >= larp_shader::emit::SLOT_STRIDES_COUNT || !mirror.stride_changes(index, value) {
            return false;
        }
        // SAFETY: inside the mapping; shaders read it while we write (a dword,
        // either value is one the slot had).
        unsafe { strides.card.add(index as usize).write_volatile(value) };
        return true;
    }
    write_stride(Some(strides), index, value)
}

/// Writes `value` for slot `index` into `strides`'s write-combined mapping
/// only when its RAM shadow differs. Returns `true` if a WC store was issued.
#[inline]
pub(super) fn write_stride<B>(strides: Option<&Strides<B>>, index: u32, value: u32) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let Some((strides, held)) = strides.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
        return false;
    };
    if held.load(Relaxed) == value {
        return false;
    }
    held.store(value, Relaxed);
    // SAFETY: inside the mapping; shaders read it while we write (a dword,
    // either value is one the slot had).
    unsafe { strides.card.add(index as usize).write_volatile(value) };
    true
}

/// A view heap's table of raw view shifts ([`HostHeap::set_shift`]): the
/// dwords shaders read, mapped, and what each of them holds, in memory of
/// ours.
///
/// The mapping is write-combined (the card's memory over the bus, or an
/// upload buffer). A store to it stays in the processor's write-combining
/// buffer, and the next locked instruction waits until that buffer has gone
/// out: the unlock of the lock its maker holds, at every view made. So a
/// dword is stored only when its slot's shift changes, and the table is
/// never read back.
pub(crate) struct Shifts<B = ID3D12Resource> {
    /// Backing resource owning the mapped memory at `card`, kept alive for as
    /// long as any `Arc<Shifts>` (including `stage::REGION`) exists (larp #5488).
    buffer: B,
    card: *mut u32,
    /// The shift each dword holds (0, 4, 8 or 12: `raw_window`).
    held: Box<[std::sync::atomic::AtomicU8]>,
    /// Encoded DXIL SRV/UAV shape currently stored in each slot, for O(1)
    /// Tier-3 descriptor-table verification.
    shape: Box<[std::sync::atomic::AtomicU8]>,
}
// SAFETY: `buffer` owns the mapping for as long as `Shifts` lives; a slot's
// dword has one writer at a time ([`write_shift`]).
unsafe impl Send for Shifts<ID3D12Resource> {}
// SAFETY: as above.
unsafe impl Sync for Shifts<ID3D12Resource> {}

/// Shifts stored to a table, and those its slot held already (diagnostics
/// builds).
#[cfg(feature = "diagnostics")]
static SHIFTS_SET: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl<B> Shifts<B> {
    #[cfg(test)]
    pub(super) fn held_for_test(&self, index: u32) -> u8 {
        self.held[index as usize].load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Over the table mapped at `card`, kept alive by `buffer`:
    /// `SLOT_STRIDES_COUNT` dwords of zero.
    fn new(buffer: B, card: *mut u32) -> Self {
        let held = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        let shape = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        Self { buffer, card, held, shape }
    }
}

/// CPU handles are valid for the lifetime of the owning heap. Staging keeps
/// its own COM reference alongside the visible heap and the shift table.
#[derive(Clone)]
pub(super) struct ViewShadow {
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: usize,
}

impl ViewShadow {
    fn for_heap(
        sampler: bool,
        step: u32,
        create: impl FnOnce() -> windows::core::Result<ID3D12DescriptorHeap>,
    ) -> windows::core::Result<Option<Self>> {
        if sampler {
            return Ok(None);
        }
        let heap = create()?;
        // SAFETY: the returned shadow owns this CPU-only heap.
        let cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart().ptr };
        Ok(Some(Self { _heap: heap, cpu, step: step as usize }))
    }

    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + index as usize * self.step }
    }
}

#[derive(Clone, Copy)]
pub(super) struct StagedTarget<'a> {
    pub visible: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub shadow: &'a ViewShadow,
    pub index: u32,
    pub shifts: Option<&'a Shifts>,
}

impl StagedTarget<'_> {
    fn publish(self, shape: u8) {
        publish_view_descriptor(self.visible, self.shadow.at(self.index));
        write_slot_shape(self.shifts, self.index, shape);
    }
}

/// Creates a raw SRV at the CPU-only `shadow` and publishes it to
/// `visible`, or (no shadow) straight at `visible` (VODKA v0.7.7).
#[inline]
fn write_raw_srv(
    visible: D3D12_CPU_DESCRIPTOR_HANDLE,
    shadow: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    create: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
    publish: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE),
) {
    create(shadow.unwrap_or(visible));
    if let Some(src) = shadow {
        publish(visible, src);
    }
}

/// Copies one CBV/SRV/UAV descriptor from a CPU-only shadow heap to a
/// shader-visible heap slot (spec-legal CPU->GPU copy).
#[inline]
pub(super) fn publish_view_descriptor(
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    src: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let Some(host) = host() else { return };
    // SAFETY: `src` is a live non-shader-visible view slot and `dst` is a live view slot.
    unsafe {
        host.device
            .CopyDescriptorsSimple(1, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
}

/// Records the encoded DXIL SRV/UAV shape currently held at host slot `index`.
#[inline]
pub(super) fn write_slot_shape<B>(shifts: Option<&Shifts<B>>, index: u32, shape: u8) {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(cell) = shifts.and_then(|s| s.shape.get(index as usize))
        && cell.load(Relaxed) != shape
    {
        cell.store(shape, Relaxed);
    }
}

/// Encodes a D3D12 SRV's `(ViewDimension, Format)` into the DXIL shape byte
/// (`1,2,4,5,6,7,10,11`; `0` if unsupported).
fn srv_desc_shape(desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>, texture: Option<&ID3D12Resource>) -> u8 {
    let (dim, _fmt, raw_buf) = if let Some(d) = desc {
        let raw_buf = d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && {
            // SAFETY: ViewDimension == BUFFER.
            let b = unsafe { d.Anonymous.Buffer };
            d.Format == DXGI_FORMAT_R32_TYPELESS && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0
        };
        let typed_buf = d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && !raw_buf && {
            // SAFETY: ViewDimension == BUFFER.
            let b = unsafe { d.Anonymous.Buffer };
            b.StructureByteStride == 0
        };
        if d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && !raw_buf && !typed_buf {
            return 0;
        }
        let fmt = if d.Format == DXGI_FORMAT_UNKNOWN {
            // SAFETY: live texture when Some.
            texture.map_or(d.Format, |t| unsafe { t.GetDesc() }.Format)
        } else {
            d.Format
        };
        (d.ViewDimension, fmt, raw_buf)
    } else if let Some(t) = texture {
        // SAFETY: live texture.
        let rd = unsafe { t.GetDesc() };
        let dim = match rd.Dimension {
            D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                if rd.DepthOrArraySize > 1 {
                    D3D12_SRV_DIMENSION_TEXTURE1DARRAY
                } else {
                    D3D12_SRV_DIMENSION_TEXTURE1D
                }
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                if rd.SampleDesc.Count > 1 {
                    return 0;
                }
                if rd.DepthOrArraySize > 1 {
                    D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                } else {
                    D3D12_SRV_DIMENSION_TEXTURE2D
                }
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE3D => D3D12_SRV_DIMENSION_TEXTURE3D,
            _ => return 0,
        };
        (dim, rd.Format, false)
    } else {
        return 0;
    };
    if raw_buf {
        return 11;
    }
    match dim {
        D3D12_SRV_DIMENSION_TEXTURE1D => 1,
        D3D12_SRV_DIMENSION_TEXTURE2D => 2,
        D3D12_SRV_DIMENSION_TEXTURE3D => 4,
        D3D12_SRV_DIMENSION_TEXTURECUBE => 5,
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY => 6,
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => 7,
        D3D12_SRV_DIMENSION_BUFFER => 10,
        _ => 0,
    }
}

/// What marks a slot's recorded shape ([`HostHeap::slot_shape`]) as an
/// unordered access view: the bit, with the DXIL shape (`1,2,4,6,7,10,11`)
/// below it.
pub(crate) const UAV_SHAPE: u8 = 0x40;

fn uav_desc_shape(desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>, texture: &ID3D12Resource) -> u8 {
    let dim = match desc {
        Some(d) => d.ViewDimension,
        None => {
            // SAFETY: a live texture.
            let rd = unsafe { texture.GetDesc() };
            let array = rd.DepthOrArraySize > 1;
            match rd.Dimension {
                D3D12_RESOURCE_DIMENSION_TEXTURE1D if array => D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
                D3D12_RESOURCE_DIMENSION_TEXTURE1D => D3D12_UAV_DIMENSION_TEXTURE1D,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D if rd.SampleDesc.Count > 1 => return 0,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D if array => D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D => D3D12_UAV_DIMENSION_TEXTURE2D,
                D3D12_RESOURCE_DIMENSION_TEXTURE3D => D3D12_UAV_DIMENSION_TEXTURE3D,
                _ => return 0,
            }
        }
    };
    uav_dimension_shape(dim)
}

pub(crate) fn uav_dimension_shape(dim: D3D12_UAV_DIMENSION) -> u8 {
    UAV_SHAPE
        | match dim {
            D3D12_UAV_DIMENSION_TEXTURE1D => 1,
            D3D12_UAV_DIMENSION_TEXTURE2D => 2,
            D3D12_UAV_DIMENSION_TEXTURE3D => 4,
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY => 6,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => 7,
            _ => return 0,
        }
}

pub(crate) fn shape_uav_dimension(shape: u8) -> D3D12_UAV_DIMENSION {
    match shape & 0x3F {
        1 => D3D12_UAV_DIMENSION_TEXTURE1D,
        4 => D3D12_UAV_DIMENSION_TEXTURE3D,
        6 => D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
        7 => D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        _ => D3D12_UAV_DIMENSION_TEXTURE2D,
    }
}

// Shrink reservations before single-slot requests can fragment the last
// available bundle runs. Never move the boundary of the guest view heap.
fn batch_size(min: u32, preferred: u32, free: u32, capacity: u32) -> u32 {
    // A 48-slot promoted bundle cannot share a 64-slot batch with its
    // successor. Avoid stranding the tail until that list retires.
    if min > preferred / 2 || free <= capacity / 4 {
        min
    } else if free <= capacity / 2 {
        min.max(preferred / 2)
    } else {
        min.max(preferred)
    }
}

/// Host slot `index` of the heap whose table is `shifts` (none: no table)
/// holds a view that begins `shift` bytes early ([`HostHeap::set_shift`]).
/// By the slot's one maker at a time: the thread a staging slot is with, a
/// list's own slot, the title's writer of a slot of its heap.
pub(super) fn write_shift<B>(shifts: Option<&Shifts<B>>, index: u32, shift: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some((shifts, held)) = shifts.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
        return;
    };
    // (A shift past a byte never equals what is held, and is stored.)
    let same = u32::from(held.load(Relaxed)) == shift;
    #[cfg(feature = "diagnostics")]
    SHIFTS_SET[usize::from(same)].fetch_add(1, Relaxed);
    if same {
        return;
    }
    held.store(shift as u8, Relaxed);
    // SAFETY: inside the mapping; shaders read it while we write (a
    // dword, written with the slot's descriptor, which they read at the
    // same time likewise).
    unsafe { shifts.card.add(index as usize).write_volatile(shift) };
}

/// The report's line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(super) fn shifts_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [stored, same] = [0, 1].map(|i| SHIFTS_SET[i].swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  raw view shifts per frame: {stored:.0} stored to the heap's table, {same:.0} left as the slot's shift was already"
    );
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run.
fn buffer_view_ok(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
    uav: bool,
) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
        && (raw || stride > 0 || {
            let required = if uav {
                D3D12_FORMAT_SUPPORT1_BUFFER | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW
            } else {
                D3D12_FORMAT_SUPPORT1_BUFFER
            };
            format_support(format).contains(required)
        })
}

/// How many of `count` elements of `element` bytes from `first` on lie in
/// `width` bytes: the console lets a view reach past its buffer's end, the
/// host refuses one (and the slot was left null: every read of it zero). A
/// view with no element inside keeps its count (and is refused).
/// Bytes a typed buffer view reaches past the last element the title gave
/// it, within its host copy ([`elements_inside`] still bounds it there; owned
/// copies are whole 64 KiB; larp #5522 — fixes stale fog/cloud tiles in open sky).
pub(crate) const VIEW_SLACK: u64 = 4096;

/// `count` elements of `element` bytes, and [`VIEW_SLACK`] bytes more.
fn with_slack(count: u32, element: u64) -> u32 {
    if element == 0 || count == 0 {
        return count;
    }
    count.saturating_add(u32::try_from(VIEW_SLACK / element).unwrap_or(0))
}

fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    match u32::try_from(room) {
        Ok(0) | Err(_) => count,
        Ok(room) => count.min(room),
    }
}

/// Diagnostics: a buffer view left null, and why (one of [`buffer_null`],
/// named as `crate::nullviews` names it). Told at each doubling of the
/// distinct views of a kind.
fn left_null(_why: u8, _unordered: bool, _address: u64, _len: u64, _element: u64, _first: u64) {
    #[cfg(feature = "diagnostics")]
    {
        type Seen = std::collections::BTreeMap<(u8, bool, u64), std::collections::HashSet<(u64, u64)>>;
        static SEEN: Mutex<Seen> = Mutex::new(Seen::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let views = seen.entry((_why, _unordered, _element)).or_default();
        if views.insert((_address, _len)) && views.len().is_power_of_two() {
            tracing::warn!(
                views = views.len(),
                unordered = _unordered,
                element = _element,
                first = _first,
                len = _len,
                address = format_args!("{_address:#x}"),
                "buffer views left null: {}",
                crate::nullviews::name(_why)
            );
        }
    }
}

/// Why a buffer view's host slot reads nothing, as `crate::nullviews`
/// counts it (its names there): no host copy of its memory; a typed view
/// not on an element of its copy, the copy a buffer of its own; the same
/// in the fed heap, with no buffer of those bytes on the
/// element's grid (`crate::shadow::Shadow::on_element`); a typeless typed view of channels under
/// 32 bits; no element; no element inside the copy; a raw view the host
/// refuses; another view the host refuses (format, stride); unordered
/// access to a copy shaders cannot write. Then two that are not made by
/// [`make`]: a structured view made structured as its bytes do not start
/// on 16 of its copy, which is not null but read through raw handles
/// (`crate::nullviews::MISMATCH`); a root view not on 16 bytes whose
/// program adds no bias to its offsets (`crate::draw`, root SRVs).
pub(crate) mod buffer_null {
    pub(crate) const NO_COPY: u8 = 10;
    pub(crate) const OFF_ELEMENT: u8 = 11;
    pub(crate) const OFF_ELEMENT_NO_ALIAS: u8 = 12;
    pub(crate) const TYPELESS: u8 = 13;
    pub(crate) const NO_ELEMENTS: u8 = 14;
    pub(crate) const PAST_END: u8 = 15;
    pub(crate) const RAW_REFUSED: u8 = 16;
    pub(crate) const REFUSED: u8 = 17;
    pub(crate) const NOT_WRITABLE: u8 = 18;
    #[cfg(feature = "diagnostics")]
    pub(crate) const STRUCTURED_OFF_16: u8 = 19;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ROOT_OFF_16: u8 = 20;
}

/// Diagnostics: why the buffer view being made reads nothing
/// (`crate::nullviews`, one of [`buffer_null`]), counted for the path
/// making it.
fn null_buffer(_why: u8) {
    #[cfg(feature = "diagnostics")]
    crate::nullviews::made_null(_why);
}

/// A buffer view of the title's `[address, address + len)` is left null, as
/// the memory has no host copy: its shaders read zeros. Counted, and said
/// at 1, 2, 4, 8 ...; the title's views of no memory are left out.
#[cold]
fn no_copy(address: u64, len: u64, unordered: bool) {
    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    null_buffer(buffer_null::NO_COPY);
    if !crate::shadow::in_null_page(address) && let Some(n) = crate::nth_said(&TIMES) {
        tracing::warn!(
            n,
            address = format_args!("{address:#x}"),
            len,
            unordered,
            "buffer view: its memory has no host copy, left null (said at 1, 2, 4, 8 ...)"
        );
    }
}

/// A typed buffer view of the title's `[address, address + len)` is left
/// null, as `address` is not on an element (`element` bytes) of the memory's
/// host copy `shadow`, nor of a buffer on another grid
/// (`crate::shadow::Shadow::on_element`: none serves 8-byte elements on 4
/// bytes): its shaders read zeros for as long as the title's buffer lies
/// there. Counted, and said at 1, 2, 4, 8 ....
#[cold]
fn off_element(shadow: &crate::shadow::Shadow, address: u64, len: u64, format: i32, element: u64, unordered: bool) {
    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if let Some(n) = crate::nth_said(&TIMES) {
        tracing::warn!(
            n,
            address = format_args!("{address:#x}"),
            len,
            offset = shadow.offset(address),
            format,
            element,
            unordered,
            fed = shadow.fed(),
            uploaded = shadow.uploaded(),
            grids = shadow.has_grids(),
            "buffer view: not on an element of its host copy, left null (said at 1, 2, 4, 8 ...)"
        );
    }
}

/// Whether a structured view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) is left structured by
/// [`raw_window`] for its start alone: whole dwords, but not starting on
/// 16 bytes.
#[cfg(feature = "diagnostics")]
fn structured_off_16(offset: u64, first: u64, count: u32, stride: u32) -> bool {
    let bytes = u64::from(count) * u64::from(stride);
    stride != 0
        && bytes.is_multiple_of(4)
        && u32::try_from(bytes / 4).is_ok()
        && first
            .checked_mul(u64::from(stride))
            .and_then(|b| b.checked_add(offset))
            .is_some_and(|start| !start.is_multiple_of(16))
}

/// Diagnostics: a buffer view made (`crate::nullviews::BUFFER_HOW`), from
/// the title's description `title` with `format`: as a raw view from the
/// 16 bytes at or below an untyped view's bytes, by the bytes it begins
/// early (`shift`, see `raw_window`), a structured view's and the title's
/// raw view's apart; else by the description. A structured view left
/// structured for its start alone (none is: `raw_window` takes any start on
/// 4) is noted as read through raw handles (`crate::nullviews::MISMATCH`)
/// for the stage that reads it.
#[cfg(feature = "diagnostics")]
fn made_how(unordered: bool, format: DXGI_FORMAT, title: (u64, u32, u32, bool), shift: Option<u32>, offset: u64) {
    use crate::nullviews as n;
    let (first, count, stride, title_raw) = title;
    let how = if let Some(shift) = shift {
        let by = (shift / 4) as usize;
        if title_raw { n::HOW_RAW + by } else { n::HOW_STRUCTURED_RAW + by }
    } else if format == DXGI_FORMAT_UNKNOWN && stride > 0 {
        if structured_off_16(offset, first, count, stride) {
            n::made(n::MISMATCH);
            n::HOW_STRUCTURED_OFF_16
        } else {
            n::HOW_STRUCTURED_OTHER
        }
    } else {
        n::HOW_TYPED
    };
    n::BUFFER_HOW[usize::from(unordered)][how].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Diagnostics: which refusal of [`buffer_view_ok`] a view met.
fn refusal(format: DXGI_FORMAT, first: u64, count: u32, raw: bool, unit: u64, width: u64) -> u8 {
    use buffer_null as w;
    let f = format.0 as u32;
    if count == 0 {
        w::NO_ELEMENTS
    } else if first.saturating_mul(unit.max(1)) >= width {
        w::PAST_END
    } else if raw {
        w::RAW_REFUSED
    } else if f != 0 && crate::resource::family(f) == f && crate::resource::family(f + 1) == f {
        w::TYPELESS
    } else {
        w::REFUSED
    }
}

/// The typed format a typed shader view of a typeless format is made in,
/// for the typeless formats of 32-bit channels (R32G32B32A32, R32G32B32,
/// R32G32, R32): its float one. The host takes no typeless typed view;
/// translated shaders declare every typed buffer they read with float
/// channels (`larp-shader` `emit/lower.rs`, `buffer_load_format_*`),
/// and a load of 32-bit channels converts nothing whatever the number
/// format, so the float format gives the shader the title's bits as any
/// of the family would. Narrower typeless formats (whose number format
/// changes the values) are left refused.
fn typeless_as_float(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_TYPELESS => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        _ => return None,
    })
}

/// Ok(None) allows a fallback for this bind. An upload failure aborts it.
type MakeResult<T> = Result<Option<T>, UploadUnavailable>;
type MadeView = (Kept, u32, u8, Option<BufferCopy>);

// Per-list weak copy memo from larp-more-better v0.6.3 (GPL-3.0-or-later).
fn parse_copy_memo(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v.eq_ignore_ascii_case("0")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")),
    }
}

/// Whether per-list thread-local buffer copy memoization (`find_in_list`)
/// is enabled (`LARP_COPY_MEMO`, default on; `0`/`off`/`false`/`no` disables).
pub(crate) fn copy_memo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_copy_memo(std::env::var("LARP_COPY_MEMO").ok().as_deref());
        tracing::info!(
            on,
            "descriptor: per-list weak shadow copy memo (LARP_COPY_MEMO, default on; 0 disables)"
        );
        on
    })
}

/// Slots in a thread's per-list shadow lookup memo ([`CopyMemo`]): 8,192
/// (2^13) so a dense heap pass or gunfight bind with 5,000+ buffer ranges
/// keeps high hit rates without thrashing while fitting in L2 (~256 KiB).
const LIST_MEMO_BITS: u32 = 13;
const LIST_MEMO_SLOTS: usize = 1 << LIST_MEMO_BITS;

/// Per-list shadow lookup cache with bounded linear probing, invalidated whenever the active
/// list, shadow stage sequence (`crate::descriptor::stage::seq`), or frame
/// counter (`crate::frame::current`) advances.
///
/// Stores `Weak<T>` rather than `Arc<T>` so thread-local slots never elevate
/// `Arc::strong_count` above 1 or pin idle streaming windows across threads
/// when a command list is closed or reset on another thread.
struct CopyMemo<T> {
    list: usize,
    seq: u64,
    frame: u64,
    slots: Vec<Option<(u64, u64, std::sync::Weak<T>)>>,
    /// Indices inserted since the last `clear`, keeping invalidation O(filled)
    /// for small draws instead of sweeping all 8,192 slots. Falls back to a
    /// full sweep when half the slots have been used.
    occupied: Vec<u16>,
}

impl<T> Default for CopyMemo<T> {
    fn default() -> Self {
        Self { list: 0, seq: 0, frame: 0, slots: Vec::new(), occupied: Vec::new() }
    }
}

impl<T> CopyMemo<T> {
    fn clear(&mut self) {
        if self.occupied.len() >= LIST_MEMO_SLOTS / 2 {
            self.slots.iter_mut().for_each(|s| *s = None);
        } else {
            for &idx in &self.occupied {
                self.slots[idx as usize] = None;
            }
        }
        self.occupied.clear();
        self.list = 0;
    }

    fn clear_for(&mut self, list: usize) {
        if list == 0 || self.list == list {
            self.clear();
        }
    }

    fn slot_index(address: u64, len: u64) -> usize {
        // Preserve the regular spacing of aligned tables through the
        // multiply. Folding address bits down broke that spacing every
        // 128 KiB, clustering unrelated ranges in the same four probes.
        let h = address.wrapping_add(len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h >> (64 - LIST_MEMO_BITS)) as usize
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_insert_with(
        &mut self,
        list: usize,
        seq_before: u64,
        frame_before: u64,
        address: u64,
        len: u64,
        mut read_seq: impl FnMut() -> u64,
        mut read_frame: impl FnMut() -> u64,
        on_hit: impl FnOnce(&T),
        lookup: impl FnOnce(u64, u64) -> Option<std::sync::Arc<T>>,
    ) -> Option<std::sync::Arc<T>> {
        if self.list != list || self.seq != seq_before || self.frame != frame_before {
            self.clear();
            self.list = list;
            self.seq = seq_before;
            self.frame = frame_before;
        }
        if self.slots.is_empty() {
            self.slots.resize_with(LIST_MEMO_SLOTS, || None);
        }
        // Keep the one-hash primary hit. A few adjacent probes avoid
        // evicting both sides of a collision on every pass over a table.
        // When full, replace the primary without extending the search.
        let home = Self::slot_index(address, len);
        let mut i = home;
        for offset in 0..4 {
            let probe = (home + offset) & (LIST_MEMO_SLOTS - 1);
            let Some((a, l, weak)) = &self.slots[probe] else {
                i = probe;
                break;
            };
            if *a != address || *l != len {
                continue;
            }
            if let Some(arc) = weak.upgrade() {
                // Re-validate stage sequence and frame after upgrading the weak
                // handle: a concurrent stage::changed() between the initial
                // sequence read and the hit can leave the old Arc alive via
                // another list, so Weak::upgrade() alone cannot prove freshness.
                if read_seq() == seq_before && read_frame() == frame_before {
                    on_hit(&arc);
                    return Some(arc);
                }
                self.clear_for(list);
                drop(arc);
                return lookup(address, len);
            }
            // Reuse the occupied position even across repeated evictions.
            // Drop the old allocation, keeping the probe chain intact if
            // lookup fails. An empty Weak never answers a lookup.
            i = probe;
            self.slots[i] = Some((address, len, std::sync::Weak::new()));
            break;
        }
        let found = lookup(address, len)?;
        // Only populate the cache if neither the stage sequence nor the frame
        // advanced while `lookup` ran; otherwise discard stale entries for this
        // list without caching a potentially superseded mapping.
        if read_seq() == seq_before && read_frame() == frame_before {
            if self.occupied.len() < LIST_MEMO_SLOTS / 2 && self.slots[i].is_none() {
                self.occupied.push(i as u16);
            }
            self.slots[i] = Some((address, len, std::sync::Arc::downgrade(&found)));
        } else {
            self.clear_for(list);
        }
        Some(found)
    }
}

thread_local! {
    /// ID of the `HostList` whose draw/dispatch this thread is binding
    /// (`draw::State::bind`), or 0 outside a bind scope.
    static MEMO_LIST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Per-thread weak memo of `crate::shadow::find` lookups scoped to a single
    /// list, stage sequence, and frame.
    static COPY_MEMO: std::cell::RefCell<CopyMemo<crate::shadow::Shadow>> =
        std::cell::RefCell::new(CopyMemo::default());
}

/// RAII guard restoring [`MEMO_LIST`] when a bind scope exits.
/// Holds `None` when `LARP_COPY_MEMO` is disabled so neither entry nor drop
/// touches `MEMO_LIST` TLS.
pub(crate) struct MemoScope(Option<usize>);

impl Drop for MemoScope {
    fn drop(&mut self) {
        if let Some(prev) = self.0 {
            MEMO_LIST.set(prev);
        }
    }
}

#[inline]
fn memo_scope_with(list: usize, enabled: bool) -> MemoScope {
    if !enabled {
        return MemoScope(None);
    }
    MemoScope(Some(MEMO_LIST.replace(list)))
}

/// Scopes [`find_in_list`] lookups on this thread to `list` until dropped.
/// Returns a no-op guard without touching TLS when `LARP_COPY_MEMO` is off.
#[inline]
pub(crate) fn memo_scope(list: usize) -> MemoScope {
    memo_scope_with(list, copy_memo())
}

/// Clears this thread's [`CopyMemo`] if it currently holds entries for `list`
/// (or unconditionally when `list == 0`).
#[inline]
pub(crate) fn clear_list_memo(list: usize) {
    if !copy_memo() {
        return;
    }
    COPY_MEMO.with(|m| m.borrow_mut().clear_for(list));
}

/// Keep Tequila's upload refusal distinct from a missing mapping. Piece
/// addresses use their own ownership lookup and must always take precedence.
#[track_caller]
fn find_in_list(address: u64, len: u64) -> MakeResult<crate::shadow::Found> {
    // Only an enabled memo_scope sets a nonzero list. The configuration
    // is fixed for the process, so no second OnceLock read is needed here.
    let list = MEMO_LIST.get();
    if list == 0 || crate::pieces::holds(address, len) {
        return crate::shadow::try_found(address, len);
    }
    let mut failure = None;
    let found = COPY_MEMO.with(|m| {
        let Ok(mut memo) = m.try_borrow_mut() else {
            return crate::shadow::try_find(address, len);
        };
        let found = memo.get_or_insert_with(
            list, super::stage::seq(), crate::frame::current(), address, len,
            super::stage::seq, crate::frame::current, |shadow| shadow.used_again(),
            |a, l| match crate::shadow::try_find(a, l) {
                Ok(found) => found,
                Err(e) => {
                    failure = Some(e);
                    None
                }
            },
        );
        failure.map_or(Ok(found), Err)
    })?;
    Ok(found.map(crate::shadow::Found::Shared))
}

fn buffer_srv(
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> MakeResult<MadeView> {
    let Some(shadow) = find_in_list(address, len)? else {
        no_copy(address, len, false);
        return Ok(None);
    };
    let Some((on_grid, shift, shape)) = buffer_srv_on(&shadow, address, len, desc, at) else {
        return Ok(None);
    };
    let kept = on_grid.map_or_else(
        || KeptResource::viewing(shadow.buffer.clone(), shadow.offset(address)),
        KeptResource::from,
    );
    Ok(Some((Some(kept), shift, shape, Some((shadow, address, len)))))
}

/// Why a placed shader view of a buffer has no [`fed_bytes`].
pub(super) enum NotFed {
    /// Typed: the title gave it a format.
    Typed,
    /// The buffer it is of, or the bytes it reads, not wholly in the fed
    /// heap (or no heap fed, or before its card buffer is made);
    /// or it reads no bytes.
    Outside,
}

/// The bytes the view `resource`, `desc` reads (a placed shader view of a
/// buffer), their address and length, if the title describes it as raw or
/// structured and its buffer and they lie in the graphics heap fed in the
/// card's memory (`crate::heapfeed`).
///
/// Every title buffer that lies in the fed heap answers with the fed heap's
/// one copy (`crate::shadow`'s lookup: a buffer of the heap shares it,
/// `crate::heapfeed::holding`), made once and kept for the run. The other
/// classes a lookup answers first lie in other reservations of the title's
/// (buffer objects and taken buffers in the write-combined and coherent
/// heaps, the alias pool, the pager's window), and the heap's own title
/// buffer, registered over all of it, holds the view's buffer. So the bytes
/// such a view reads are that copy's, at their place in it, whatever the
/// title registers or releases meanwhile: a list names them by their place
/// in the heap view (`larp_shader::emit::BYTES_IN_HEAP`, `crate::draw`)
/// with no view made and no lookup, and no change can meet them.
///
/// Typed views are left to [`make`]: a shader reads them through a typed
/// handle. The views the title makes at every draw are the raw ones of a
/// table's fill; its
/// address binders' are raw, structured or typed as their caller says.
pub(super) fn fed_bytes(resource: &[u32; 14], desc: &[u32; 16]) -> Result<(u64, u32), NotFed> {
    let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
    let desc_host = srv_desc(words);
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc_host.Anonymous.Buffer };
    // As `buffer_srv_on` tells the untyped views it makes raw (`raw_window`).
    let raw = desc_host.Format == DXGI_FORMAT_R32_TYPELESS && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let structured = desc_host.Format == DXGI_FORMAT_UNKNOWN && b.StructureByteStride > 0;
    if !raw && !structured {
        return Err(NotFed::Typed);
    }
    let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let element = element_size(&desc_host);
    let read = base.checked_add(b.FirstElement.saturating_mul(element)).unwrap_or(u64::MAX);
    let bytes = u64::from(b.NumElements) * element;
    match u32::try_from(bytes) {
        Ok(len)
            if len > 0
                && crate::heapfeed::copy_holding(base, width.max(1)).is_some()
                && crate::heapfeed::holds(read, bytes) =>
        {
            Ok((read, len))
        }
        _ => Err(NotFed::Outside),
    }
}

/// [`buffer_srv`] on `shadow`, the copy of the title buffer `[address,
/// address + len)`: the buffer of the host's on the element grid it was
/// made on instead of the copy's own (a typed view off the copy's elements,
/// `crate::shadow::Shadow::on_element`: the fed heap's heap, or a loose
/// window's heap of its own for stride-12 views — issue #266; or the window
/// `crate::shadow::on_grid` has for it), and the bytes its raw view begins
/// early by.
fn buffer_srv_on(
    shadow: &crate::shadow::Shadow,
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Option<ID3D12Resource>, u32, u8)> {
    use buffer_null as w;
    // Off an element of the copy, with no buffer of it on the element's
    // grid: made on a window of the view's own bytes, from its first element
    // on. Not a view that begins past its buffer's end ([`copy_on_grid`]'s
    // callers bring that window up to date for no such view).
    let element = typed_element(&desc);
    // SAFETY: a buffer view's union member.
    let (first, count) = unsafe { (desc.Anonymous.Buffer.FirstElement, desc.Anonymous.Buffer.NumElements) };
    let window_of_its_own = first
        .checked_mul(element)
        .filter(|&from| from < len.max(1))
        .and_then(|from| Some((address.checked_add(from)?, u64::from(count) * element)))
        .and_then(|(read, bytes)| Some((crate::shadow::on_grid(shadow, read, bytes, element)?, read)));
    let (shadow, address) = match &window_of_its_own {
        Some((window, read)) => {
            desc.Anonymous.Buffer.FirstElement = 0;
            (&**window, *read)
        }
        None => (shadow, address),
    };
    let offset = shadow.offset(address);
    #[cfg(feature = "diagnostics")]
    let title_format = desc.Format;
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let title_raw = desc.Format == DXGI_FORMAT_R32_TYPELESS && structured.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let element = match () {
        () if title_raw => 4,
        () if desc.Format == DXGI_FORMAT_UNKNOWN => structured.StructureByteStride,
        () => 0,
    };
    let window = raw_window(offset, structured.FirstElement, structured.NumElements, element);
    if let Some((first, count, _)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let shift = window.map_or(0, |w| w.2);
    // A typed view of a typeless format: in its float format, if it has one
    // for shaders (`typeless_as_float`).
    // SAFETY: a buffer view's union member.
    let typed = window.is_none() && {
        let b = unsafe { desc.Anonymous.Buffer };
        b.StructureByteStride == 0 && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 == 0
    };
    if typed && let Some(float) = typeless_as_float(desc.Format) {
        desc.Format = float;
        #[cfg(feature = "diagnostics")]
        crate::nullviews::BUFFER_MADE[crate::nullviews::MADE_AS_FLOAT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    // The host buffer the view is made on: the copy, or for a typed view
    // not on an element of it, a buffer of the same bytes on the element's
    // grid where the copy has one (`Shadow::on_element`: the fed heap, or
    // a loose window's heap of its own), with its bytes.
    let mut on_grid: Option<(ID3D12Resource, u64)> = None;
    if window.is_none() {
        let mut start = offset;
        if element == 0 || offset % element != 0 {
            let grid = (element > 0).then(|| shadow.on_element(address, element)).flatten();
            let Some((grid, at, bytes)) = grid else {
                off_element(shadow, address, len, desc.Format.0, element, false);
                let why = match () {
                    () if element == 0 => w::REFUSED,
                    () if shadow.has_grids() => w::OFF_ELEMENT_NO_ALIAS,
                    () => w::OFF_ELEMENT,
                };
                left_null(why, false, address, len, element, buffer.FirstElement);
                null_buffer(why);
                return None;
            };
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews::{BUFFER_MADE, MADE_ON_GRID, MADE_ON_GRID_12};
                BUFFER_MADE[MADE_ON_GRID].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BUFFER_MADE[MADE_ON_GRID_12].fetch_add(u64::from(element == 12), std::sync::atomic::Ordering::Relaxed);
            }
            start = at;
            on_grid = Some((grid, bytes));
        }
        buffer.FirstElement += start / element;
    }
    let width = on_grid.as_ref().map_or_else(|| shadow.host_shape().0, |g| g.1);
    let unit = if window.is_some() { 4 } else { element };
    if window.is_none() {
        buffer.NumElements = with_slack(buffer.NumElements, unit);
    }
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width, false) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = refusal(desc.Format, first, count, raw, unit, width);
        left_null(why, false, address, len, element, first);
        null_buffer(why);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view: the host would refuse it, left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    let on_grid = on_grid.map(|g| g.0).or_else(|| window_of_its_own.as_ref().map(|(window, _)| window.buffer.clone()));
    // The bytes of an element, as `buffer_view_ok` took them.
    let bytes = match () {
        () if raw => 4,
        () if stride > 0 => u64::from(stride),
        () => crate::resource::element(desc.Format.0 as u32).map_or(0, |e| e.0),
    };
    crate::byteviews::srv(&host.device, on_grid.as_ref().unwrap_or(&shadow.buffer), &desc, bytes, at);
    #[cfg(feature = "diagnostics")]
    made_how(
        false,
        title_format,
        (structured.FirstElement, structured.NumElements, structured.StructureByteStride, title_raw),
        window.map(|w| w.2),
        offset,
    );
    let shape = srv_desc_shape(Some(&desc), None);
    Some((on_grid, shift, shape))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> MakeResult<MadeView> {
    buffer_uav_inner(address, len, desc, at, false)
}

fn buffer_uav_inner(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    force_raw: bool,
) -> MakeResult<MadeView> {
    use buffer_null as w;
    let Some(shadow) = find_in_list(address, len)? else {
        no_copy(address, len, true);
        return Ok(None);
    };
    let flags = shadow.host_shape().1;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered buffer view: shaders cannot write its host copy, left null");
        null_buffer(w::NOT_WRITABLE);
        return Ok(None);
    }
    #[cfg(feature = "diagnostics")]
    let title_format = desc.Format;
    // SAFETY: a buffer view's union member.
    #[cfg(feature = "diagnostics")]
    let title = unsafe { desc.Anonymous.Buffer };
    let format = desc.Format;
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let title_raw = format == DXGI_FORMAT_R32_TYPELESS && buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    let untyped = match () {
        () if title_raw => 4,
        () if format == DXGI_FORMAT_UNKNOWN => buffer.StructureByteStride,
        () if force_raw && element > 0 && element <= u64::from(u32::MAX) => element as u32,
        () => 0,
    };
    let window = raw_window(offset, buffer.FirstElement, buffer.NumElements, untyped);
    let shift = window.map_or(0, |w| w.2);
    if let Some((first, count, _)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            off_element(&shadow, address, len, format.0, element, true);
            left_null(w::OFF_ELEMENT, true, address, len, element, buffer.FirstElement);
            null_buffer(w::OFF_ELEMENT);
            return Ok(None);
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let width = shadow.host_shape().0;
    let unit = if window.is_some() { 4 } else { element };
    if window.is_none() {
        buffer.NumElements = with_slack(buffer.NumElements, unit);
    }
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width, true) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = refusal(desc.Format, first, count, raw, unit, width);
        left_null(why, true, address, len, element, first);
        null_buffer(why);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view: the host would refuse it, left null"
        );
        return Ok(None);
    }
    let Some(host) = host() else { return Ok(None) };
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, Some(&shadow.buffer), "as an unordered buffer view");
    #[cfg(feature = "diagnostics")]
    made_how(
        true,
        title_format,
        (title.FirstElement, title.NumElements, title.StructureByteStride, title_raw),
        window.map(|w| w.2),
        offset,
    );
    let kept = KeptResource::viewing(shadow.buffer.clone(), shadow.offset(address));
    let shape = if raw {
        UAV_SHAPE | 11
    } else if stride == 0 {
        UAV_SHAPE | 10
    } else {
        0
    };
    Ok(Some((Some(kept), shift, shape, Some((shadow, address, len)))))
}

/// Whether the mips and slices a view names are ones `texture` has.
/// `words` is the view's description in the host's layout, `at` the dword
/// its union starts on (4 for a shader view, 2 for an unordered access
/// view), `unordered` which of the two it is. The console takes a view of
/// a mip its texture does not have; the host makes a view of memory that
/// is not the texture's, and a shader that reads or writes through it
/// stops the card (under vkd3d-proton an MMU fault and a submission that
/// never ends; breadcrumbs named a dispatch of CS_MinMaxDilate5x5 with
/// seven unordered access views of two 128x512 textures).
pub(crate) fn in_texture(texture: &ID3D12Resource, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    in_texture_desc(&d, words, at, unordered)
}

fn in_texture_desc(d: &D3D12_RESOURCE_DESC, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    let mips = u32::from(d.MipLevels).max(1);
    let depth = u32::from(d.DepthOrArraySize).max(1);
    let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
    let dimension = words[1];
    let ok = if unordered {
        let mip = words[at];
        match dimension {
            // Texture1D, Texture2D.
            2 | 4 => mip < mips,
            // Their arrays.
            3 | 5 => mip < mips && within(words[at + 1], words[at + 2], depth),
            // Texture3D: slices of the mip.
            8 => mip < mips && within(words[at + 1], words[at + 2], (depth >> mip.min(31)).max(1)),
            _ => true,
        }
    } else {
        match dimension {
            // Texture1D, Texture2D, Texture3D, a cube.
            2 | 4 | 8 | 9 => within(words[at], words[at + 1], mips),
            // Texture1D and Texture2D arrays.
            3 | 5 => within(words[at], words[at + 1], mips) && within(words[at + 2], words[at + 3], depth),
            _ => true,
        }
    };
    if !ok {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            tracing::warn!(
                unordered,
                view = ?words,
                width = d.Width,
                height = d.Height,
                depth_or_array = d.DepthOrArraySize,
                mips = d.MipLevels,
                format = d.Format.0,
                "texture view: of a mip or slice its host texture does not have, left null"
            );
        }
    }
    ok
}

/// A view's description as dwords.
pub(crate) fn view_words<T>(desc: &T) -> [u32; 10] {
    let mut words = [0u32; 10];
    let n = std::mem::size_of::<T>().min(40);
    // SAFETY: plain data of at most 40 bytes copied into ten dwords.
    unsafe { std::ptr::copy_nonoverlapping(std::ptr::from_ref(desc).cast::<u8>(), words.as_mut_ptr().cast::<u8>(), n) };
    words
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view in a format the texture was made castable to
/// (`casts`, `crate::formatviews`) keeps it. A view of a typed texture in
/// another format of its family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong
/// (counted by pair in the format views' line).
fn fits(d: &D3D12_RESOURCE_DESC, mut format: Option<&mut DXGI_FORMAT>, unordered: bool, casts: &[u32]) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "texture view: the host does not allow it for its texture, not made"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless && stores(own, unordered);
    }
    if view != own && casts.contains(&view) {
        return stores(view, unordered);
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return stores(own, unordered);
    }
    if family(view) != family(own) {
        crate::formatviews::add(crate::formatviews::N::OtherFamily, 1);
        once!(view, own, "texture view: its format is of another family than its texture's, not made");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        #[cfg(feature = "diagnostics")]
        if view != own {
            crate::formatviews::same_family(own, view);
        }
        *format = d.Format;
        return stores(own, unordered);
    }
    stores(view, unordered)
}

/// Capabilities of one DXGI format on the host device. Standard formats
/// are queried once and shared by the buffer and texture checks.
fn format_support(format: DXGI_FORMAT) -> D3D12_FORMAT_SUPPORT1 {
    use std::sync::OnceLock;
    static FORMATS: [OnceLock<D3D12_FORMAT_SUPPORT1>; 256] = [const { OnceLock::new() }; 256];
    let cached = FORMATS.get(format.0 as usize);
    if let Some(&support) = cached.and_then(OnceLock::get) {
        return support;
    }
    let Some(host) = host() else { return D3D12_FORMAT_SUPPORT1_NONE };
    let query = || {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
        // SAFETY: a plain query into a struct of its size.
        let result = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        };
        if result.is_ok() {
            support.Support1
        } else {
            D3D12_FORMAT_SUPPORT1_NONE
        }
    };
    match cached {
        Some(slot) => *slot.get_or_init(query),
        None => query(),
    }
}

/// Whether an unordered view in `format` can be made (any other view can):
/// a host without typed stores to that format removes the device for one
/// (NVIDIA and B5G5R5A1_UNORM: DXGI_ERROR_INVALID_CALL). Such a view is null
/// instead: its writes are dropped.
fn stores(format: u32, unordered: bool) -> bool {
    if !unordered
        || format_support(DXGI_FORMAT(format as i32))
            .contains(D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW)
    {
        return true;
    }
    once!(format, "unordered texture view: in a format the host cannot store, its writes are dropped");
    false
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, and for a raw buffer view the bytes by which it begins before
/// the title's view (`raw_window`; 0 for any other view), which the slot's
/// entry in its heap's table of shifts must say ([`HostHeap::set_shift`]);
/// or `Ok(None)` if refused. An upload failure must not cache a null.
#[allow(dead_code)]
pub(super) fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<(Kept, u32)> {
    Ok(make_inner(view, at)?.map(|(kept, shift, _, _)| (kept, shift)))
}

fn make_shaped(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<(Kept, u32, u8)> {
    Ok(make_inner(view, at)?.map(|(kept, shift, shape, _)| (kept, shift, shape)))
}

/// [`make_shaped`], forcing buffer UAVs (including typed ones) to be emitted as
/// raw `R32_TYPELESS | D3D12_BUFFER_UAV_FLAG_RAW` views.
fn make_raw_uav(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<(Kept, u32, u8)> {
    match view {
        View::Unordered(resource, _, Some(desc)) => {
            let resource = *resource as crate::object::This;
            if crate::resource::host_resource(resource).is_none()
                && let Some((data, len)) = crate::resource::buffer_bytes(resource)
            {
                return Ok(
                    buffer_uav_inner(data as u64, len, uav_desc(desc), at, true)?
                        .map(|(kept, shift, shape, _)| (kept, shift, shape)),
                );
            }
        }
        View::Placed(true, resource, desc) if !crate::texevents::takes(view) && resource[0] == 1 => {
            if let Some((address, len)) = buffer_extent(view) {
                let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
                return Ok(
                    buffer_uav_inner(address, len, uav_desc(words), at, true)?
                        .map(|(kept, shift, shape, _)| (kept, shift, shape)),
                );
            }
        }
        _ => {}
    }
    make_shaped(view, at)
}

/// [`make`], also returning the buffer view's resolved host copy within
/// `range` (matching `try_buffer_copy`, without repeating the `shadow::found`
/// table lookup when the view's read range starts inside its buffer extent).
pub(super) fn make_resolved(
    view: &View,
    at: StagedTarget<'_>,
    range: Option<(u64, u64)>,
) -> MakeResult<(Kept, u32, Option<super::stage::Resolved>)> {
    let write_at = at.shadow.at(at.index);
    let Some((kept, shift, shape, found)) = make_inner(view, write_at)? else { return Ok(None) };
    let resolved = if let (Some((start, end)), Some((shadow, base, width))) = (range, found)
        && let Some((address, len)) = buffer_range(view)
        && len != 0
    {
        if address >= base && address - base < width.max(1) {
            (base >= start && base.saturating_add(width.max(1)) <= end)
                .then(|| (copy_on_grid(view, shadow, address, len).shared(), address, len))
        } else if address >= start && address.saturating_add(len) <= end {
            // The descriptor is already written. Clear it before dropping
            // its resource if this second lookup aborts staging.
            crate::shadow::try_found(address, len)
                .inspect_err(|_| null_for(view, at))?
                .map(|s| (s.shared(), address, len))
        } else {
            None
        }
    } else {
        None
    };
    at.publish(shape);
    Ok(Some((kept, shift, resolved)))
}

fn make_inner(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<MadeView> {
    let Some(host) = host() else { return Ok(None) };
    let device = &host.device;
    Ok(match view {
        &View::Constant(address, size) => {
            let Some(shadow) = crate::shadow::try_find(address, u64::from(size))? else { return Ok(None) };
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant view: not on 256 bytes on the host, not made"
                );
                return Ok(None);
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            crate::shows::wrote(at, Some(&shadow.buffer), "as a constant view");
            Some((Some(KeptResource::viewing(shadow.buffer.clone(), shadow.offset(address))), 0, 0, None))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                // SAFETY: a live resource. Its immutable description serves
                // both the format and the subresource checks.
                let shape = unsafe { texture.GetDesc() };
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    let own = shape.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::debug!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view: of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(&shape, desc.as_mut().map(|d| &mut d.Format), false, copy.casts()) {
                    return Ok(None);
                }
                if let Some(d) = &desc
                    && !in_texture_desc(&shape, &view_words(d), 4, false)
                {
                    return Ok(None);
                }
                // A list already sent may read the slot: the texture must be
                // resident before its view is there (`crate::residency`).
                if !settle_view(texture) {
                    return Ok(None);
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                crate::shows::wrote(at, Some(texture), "as a shader view of an object");
                let shape = srv_desc_shape(desc.as_ref(), Some(texture));
                Some((Some(texture.clone().into()), 0, shape, None))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                return buffer_srv(data as u64, len, srv_desc(desc), at);
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => Ok(None),
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::debug!(
                        ?resource,
                        view = ?desc,
                        "unordered texture view: of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    // Shaders may write the twin from here on
                    // (`LARP_TWIN_ASKED_GATE`).
                    crate::host::note_twin_asked(windows::core::Interface::as_raw(twin) as usize);
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            // SAFETY: the selected texture or its twin is live.
            let shape = unsafe { texture.GetDesc() };
            if !fits(&shape, desc.as_mut().map(|d| &mut d.Format), true, &[]) {
                return Ok(None);
            }
            if let Some(d) = &desc
                && !in_texture_desc(&shape, &view_words(d), 2, true)
            {
                return Ok(None);
            }
            if !settle_view(texture) {
                return Ok(None);
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            crate::shows::wrote(at, Some(texture), "as an unordered view of an object");
            let shape = uav_desc_shape(desc.as_ref(), texture);
            Some((Some(texture.clone().into()), 0, shape, None))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let raw = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // Serialize creation with live render-scale rewrites and track the
            // unadjusted descriptor so pre-DLSS samplers get updated when
            // DLSS/FSR/XeSS initializes.
            crate::sampler::write_native(at, &raw, || {
                let desc = crate::mip_bias::adjust(raw);
                // SAFETY: a slot of our sampler heap.
                unsafe { device.CreateSampler(&desc, at) };
            });
            Some((None, 0, 0, None))
        }
        View::ConsoleSampler(words) => {
            crate::sampler::write_console(at, words, || {
                let desc = crate::mip_bias::adjust_console(words);
                // SAFETY: a slot of our sampler heap.
                unsafe { device.CreateSampler(&desc, at) };
            });
            Some((None, 0, 0, None))
        }
        View::Placed(unordered, resource, desc) => {
            if crate::texevents::takes(view) {
                return Ok(make_event(view, at).map(|(kept, _, shape)| (kept, 0, shape, None)));
            }
            if let Some(view) = placed_texture_with(view, true) {
                let made = make_inner(&view, at);
                #[cfg(feature = "diagnostics")]
                if matches!(made, Ok(None))
                    && let View::Shader(r, _) = view
                {
                    crate::nullviews::made(if crate::resource::host_resource(r as crate::object::This).is_none() {
                        crate::nullviews::OLD_NO_HOST
                    } else {
                        crate::nullviews::OLD_REFUSED
                    });
                }
                return made;
            }
            const BUFFER: u32 = 1;
            #[cfg(feature = "diagnostics")]
            if !*unordered && resource[0] != BUFFER {
                crate::nullviews::made(crate::nullviews::OLD_NO_RESOURCE);
            }
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(dimension = resource[0], "unordered texture view: of a texture the title placed, not mirrored, not made");
                return Ok(None);
            }
            // The resource description's width, after the alignment, cut
            // to the buffer it pads ([`buffer_extent`]).
            let Some((address, len)) = buffer_extent(view) else { return Ok(None) };
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            return if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at)
            };
        }
    })
}

/// The host view of a placed texture of `crate::texevents`: of its entry's
/// texture, with the view's levels moved to those it holds; with the entry's
/// texture. `None` (a null view): no entry of the view's description at its
/// address, or a view the host refuses.
fn make_event(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>, u8)> {
    make_event_found(at, crate::texevents::lookup(view), None)
}

// Batched texture view remakes (VODKA v0.7.7 B4, GPL-3.0-or-later).
// A translator can rewrite a title shadow slot as soon as its made lock
// is released. Only copy from private CPU descriptors, never from a
// previous destination. The batch owns the scratch even on reentry.
const BATCH_SRVS: u32 = 256;

type SrvKey = (usize, [u32; 10]);

struct CachedSrv {
    cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    shape: u8,
    // Pin the write-once resource so its raw address cannot be recycled.
    _owner: std::sync::Arc<crate::texevents::Hosted>,
}

#[derive(Default)]
pub(super) struct SrvCache {
    scratch: std::cell::OnceCell<Option<ViewShadow>>,
    entries: crate::host::FastMap<SrvKey, CachedSrv>,
}

thread_local! {
    static SPARE_SRVS: std::cell::Cell<SrvCache> = std::cell::Cell::default();
}

/// One batch of remakes (`super::remake_batch`): with more than one slot,
/// the private SRV dedup heap and its cache, kept per thread between batches.
pub(super) struct RemakeBatch {
    /// The batch remakes slots whose texture's first level with bytes
    /// changed (kept for the `crate::texevents::hold` drain reason).
    #[allow(dead_code)]
    force_level_refresh: bool,
    cache: Option<SrvCache>,
}

impl RemakeBatch {
    pub(super) fn new(force_level_refresh: bool, count: usize) -> Self {
        Self {
            force_level_refresh,
            cache: (count > 1).then(|| SPARE_SRVS.try_with(std::cell::Cell::take).unwrap_or_default()),
        }
    }
}

impl Drop for RemakeBatch {
    fn drop(&mut self) {
        if let Some(mut cache) = self.cache.take() {
            cache.entries.clear();
            let _ = SPARE_SRVS.try_with(|spare| spare.set(cache));
        }
    }
}

fn srv_scratch(device: &ID3D12Device) -> Option<ViewShadow> {
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: the global host device lives for the process. The scratch
    // heap is CPU-only and never registered for title or staged writes.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(kind);
        ViewShadow::for_heap(false, step, || device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: BATCH_SRVS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })).ok().flatten()
    }
}

/// Return the shape of the installed SRV. A full or unavailable scratch
/// heap falls back to direct construction. Refused views are never cached.
fn write_batch_srv(
    entries: &mut crate::host::FastMap<SrvKey, CachedSrv>,
    key: SrvKey,
    owner: &std::sync::Arc<crate::texevents::Hosted>,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    scratch: impl FnOnce(u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    create: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<u8>,
    copy: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, bool),
) -> Option<u8> {
    let next = entries.len() as u32;
    let (cached, hit) = match entries.entry(key) {
        std::collections::hash_map::Entry::Occupied(e) => (e.into_mut(), true),
        std::collections::hash_map::Entry::Vacant(e) => {
            let Some(cpu) = (next < BATCH_SRVS).then(|| scratch(next)).flatten() else {
                return create(dst);
            };
            let shape = create(cpu)?;
            (e.insert(CachedSrv { cpu, shape, _owner: owner.clone() }), false)
        }
    };
    copy(dst, cached.cpu, hit);
    Some(cached.shape)
}

/// [`make_event`] of what the registry had for the view when it was read
/// (`crate::texevents` `lookup`; a title slot's making: what
/// `crate::texevents::hold` judged).
fn make_event_found(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    found: Result<(std::sync::Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
    cache: Option<&mut SrvCache>,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>, u8)> {
    let host = host()?;
    let (hosted, words) = match found {
        Ok(found) => found,
        Err(_miss) => {
            #[cfg(feature = "diagnostics")]
            crate::nullviews::made(match _miss {
                crate::texevents::Miss::NoEntry => crate::nullviews::NO_ENTRY,
                crate::texevents::Miss::Other => crate::nullviews::OTHER_DESC,
                crate::texevents::Miss::NoMemory => crate::nullviews::NO_MEMORY,
                crate::texevents::Miss::Creation => crate::nullviews::CREATION,
            });
            return None;
        }
    };
    // (Made here if neither the texture thread nor a drain needed it yet;
    // none: the host had no memory for it.)
    let Some(texture) = hosted.texture(crate::texevents::Maker::Slot) else {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(crate::nullviews::REFUSED);
        return None;
    };
    // Every use (made or copied from the batch's private heap) is counted
    // and settled as a direct making is.
    let prepare = || {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(if hosted.ready() { 0 } else { crate::nullviews::NOT_FILLED });
        settle_view(texture)
    };
    let create = |cpu| {
        let mut desc = srv_desc(&words);
        // SAFETY: the hosted texture stays live through descriptor construction.
        let shape = unsafe { texture.GetDesc() };
        if !fits(&shape, Some(&mut desc.Format), false, &[]) || !in_texture_desc(&shape, &view_words(&desc), 4, false) {
            #[cfg(feature = "diagnostics")]
            crate::nullviews::made(crate::nullviews::REFUSED);
            return None;
        }
        if !prepare() {
            return None;
        }
        // SAFETY: a live texture and a slot of our heap (or the batch's
        // private CPU-only heap).
        unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), cpu) };
        Some(srv_desc_shape(Some(&desc), Some(texture)))
    };
    let shape = if let Some(cache) = cache {
        use windows::core::Interface;
        // Only registry texture SRVs reach here. All ten post-clamp
        // words plus the immutable resource determine srv_desc and fits.
        let key = (texture.as_raw() as usize, words);
        let mut settled = true;
        let shape = write_batch_srv(
            &mut cache.entries, key, &hosted, at,
            |i| cache.scratch.get_or_init(|| srv_scratch(&host.device)).as_ref().map(|s| s.at(i)),
            create,
            |dst, src, hit| {
                if hit {
                    settled = prepare();
                }
                if settled {
                    publish_view_descriptor(dst, src);
                }
            },
        )?;
        if !settled {
            return None;
        }
        shape
    } else {
        create(at)?
    };
    crate::shows::wrote(at, Some(texture), "as a view of a placed texture");
    Some((Some(texture.clone().into()), hosted, shape))
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use); one in another
/// format, of the memory of a texture the host writes, that the pair table
/// casts (`crate::formatviews`), as a view of that texture.
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    placed_texture_with(view, false)
}

/// [`placed_texture`]; `making`: for the making of a slot, counted.
fn placed_texture_with(view: &View, making: bool) -> Option<View> {
    const BUFFER: u32 = 1;
    use crate::formatviews::{N, add};
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    // The registry's views lie where no texture the host writes does
    // (`crate::texevents::takes`): none of them is a cast view.
    if resource[0] == BUFFER || crate::texevents::takes(view) {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
    // The view's format, or the description's if it names none.
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    match crate::resource::cast_at(address, resource, format) {
        Some(Ok((written, copy))) => {
            if making {
                add(N::Views, 1);
                copy.note_cast_view();
            }
            return Some(View::Shader(written as usize, words));
        }
        Some(Err(why)) if making => add(
            match why {
                crate::resource::Left::Shape => N::LeftShape,
                crate::resource::Left::NotCastable => N::LeftNotCastable,
            },
            1,
        ),
        _ => {}
    }
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, words))
}

/// What a use of a texture view finds the view to be (`crate::draw`'s
/// `readable`): the view a placed one stands for, and that view's texture on
/// the host. A staged view of a texture keeps it from its making
/// (`super::stage`'s `Kept`), and a use of it does only what belongs to the
/// list. It is a property of the view while the staged view answers:
/// - a placed view's answer, a cast, an alias and whether the title's
///   events take the view are found by what lies at the view's address (a
///   texture the host writes, a texture object), and each change there is
///   told (`crate::resource`'s `object_changed`), which makes the staged
///   views of that address again (`super::stage::changed`);
/// - a host copy is made once, with its twin, before the staged view's own
///   host view is made of it, and is kept until the title releases the
///   texture, which ends the views of it (`super::stage::forgot`; the
///   textures made for placed views are kept for the run).
pub(crate) struct TextureUse {
    /// A view the title placed, as a view of the texture made for its
    /// memory or cast over it ([`placed_texture`]); none for any other view.
    pub(crate) placed: Option<View>,
    /// The host side of the view (as placed).
    pub(crate) side: TextureSide,
}

/// A texture view's host side, as a use asks for it ([`TextureUse`]).
#[derive(Default)]
pub(crate) struct TextureSide {
    /// A view the title placed in another format that is a view of the
    /// texture the host writes there (`crate::formatviews`).
    pub(crate) cast: bool,
    /// The texture's host copy.
    pub(crate) copy: Option<std::sync::Arc<crate::resource::HostTexture>>,
    /// Of an unordered view of a depth texture: its colour twin, which the
    /// writes go to (`crate::resource::Twin`).
    pub(crate) twin: Option<std::sync::Arc<crate::resource::Twin>>,
    /// Of a shader view of a texture made for a placed view: the texture the
    /// host writes in the same memory, whose texels it shows
    /// (`crate::resource::alias_of`).
    pub(crate) alias: Option<usize>,
}

impl TextureSide {
    /// Of `view`, a view as [`placed_texture`] leaves it (`placed`: one it
    /// gave), found as a use finds it: the host copy is made if it is not
    /// yet. Empty for a view of neither kind.
    pub(crate) fn of(view: &View, placed: bool) -> Self {
        match view {
            View::Shader(resource, _) => {
                let this = *resource as crate::object::This;
                TextureSide {
                    cast: placed && !crate::resource::made_for_views(this),
                    copy: crate::resource::host_side(this).map(|(copy, _)| copy),
                    twin: None,
                    alias: crate::resource::alias_of(this).map(|source| source as usize),
                }
            }
            View::Unordered(resource, ..) => match crate::resource::host_side(*resource as crate::object::This) {
                Some((copy, twin)) => TextureSide { copy: Some(copy), twin, ..TextureSide::default() },
                None => TextureSide::default(),
            },
            _ => TextureSide::default(),
        }
    }

    /// Whether `other` is the same host side.
    #[cfg(feature = "diagnostics")]
    fn same(&self, other: &TextureSide) -> bool {
        fn same<T>(a: &Option<std::sync::Arc<T>>, b: &Option<std::sync::Arc<T>>) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
        }
        self.cast == other.cast
            && same(&self.copy, &other.copy)
            && same(&self.twin, &other.twin)
            && self.alias == other.alias
    }
}

/// What a use of `view` finds it to be ([`TextureUse`]), asked as a use asks,
/// if it is a view of a texture: a shader or unordered view of one, or a
/// view the title placed in a texture's memory. None for a view of a buffer
/// and of nothing.
pub(crate) fn texture_use(view: &View) -> Option<TextureUse> {
    const BUFFER: u32 = 1;
    let placed = placed_texture(view);
    let shown = placed.as_ref().unwrap_or(view);
    let texture = match shown {
        View::Shader(r, _) | View::Unordered(r, ..) => {
            *r != 0 && crate::resource::buffer_bytes(*r as crate::object::This).is_none()
        }
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        _ => false,
    };
    if !texture {
        return None;
    }
    let side = TextureSide::of(shown, placed.is_some());
    Some(TextureUse { placed, side })
}

/// Diagnostics builds: at every use of a
/// staged view's kept [`TextureUse`], it is compared with the one a use
/// finds now ([`texture_use`]); differences counted (`drawstat`), the first
/// few said. What a use finds now is asked as a use asks: the host copy of
/// a texture the kept one does not name is made if it is not yet, as the
/// use would have made it without the kept one.
#[cfg(feature = "diagnostics")]
pub(crate) mod texture_check {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::{TextureUse, View, drawstat};

    /// `kept`, a staged view's of `view`, against what a use finds now.
    pub(crate) fn compare(view: &View, kept: &TextureUse) {
        drawstat::add(drawstat::TEXTURE_CHECK_COMPARED, 1);
        let fresh = super::texture_use(view);
        if fresh.as_ref().is_some_and(|f| f.placed == kept.placed && f.side.same(&kept.side)) {
            return;
        }
        drawstat::add(drawstat::TEXTURE_CHECK_DIFFERENT, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let describe = |t: Option<&TextureUse>| match t {
                Some(t) => format!(
                    "placed {:?}, cast {}, copy {:?}, twin {}, alias {:x?}",
                    t.placed,
                    t.side.cast,
                    t.side.copy.as_ref().map(std::sync::Arc::as_ptr),
                    t.side.twin.is_some(),
                    t.side.alias,
                ),
                None => "no texture".into(),
            };
            tracing::warn!(
                ?view,
                "bind path check: a staged view kept another texture than a use finds now: kept {}, found {} \
                 (the first 16 are said)",
                describe(Some(kept)),
                describe(fresh.as_ref()),
            );
        }
    }
}

/// A shared gray texel for 2D texture views waiting for their uploads.
fn neutral_texture(host: &crate::host::Host) -> Option<&'static ID3D12Resource> {
    use std::mem::ManuallyDrop;
    use std::sync::OnceLock;
    use windows::core::Interface;

    static TEXTURE: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
    TEXTURE.get_or_init(|| {
        let device = &host.device;
        let (upload, data) = host.upload_buffer(crate::hostmem::Pool::Textures, 256)?;
        // SAFETY: the upload mapping holds the texel. The copy queue and
        // both resources stay live until the fence signals.
        unsafe {
            std::ptr::write_bytes(data, 0x80, 4);
            let mut texture: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut texture,
            ).ok()?;
            let texture = texture?;
            crate::hostmem::nopool_committed(crate::hostmem::NoPoolKind::NeutralTexture, &texture);
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            }).ok()?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
            let command: ID3D12CommandList = list.cast().ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(texture.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let source = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(upload.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
            drop(ManuallyDrop::into_inner(to.pResource));
            drop(ManuallyDrop::into_inner(source.pResource));
            list.Close().ok()?;
            queue.ExecuteCommandLists(&[Some(command)]);
            queue.Signal(&fence, 1).ok()?;
            // A null event makes the fence wait synchronously.
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
            Some(texture)
        }
    }).as_ref()
}

/// Zero samples decode to green in YCoCg and two-channel normals. Give
/// waiting 2D SRVs a gray sample and use matching nulls for other views.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> (Option<ID3D12Resource>, u8) {
    let dimension = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        _ => 0,
    };
    let dimension = D3D12_SRV_DIMENSION(dimension as i32);
    let (fields, shape) = match dimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => (
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
            2u8,
        ),
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => (
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
            },
            7u8,
        ),
        _ => {
            let sh = null_for_shaped(view, at);
            return (None, sh);
        }
    };
    let Some(host) = host() else {
        return (None, 0);
    };
    let Some(texture) = neutral_texture(host) else {
        let sh = null_for_shaped(view, at);
        return (None, sh);
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: dimension,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: fields,
    };
    // SAFETY: a slot of our heap, a live texture.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    crate::shows::wrote(at, Some(texture), "neutral");
    (Some(texture.clone()), shape)
}

fn null_for_shaped(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> u8 {
    write_null(view, at, |r| crate::resource::buffer_bytes(*r as crate::object::This).is_some())
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
pub(super) fn null_for(view: &View, at: StagedTarget<'_>) {
    let write_at = at.shadow.at(at.index);
    let shape = null_for_shaped(view, write_at);
    #[cfg(test)]
    if let Some((_, dim)) = LAST_NULL_UAV.get() {
        LAST_NULL_UAV.set(Some((at.visible.ptr, dim)));
    }
    at.publish(shape);
}

/// [`null_for`] for a slot whose title object may already have been freed:
/// the host resource the slot still holds says whether its view is a buffer.
pub(super) fn null_for_retired(view: &View, at: StagedTarget<'_>, resource: &ID3D12Resource) {
    let write_at = at.shadow.at(at.index);
    let shape = write_null(view, write_at, |_| {
        // SAFETY: the staging slot retains this host reference through the descriptor write.
        unsafe { resource.GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER }
    });
    #[cfg(test)]
    if let Some((_, dim)) = LAST_NULL_UAV.get() {
        LAST_NULL_UAV.set(Some((at.visible.ptr, dim)));
    }
    at.publish(shape);
}

// D3D12 descriptors are opaque. Observe the actual null UAV written by this thread.
#[cfg(test)]
thread_local! {
    pub(super) static LAST_NULL_UAV: std::cell::Cell<Option<(usize, D3D12_UAV_DIMENSION)>> =
        const { std::cell::Cell::new(None) };
}

fn write_null(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, is_buffer: impl Fn(&usize) -> bool) -> u8 {
    let Some(host) = host() else { return 0 };
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            null_buffer_view(at);
            return 11;
        }
        View::Placed(false, resource, _) if resource[0] == 1 => {
            null_buffer_view(at);
            return 11;
        }
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
            crate::shows::wrote(at, None, "null");
            return 0;
        }
        _ => {
            null_view(at);
            return 2;
        }
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
    #[cfg(test)]
    LAST_NULL_UAV.set(Some((at.ptr, desc.ViewDimension)));
    crate::shows::wrote(at, None, "null");
    0
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) -> u8 {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        null_view(at);
        return 2;
    }
    let Some(host) = host() else { return 0 };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
    srv_desc_shape(Some(&desc), None)
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults, so they are not the cause.
pub(super) fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_plane_uavs_are_registered_while_their_view_lives() {
        let (depth, read_only) = (0x5EED_0D00_usize, 0x5EED_0E00_usize);
        super::super::VIEWS.lock().unwrap().entry(View::Unordered(depth, 0, None));
        super::super::VIEWS.lock().unwrap().entry(View::Shader(read_only, None));
        assert!(has_registered_depth_plane_uav(depth));
        assert!(!has_registered_depth_plane_uav(read_only));
        assert!(!has_registered_depth_plane_uav(0x5EED_0F00));
        super::super::forget(depth);
        super::super::forget(read_only);
        assert!(!has_registered_depth_plane_uav(depth));
    }

    #[test]
    fn stencil_plane_uavs_are_told_apart() {
        let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        assert!(!stencil_plane_uav(&desc));
        desc.Anonymous.Texture2D.PlaneSlice = 1;
        assert!(stencil_plane_uav(&desc));
        desc.Anonymous.Texture2D.PlaneSlice = 0;
        desc.Format.0 = 47;
        assert!(stencil_plane_uav(&desc));
    }

    #[test]
    fn ended_buffer_views_keep_the_null_kind_they_were_made_with() {
        assert_eq!(made_null_kind(&View::Constant(0x1000, 256), 0), NULL_KIND_CBV);
        assert_eq!(made_null_kind(&View::Shader(1, None), 11), NULL_KIND_BUF_SRV);
        assert_eq!(made_null_kind(&View::Unordered(1, 0, None), UAV_SHAPE | 10), NULL_KIND_BUF_UAV);
        assert_eq!(made_null_kind(&View::Shader(1, None), 0), NULL_KIND_OTHER);
        assert_eq!(null_kind_shape(NULL_KIND_BUF_SRV), 11);
    }

    #[test]
    fn copy_memo_defaults_on_and_honors_disable_values() {
        assert!(parse_copy_memo(None));
        assert!(parse_copy_memo(Some("")));
        assert!(!parse_copy_memo(Some("0")));
        assert!(!parse_copy_memo(Some("off")));
        assert!(!parse_copy_memo(Some("FALSE")));
        assert!(!parse_copy_memo(Some(" no ")));
        assert!(parse_copy_memo(Some("invalid")));

        assert!(parse_copy_memo(Some("1")));
        assert!(parse_copy_memo(Some("on")));
        assert!(parse_copy_memo(Some("TRUE")));
        assert!(parse_copy_memo(Some(" yes ")));
    }

    #[test]
    fn copy_memo_weak_does_not_pin_strong_count_and_falls_back_after_eviction() {
        use std::sync::Arc;

        let mut memo: CopyMemo<u64> = CopyMemo::default();
        let owner = Arc::new(42u64);
        assert_eq!(Arc::strong_count(&owner), 1);

        let mut misses = 0u32;
        let mut hits = 0u32;

        // First lookup caches Weak<u64>; once the caller drops its Arc, strong_count stays 1.
        {
            let v1 = memo
                .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                    misses += 1;
                    Some(owner.clone())
                })
                .expect("cached entry");
            assert_eq!(*v1, 42);
            assert_eq!(Arc::strong_count(&owner), 2);
        }
        assert_eq!(Arc::strong_count(&owner), 1, "CopyMemo must not pin Arc strong_count above 1");
        assert_eq!((misses, hits), (1, 0));

        // Hit upgrades Weak<u64>, runs on_hit, and again leaves strong_count == 1 after drop.
        {
            let v2 = memo
                .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                    misses += 1;
                    Some(Arc::new(999))
                })
                .expect("cache hit");
            assert_eq!(*v2, 42);
            assert!(Arc::ptr_eq(&v2, &owner));
        }
        assert_eq!(Arc::strong_count(&owner), 1, "CopyMemo hit must leave Arc strong_count at 1");
        assert_eq!((misses, hits), (1, 1));

        // Evict the backing Arc (simulating shadow.rs reclaiming an idle window on another thread).
        drop(owner);

        // Lookup sees dead Weak, clears the stale slot, and falls back to fresh lookup.
        let replacement = Arc::new(99u64);
        {
            let v3 = memo
                .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                    misses += 1;
                    Some(replacement.clone())
                })
                .expect("fallback after eviction");
            assert_eq!(*v3, 99);
            assert!(Arc::ptr_eq(&v3, &replacement));
        }
        assert_eq!(Arc::strong_count(&replacement), 1);
        assert_eq!((misses, hits), (2, 1));
        assert_eq!(memo.occupied.len(), 1);

        // A failed refresh keeps a probe marker but no backing allocation.
        let weak = Arc::downgrade(&replacement);
        drop(replacement);
        let gone = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
            misses += 1;
            None
        });
        assert!(gone.is_none());
        assert_eq!(memo.occupied.len(), 1);
        let marker = memo.slots[CopyMemo::<u64>::slot_index(0xA000, 64)].as_ref().unwrap();
        assert!(!marker.2.ptr_eq(&weak));
        assert!(marker.2.upgrade().is_none());
        assert_eq!((misses, hits), (3, 1));
    }

    #[test]
    fn copy_memo_invalidates_on_list_seq_frame_clear_and_nested_scope() {
        use std::sync::Arc;

        let mut memo: CopyMemo<u64> = CopyMemo::default();
        let a = Arc::new(10u64);
        let b = Arc::new(20u64);
        let c = Arc::new(30u64);
        let d = Arc::new(40u64);
        let mut misses = 0u32;
        let mut hits = 0u32;

        let v1 = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
            misses += 1;
            Some(a.clone())
        });
        assert_eq!(v1.as_deref(), Some(&10));

        // None is never cached.
        let none = memo.get_or_insert_with(0x1000, 1, 10, 0xB000, 64, || 1, || 10, |_| hits += 1, |_, _| {
            misses += 1;
            None
        });
        assert!(none.is_none());

        // Stage seq change invalidates cache.
        let v2 = memo.get_or_insert_with(0x1000, 2, 10, 0xA000, 64, || 2, || 10, |_| hits += 1, |_, _| {
            misses += 1;
            Some(b.clone())
        });
        assert_eq!(v2.as_deref(), Some(&20));

        // Frame change invalidates cache.
        let v3 = memo.get_or_insert_with(0x1000, 2, 11, 0xA000, 64, || 2, || 11, |_| hits += 1, |_, _| {
            misses += 1;
            Some(c.clone())
        });
        assert_eq!(v3.as_deref(), Some(&30));

        // Switching list invalidates cache.
        let v4 = memo.get_or_insert_with(0x2000, 2, 11, 0xA000, 64, || 2, || 11, |_| hits += 1, |_, _| {
            misses += 1;
            Some(d.clone())
        });
        assert_eq!(v4.as_deref(), Some(&40));
        assert_eq!((misses, hits), (5, 0));

        // Targeted clear_for ignores other lists and clears the matching list.
        memo.clear_for(0x1000);
        assert_eq!(memo.occupied.len(), 1);
        memo.clear_for(0x2000);
        assert_eq!(memo.occupied.len(), 0);

        // Disabled memo_scope_with must not touch MEMO_LIST TLS.
        assert_eq!(MEMO_LIST.get(), 0);
        {
            let _off = memo_scope_with(0x9999, false);
            assert_eq!(MEMO_LIST.get(), 0);
        }
        assert_eq!(MEMO_LIST.get(), 0);

        // Nested enabled MemoScope restores previous list id on drop.
        {
            let _outer = memo_scope_with(0x1111, true);
            assert_eq!(MEMO_LIST.get(), 0x1111);
            {
                let _inner = memo_scope_with(0x2222, true);
                assert_eq!(MEMO_LIST.get(), 0x2222);
            }
            assert_eq!(MEMO_LIST.get(), 0x1111);
        }
        assert_eq!(MEMO_LIST.get(), 0);
    }

    #[test]
    fn copy_memo_rejects_stale_hit_after_concurrent_stage_change() {
        use std::sync::{
            Arc, Barrier, Mutex,
            atomic::{AtomicU64, Ordering},
        };

        // Sanity-check that live stage::changed() advances stage::seq() (SeqCst).
        let live_before = crate::descriptor::stage::seq();
        crate::descriptor::stage::changed(0xA000, 0xA040);
        assert!(crate::descriptor::stage::seq() > live_before);

        let seq = Arc::new(AtomicU64::new(1));
        let old_arc = Arc::new(100u64);
        let new_arc = Arc::new(200u64);
        // External holder simulates another command list keeping the old Shadow
        // alive so Weak::upgrade() succeeds despite the concurrent remap.
        let pinned_old = old_arc.clone();
        let mapping = Arc::new(Mutex::new(old_arc));

        let mut memo: CopyMemo<u64> = CopyMemo::default();
        let mut hits = 0u32;
        let mut misses = 0u32;

        // Prime the memo at seq == 1.
        {
            let s0 = seq.load(Ordering::SeqCst);
            let primed = memo
                .get_or_insert_with(
                    0x1000,
                    s0,
                    10,
                    0xA000,
                    64,
                    || seq.load(Ordering::SeqCst),
                    || 10,
                    |_| hits += 1,
                    |_, _| {
                        misses += 1;
                        Some(mapping.lock().unwrap().clone())
                    },
                )
                .expect("primed entry");
            assert!(Arc::ptr_eq(&primed, &pinned_old));
        }
        assert_eq!((misses, hits, memo.occupied.len()), (1, 0, 1));

        let sampled_seq = Arc::new(Barrier::new(2));
        let remapped = Arc::new(Barrier::new(2));

        std::thread::scope(|scope| {
            let seq_w = seq.clone();
            let map_w = mapping.clone();
            let new_w = new_arc.clone();
            let b_sampled = sampled_seq.clone();
            let b_remapped = remapped.clone();
            let writer = scope.spawn(move || {
                b_sampled.wait();
                {
                    let mut guard = map_w.lock().unwrap();
                    *guard = new_w;
                    seq_w.fetch_add(1, Ordering::SeqCst);
                }
                b_remapped.wait();
            });

            // Reader samples seq_before == 1 and pauses before hitting the memo.
            let seq_before = seq.load(Ordering::SeqCst);
            assert_eq!(seq_before, 1);
            sampled_seq.wait();
            remapped.wait();

            // Old Arc is still live (Weak::upgrade() succeeds), yet the post-hit
            // sequence check must detect seq == 2, discard the stale Arc, clear
            // the memo, and fall back to a fresh lookup returning new_arc.
            assert_eq!(Arc::strong_count(&pinned_old), 1);
            let got = memo
                .get_or_insert_with(
                    0x1000,
                    seq_before,
                    10,
                    0xA000,
                    64,
                    || seq.load(Ordering::SeqCst),
                    || 10,
                    |_| hits += 1,
                    |_, _| {
                        misses += 1;
                        Some(mapping.lock().unwrap().clone())
                    },
                )
                .expect("fallback lookup");
            assert!(Arc::ptr_eq(&got, &new_arc), "must return remapped shadow, not stale cached Arc");
            assert_eq!(*got, 200);
            assert_eq!(hits, 0, "stale hit must not run on_hit");
            assert_eq!(misses, 2, "stale hit must fall back to lookup");
            assert_eq!(memo.occupied.len(), 0, "stale cache must be cleared on sequence mismatch");
            assert_eq!(Arc::strong_count(&pinned_old), 1, "stale Arc must not remain referenced");

            writer.join().unwrap();
        });

        // Subsequent lookups at the new sequence populate cleanly and hit.
        let s_now = seq.load(Ordering::SeqCst);
        assert_eq!(s_now, 2);
        let fresh = memo
            .get_or_insert_with(
                0x1000,
                s_now,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    Some(mapping.lock().unwrap().clone())
                },
            )
            .expect("populate at new seq");
        assert!(Arc::ptr_eq(&fresh, &new_arc));
        let cached = memo
            .get_or_insert_with(
                0x1000,
                s_now,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    None
                },
            )
            .expect("hit at new seq");
        assert!(Arc::ptr_eq(&cached, &new_arc));
        assert_eq!((misses, hits, memo.occupied.len()), (3, 1, 1));
    }

    #[test]
    fn copy_memo_does_not_cache_stale_miss_after_concurrent_stage_change() {
        use std::sync::{
            Arc, Barrier, Mutex,
            atomic::{AtomicU64, Ordering},
        };

        let seq = Arc::new(AtomicU64::new(1));
        let old_arc = Arc::new(10u64);
        let new_arc = Arc::new(20u64);
        let pinned_old = old_arc.clone();
        let mapping = Arc::new(Mutex::new(old_arc));

        let mut memo: CopyMemo<u64> = CopyMemo::default();
        let mut hits = 0u32;
        let mut misses = 0u32;

        let entered_lookup = Arc::new(Barrier::new(2));
        let remapped = Arc::new(Barrier::new(2));

        std::thread::scope(|scope| {
            let seq_w = seq.clone();
            let map_w = mapping.clone();
            let new_w = new_arc.clone();
            let b_entered = entered_lookup.clone();
            let b_remapped = remapped.clone();
            let writer = scope.spawn(move || {
                b_entered.wait();
                {
                    let mut guard = map_w.lock().unwrap();
                    *guard = new_w;
                    seq_w.fetch_add(1, Ordering::SeqCst);
                }
                b_remapped.wait();
            });

            // Reader misses at seq == 1; writer advances seq to 2 while lookup runs.
            let seq_before = seq.load(Ordering::SeqCst);
            let got = memo
                .get_or_insert_with(
                    0x1000,
                    seq_before,
                    10,
                    0xA000,
                    64,
                    || seq.load(Ordering::SeqCst),
                    || 10,
                    |_| hits += 1,
                    |_, _| {
                        misses += 1;
                        let snapshot = mapping.lock().unwrap().clone();
                        entered_lookup.wait();
                        remapped.wait();
                        Some(snapshot)
                    },
                )
                .expect("in-flight lookup result");
            assert!(Arc::ptr_eq(&got, &pinned_old));
            assert_eq!(
                memo.occupied.len(), 0,
                "must not insert lookup result when stage sequence advanced mid-lookup"
            );

            writer.join().unwrap();
        });

        // Next lookup at seq == 2 must miss and return new_arc rather than stale old_arc.
        let s_now = seq.load(Ordering::SeqCst);
        assert_eq!(s_now, 2);
        let next = memo
            .get_or_insert_with(
                0x1000,
                s_now,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    Some(mapping.lock().unwrap().clone())
                },
            )
            .expect("fresh lookup at seq 2");
        assert!(Arc::ptr_eq(&next, &new_arc));
        assert_eq!((misses, hits, memo.occupied.len()), (2, 0, 1));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "isolated D3D12 device with LARP_COPY_MEMO=1 and LARP_OBJECT_DIRECT=0"]
    fn copy_memo_refusal_remains_retryable_inside_a_real_bind_scope() {
        use crate::shadow::first_upload_tests::{refuse_once, with_object};
        assert!(copy_memo());
        crate::host::host().expect("D3D12 device");
        with_object(|bytes| {
            let at = bytes.as_ptr() as u64;
            let _scope = memo_scope(17);
            assert!(refuse_once(|| find_in_list(at, 256)).is_err());
            let first = find_in_list(at, 256).unwrap().unwrap().shared();
            let again = find_in_list(at, 256).unwrap().unwrap().shared();
            assert!(std::sync::Arc::ptr_eq(&first, &again));
            assert!(COPY_MEMO.with_borrow(|memo| !memo.occupied.is_empty()));
            clear_list_memo(17);
            assert_eq!(COPY_MEMO.with_borrow(|memo| memo.occupied.len()), 0);
        });
    }

    #[test]
    #[ignore = "requires an isolated D3D12 device"]
    fn dynamic_batches_reserve_fixed_slots_and_release_holds() {
        let gpu = crate::host::host().expect("D3D12 device");
        let heap = HostHeap::new(false, 32).unwrap();
        let free = || heap.fast_pool.as_ref().map_or_else(
            || heap.next.lock().unwrap().free, v2_fast::AtomicSlotPool::free,
        );
        let before = free();
        let resource = gpu.uav_buffer(crate::hostmem::Pool::Bind, 256).unwrap();
        for _ in 0..16 {
            let (first, count) = heap.dynamic_batch(48, 64).unwrap();
            assert!(first > heap.dynamic_base);
            assert_eq!(count, 48);
            assert_eq!(free(), before - count);
            heap.keep_shown(first, &resource);
            heap.keep_shown(first + count - 1, &resource);
            heap.release(first, count);
            assert!(heap.kept[first as usize].lock().unwrap().is_none());
            assert!(heap.kept[(first + count - 1) as usize].lock().unwrap().is_none());
            assert_eq!(free(), before);
        }
        let first = heap.dynamic(before).unwrap();
        assert_eq!(first, heap.dynamic_base + heap.dynamic - before);
        assert_eq!(free(), 0);
        heap.release(first, before);
        assert_eq!(free(), before);
    }

    #[test]
    fn raw_srv_writes_visible_directly_or_publishes_from_shadow() {
        use std::cell::Cell;
        let visible = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 };
        let shadow = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 1 };
        let slots = [Cell::new(0), Cell::new(0)];
        write_raw_srv(visible, None, |at| slots[at.ptr].set(1), |_, _| panic!("unexpected copy"));
        assert_eq!((slots[0].get(), slots[1].get()), (1, 0));
        write_raw_srv(visible, Some(shadow), |at| slots[at.ptr].set(2), |dst, src| {
            assert_eq!((dst.ptr, src.ptr), (visible.ptr, shadow.ptr));
            slots[dst.ptr].set(slots[src.ptr].get());
        });
        assert_eq!((slots[0].get(), slots[1].get()), (2, 2));
    }

    #[test]
    fn remake_batch_dedups_identical_tex_desc_srvs() {
        use std::cell::Cell;
        use std::sync::Arc;

        let owner = crate::texevents::Hosted::for_compaction_test(0);
        let mut batch = RemakeBatch::new(true, 10);
        let entries = &mut batch.cache.as_mut().unwrap().entries;
        let cpu = |ptr| D3D12_CPU_DESCRIPTOR_HANDLE { ptr };
        let words = [28, 5, 5768, 0, 1, 4, 0, 2, 0, 0];
        let key = (17, words);
        // Mock D3D12 storage with disjoint title and private CPU ranges.
        let slots = [const { Cell::new(None) }; 64];
        let creates = Cell::new(0);
        let hits = Cell::new(0);
        let mut write = |dst, key| {
            write_batch_srv(
                entries, key, &owner, cpu(dst), |i| Some(cpu(32 + i as usize)),
                |at| {
                    creates.set(creates.get() + 1);
                    slots[at.ptr].set(Some(key));
                    Some(5)
                },
                |dst, src, hit| {
                    assert!(src.ptr >= 32);
                    hits.set(hits.get() + usize::from(hit));
                    slots[dst.ptr].set(slots[src.ptr].get());
                },
            )
        };
        for i in 0..10 {
            assert_eq!(write(i, key), Some(5));
            assert_eq!(slots[i].get(), Some(key));
        }
        assert_eq!((creates.get(), hits.get()), (1, 9));
        // A translator replacing the first destination, then duplicate
        // handles and a change of resource or of any SRV word.
        slots[0].set(None);
        assert_eq!(write(1, key), Some(5));
        assert_eq!(slots[1].get(), Some(key));
        assert_eq!(write(0, (18, words)), Some(5));
        for i in 0..10 {
            let mut changed = words;
            changed[i] ^= 1;
            assert_eq!(write(0, (17, changed)), Some(5));
            assert_eq!(slots[0].get(), Some((17, changed)));
        }
        assert_eq!(write(0, key), Some(5));
        assert_eq!(slots[0].get(), Some(key));
        assert_eq!(creates.get(), 12);
        assert_eq!(Arc::strong_count(&owner), 13);
        drop(batch);
        assert_eq!(Arc::strong_count(&owner), 1);
        // The spare cache comes back empty; a single remake takes none.
        assert!(RemakeBatch::new(false, 10).cache.as_ref().unwrap().entries.is_empty());
        assert!(RemakeBatch::new(false, 1).cache.is_none());
    }

    #[test]
    fn batch_srv_refusal_and_scratch_failure_do_not_seed_the_cache() {
        let mut entries = crate::host::FastMap::default();
        let owner = crate::texevents::Hosted::for_compaction_test(0);
        let dst = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 1 };
        let scratch = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 2 };
        for target in [Some(scratch), None] {
            let shape = write_batch_srv(
                &mut entries, (17, [0; 10]), &owner, dst,
                |_| target,
                |at| {
                    assert_eq!(at, target.unwrap_or(dst));
                    (at == dst).then_some(4)
                },
                |_, _, _| panic!("invalid scratch copy"),
            );
            assert_eq!(shape, target.is_none().then_some(4));
            assert!(entries.is_empty());
        }
    }

    #[test]
    fn dropping_a_heap_range_removes_only_one_matching_registration() {
        let gpu = 0x1234_5678_abcd_0000;
        let first = GpuRange::register(gpu, 16, 32, false);
        let second = GpuRange::register(gpu, 16, 32, false);
        let sampler = GpuRange::register(gpu, 8, 16, true);
        let count = || near_heaps(gpu + 32).matches("view heap 0x12345678abcd0000+0x200: inside, slot 1").count();
        assert_eq!(count(), 2);
        drop(first);
        assert_eq!(count(), 1);
        drop(second);
        assert_eq!(count(), 0);
        assert!(near_heaps(gpu).contains("sampler heap 0x12345678abcd0000"));
        drop(sampler);
        assert!(!near_heaps(gpu).contains("heap 0x12345678abcd0000"));
    }

    #[test]
    fn sampler_initialization_preserves_linear_clamp_after_the_last_title_slot() {
        use std::cell::Cell;
        for count in [0, 1, 127, 128, SAMPLERS - 1, SAMPLERS] {
            let slots = vec![Cell::new(None); SAMPLERS as usize];
            initialize_slots(
                true,
                count,
                SAMPLERS,
                |i, desc| slots[i as usize].set(Some(*desc)),
                |total| {
                    assert_eq!(null_fill_block_size(total), count);
                    for slot in &slots[..total as usize] {
                        slot.set(Some(point_sampler()));
                    }
                    Ok(())
                },
            )
            .unwrap();
            for (i, slot) in slots.iter().enumerate() {
                let desc = slot.get().unwrap();
                if i < count as usize {
                    assert_eq!(desc.Filter, D3D12_FILTER_MIN_MAG_MIP_POINT);
                } else {
                    assert_eq!(desc.Filter, D3D12_FILTER_MIN_MAG_MIP_LINEAR);
                    assert_eq!((desc.MinLOD, desc.MaxLOD), (0.0, f32::MAX));
                }
                for mode in [desc.AddressU, desc.AddressV, desc.AddressW] {
                    assert_eq!(mode, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
                }
                assert_eq!(desc.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
                assert_eq!(desc.MaxAnisotropy, 1);
            }
        }
    }

    #[test]
    fn view_initialization_copies_the_last_partial_block_to_both_heaps() {
        let mut visible = Vec::new();
        let mut shadow = Vec::new();
        initialize_slots(
            false,
            1024,
            131_073,
            |_, _| panic!("sampler in view heap"),
            |total| {
                copy_null_blocks(
                    total,
                    null_fill_block_size(total),
                    Some(&()),
                    |i, n| visible.push((i, n)),
                    |_, i, n| shadow.push((i, n)),
                );
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(visible, [(0, 65536), (65536, 65536), (131072, 1)]);
        assert_eq!(shadow, visible);
    }

    #[test]
    fn null_fill_failure_rejects_both_heap_types() {
        use windows::Win32::Foundation::E_OUTOFMEMORY;
        for sampler in [true, false] {
            let result = initialize_slots(
                sampler,
                2,
                4,
                |_, _| {},
                |total| {
                    assert_eq!(total, if sampler { 2 } else { 4 });
                    Err(E_OUTOFMEMORY.into())
                },
            );
            assert_eq!(result.unwrap_err().code(), E_OUTOFMEMORY);
        }
    }

    #[test]
    fn view_heap_refuses_missing_cpu_copy_sources_but_samplers_need_none() {
        let result = ViewShadow::for_heap(false, 32, || Err(windows::Win32::Foundation::E_OUTOFMEMORY.into()));
        assert!(matches!(result, Err(e) if e.code() == windows::Win32::Foundation::E_OUTOFMEMORY));
        let sampler = ViewShadow::for_heap(true, 16, || panic!("sampler requested a view shadow"));
        assert!(matches!(sampler, Ok(None)));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an isolated D3D12 device and queued object uploads"]
    fn heap_pass_retries_a_real_failed_upload_without_a_record_change() {
        use crate::shadow::{self, first_upload_tests::{refuse_once, with_object}};
        use std::sync::atomic::Ordering;

        crate::host::host().expect("D3D12 device");
        with_object(|bytes| {
            let heap = crate::descriptor::test_view_heap();
            let host = heap.host().unwrap();
            let mut record = [0u64; 4];
            let handle = record.as_mut_ptr() as u64;
            let view = View::Constant(bytes.as_ptr() as u64, 256);
            assert!(crate::descriptor::write_record(handle, view.clone()));
            let original = record;
            let slot = 2;
            for _ in 0..2 {
                refuse_once(|| host.mirror_for_heap_pass(slot, handle));
                assert_eq!(host.made.lock(slot).get(), 0);
                assert_eq!(host.made_ready[slot as usize].load(Ordering::Acquire), 0);
                assert_eq!(host.buffer_changes(), [slot]);
                assert!(!shadow::owned_sends_waiting());
            }
            host.mirror_for_heap_pass(slot, handle);
            let key = host.made.lock(slot).get();
            assert_ne!(key, 0);
            assert_eq!(host.made_ready[slot as usize].load(Ordering::Acquire), key);
            assert!(host.buffer_changes().is_empty());
            let sends = shadow::owned_sends(0);
            assert_eq!(sends.len(), 1);
            let shown = host.kept[slot as usize].lock().unwrap().clone().unwrap();
            assert_eq!(*shown, sends[0].copy.buffer);
            host.mirror_for_heap_pass(slot, handle);
            assert!(!shadow::owned_sends_waiting());
            assert_eq!(record, original);
        });
    }

    #[test]
    fn held_view_distinguishes_empty_descriptors_from_failed_creation() {
        for view in [View::Shader(0, None), View::Unordered(0, 0, None), View::Constant(0, 256), View::Constant(1, 0)] {
            assert_eq!(HeldViewKind::resolve(&view, None, || 9), (HeldViewKind::DescribedNull, 9));
        }
        let mut placed = [0; 16];
        placed[10] = 0x1000;
        for view in [View::Shader(1, None), View::Unordered(1, 0, None), View::Placed(false, [3; 14], placed)] {
            assert_eq!(HeldViewKind::resolve(&view, None, || 9), (HeldViewKind::Placeholder, 9));
            assert_eq!(HeldViewKind::resolve(&view, Some(10), || panic!("unexpected fallback")), (HeldViewKind::Made, 10));
        }
    }

    #[test]
    fn unavailable_mirror_retries_the_same_record_once_per_pass_until_published() {
        use std::sync::atomic::{AtomicU64, Ordering};

        let keys = crate::renderopt::Made::new(2);
        let ready = AtomicU64::new(0);
        let changed = AtomicChangeSet::new(64);
        let key = 1u64 << 32 | 7;
        let index = 1;
        let publish = |result| {
            let mut made = keys.lock(index);
            ready.store(0, Ordering::Release); // make_from invalidates before writing.
            queue_buffer_change(&changed, index, Some(By::HeapPass));
            publish_mirror_key(&mut made, &ready, &changed, index, result);
            (made.get(), ready.load(Ordering::Acquire))
        };

        assert_eq!(publish(Ok(key)), (key, key));
        assert!(drain_buffer_changes(&changed).is_empty());
        // A forced remake of an already published record loses both keys.
        assert_eq!(publish(Err(UploadUnavailable)), (0, 0));
        queue_buffer_change(&changed, index, Some(By::Write));
        assert_eq!(drain_buffer_changes(&changed), [index]);
        assert_eq!(publish(Err(UploadUnavailable)), (0, 0));
        assert_eq!(drain_buffer_changes(&changed), [index]);
        assert_eq!(publish(Ok(key)), (key, key));
        assert!(drain_buffer_changes(&changed).is_empty());
        // Ordinary deferral leaves no key and does not force another pass.
        assert_eq!(publish(Ok(0)), (0, 0));
        assert!(drain_buffer_changes(&changed).is_empty());
    }

    #[test]
    fn ordinary_mirror_reports_the_record_even_when_the_descriptor_is_held() {
        assert!(Mirrored::Held.recorded_view().is_none());
        assert!(Mirrored::Resolved(None).recorded_view().is_none());
        let live = Mirrored::Resolved(Some(View::Constant(256, 64)));
        assert!(matches!(live.recorded_view(), Some(View::Constant(256, 64))));
    }

    #[test]
    fn a_slot_follows_another_copy_once_the_lists_from_before_have_run() {
        let mut following = Following::new();
        let waiting = |f: &Following| f.waits.keys().copied().collect::<Vec<_>>();
        let (slot, elsewhere) = ((1, 7), (2, 7));
        assert!(!following.due(slot, 40, 100, 2, (50, 50)));
        assert!(!following.due(slot, 40, 102, 2, (60, 60)));
        // Yet another copy: the wait for it begins when it is found.
        assert!(!following.due(slot, 41, 103, 2, (63, 63)));
        assert!(!following.due(elsewhere, 41, 104, 4, (66, 66)));
        // Three frames on the lists from before are sent; 72 is the last.
        assert!(!following.due(slot, 41, 106, 2, (72, 70)));
        assert!(!following.due(slot, 41, 107, 2, (75, 71)));
        // (With four buffers a list may be sent a frame later.)
        assert!(!following.due(elsewhere, 41, 107, 4, (75, 75)));
        assert!(following.due(slot, 41, 108, 2, (78, 72)));
        assert_eq!(waiting(&following), [elsewhere]);
        assert!(following.due(elsewhere, 41, 108, 4, (78, 78)));
        assert!(waiting(&following).is_empty());
        // A wait that ended another way counts for nothing later.
        assert!(!following.due(slot, 41, 200, 2, (300, 300)));
        assert!(!following.due(elsewhere, 41, 201 + FOLLOW_FORGET, 2, (330, 330)));
        assert_eq!(waiting(&following), [elsewhere]);
        assert!(!following.due(slot, 41, 202 + FOLLOW_FORGET, 2, (333, 333)));
    }

    #[test]
    fn heap_pass_skips_only_its_own_live_buffer_notification() {
        let changed = AtomicChangeSet::new(64);
        queue_buffer_change(&changed, 1, Some(By::HeapPass));
        queue_buffer_change(&changed, 2, Some(By::Draw));
        queue_buffer_change(&changed, 3, Some(By::Write));
        queue_buffer_change(&changed, 4, Some(By::Drain));
        queue_buffer_change(&changed, 5, None); // Buffer removed.
        queue_buffer_change(&changed, 6, Some(By::HeapPass));
        assert_eq!(drain_buffer_changes(&changed), [2, 3, 4, 5]);
    }

    #[test]
    fn heap_pass_preserves_concurrent_title_writes_after_taking_changes() {
        let changed = AtomicChangeSet::new(64);
        queue_buffer_change(&changed, 1, Some(By::Write));
        let taken = drain_buffer_changes(&changed);
        assert_eq!(taken, [1]);

        let written = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                queue_buffer_change(&changed, 1, Some(By::Write));
                written.wait();
                queue_buffer_change(&changed, 2, Some(By::Write));
                queue_buffer_change(&changed, 3, Some(By::Write));
            });
            written.wait(); // Slot 1 is queued again. Slot 2 can race the pass.
            for index in [1, 2, 4] {
                queue_buffer_change(&changed, index, Some(By::HeapPass));
            }
        });
        assert_eq!(drain_buffer_changes(&changed), [1, 2, 3]);
    }

    #[test]
    fn stride_word_distinguishes_amd_constants_from_null_without_losing_flags() {
        use larp_shader::emit::{SLOT_STRIDE_CBV, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS};
        for amd in [false, true] {
            assert_eq!(stride_word(None, 0, false, amd), 0);
            for bytes in [1, 4, 16, 2048] {
                for flags in [0, VIEW_INTEGER, VIEW_INTEGER | VIEW_SIGNED] {
                    let word = stride_word(Some(bytes), flags, false, amd);
                    assert_eq!(word & VIEW_STRIDE_BITS, bytes);
                    assert_eq!(word & !VIEW_STRIDE_BITS, flags);
                    assert_ne!(word & VIEW_STRIDE_BITS, SLOT_STRIDE_CBV);
                }
            }
        }
        assert_eq!(stride_word(None, 0, true, false), 0);
        assert_eq!(stride_word(None, 0, true, true), SLOT_STRIDE_CBV);
        assert_eq!(SLOT_STRIDE_CBV & (VIEW_INTEGER | VIEW_SIGNED), 0);
    }

    #[test]
    fn one_texture_description_checks_format_mips_and_slices() {
        let mut shape = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            MipLevels: 4,
            DepthOrArraySize: 3,
            ..Default::default()
        };
        let mut format = shape.Format;
        assert!(fits(&shape, Some(&mut format), false, &[]));
        let mut srv = [0; 10];
        srv[1] = D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
        srv[4..8].copy_from_slice(&[2, 2, 1, 2]);
        assert!(in_texture_desc(&shape, &srv, 4, false));
        srv[5] = 3;
        assert!(!in_texture_desc(&shape, &srv, 4, false));
        srv[5] = u32::MAX;
        assert!(in_texture_desc(&shape, &srv, 4, false));
        srv[7] = 3;
        assert!(!in_texture_desc(&shape, &srv, 4, false));

        let mut uav = [0; 10];
        uav[1] = D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32;
        uav[2..5].copy_from_slice(&[3, 2, 1]);
        assert!(in_texture_desc(&shape, &uav, 2, true));
        uav[2] = 4;
        assert!(!in_texture_desc(&shape, &uav, 2, true));
        shape.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        assert!(!fits(&shape, Some(&mut format), false, &[]));
    }

    #[test]
    fn recycling_only_takes_resources_from_allocated_slots() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

        let mut slots = DynamicSlots::new(66, 0);
        slots.next = 63;
        assert_eq!(slots.take(3), Some(63));
        assert_eq!(slots.clear_range_count(64, 65), 1);
        let kept: Vec<_> = (0..67).map(|i| Mutex::new(Some(i))).collect();
        let bits = [AtomicU64::new(1 << 63), AtomicU64::new(0b11)];
        assert_eq!(slots.take_kept(63, 66, 1, &bits, &kept), [64, 66]);
        assert_eq!(slots.clear_range_count(63, 66), 2);
        assert_eq!(bits[1].load(Relaxed), 1);
        assert_eq!(*kept[65].lock().unwrap(), Some(65));
        assert!(slots.take_kept(63, 66, 1, &bits, &kept).is_empty());
    }

    /// The allocator as it was before its summary, single pass and cache:
    /// what each request must still give.
    struct ModelSlots {
        taken: Vec<bool>,
        next: usize,
        free: usize,
    }

    impl ModelSlots {
        fn new(len: usize, fixed: usize) -> Self {
            let mut taken = vec![false; len];
            taken[..fixed].iter_mut().for_each(|t| *t = true);
            Self { taken, next: if fixed == len { 0 } else { fixed }, free: len - fixed }
        }

        fn run_in(&self, start: usize, end: usize, n: usize) -> Option<usize> {
            (start..end.saturating_sub(n - 1).max(start)).find(|&p| p + n <= end && self.taken[p..p + n].iter().all(|t| !t))
        }

        fn take(&mut self, n: usize) -> Option<usize> {
            let len = self.taken.len();
            if n == 0 || n > self.free {
                return None;
            }
            let first = self.run_in(self.next, len, n).or_else(|| self.run_in(0, (self.next + n - 1).min(len), n))?;
            self.taken[first..first + n].iter_mut().for_each(|t| *t = true);
            self.next = (first + n) % len;
            self.free -= n;
            Some(first)
        }

        fn take_batch(&mut self, n: u32, preferred: u32) -> Option<(u32, u32)> {
            let batch = batch_size(n, preferred, self.free as u32, self.taken.len() as u32);
            if batch > n
                && let Some(first) = self.take(batch as usize)
            {
                return Some((first as u32, batch));
            }
            self.take(n as usize).map(|first| (first as u32, n))
        }

        fn clear(&mut self, start: usize, end: usize) -> u32 {
            let mut given = 0;
            for t in &mut self.taken[start..end] {
                given += u32::from(*t);
                *t = false;
            }
            self.free += given as usize;
            given
        }
    }

    fn check_summary(slots: &DynamicSlots) {
        for (w, &word) in slots.words.iter().enumerate() {
            assert_eq!(slots.full[w / 64] >> (w % 64) & 1 == 1, word == u64::MAX, "summary of word {w}");
        }
        let valid: u32 = (0..slots.len as usize).map(|i| u32::from(slots.words[i / 64] >> (i % 64) & 1 == 0)).sum();
        assert_eq!(valid, slots.free);
    }

    #[test]
    fn summarized_single_pass_allocator_matches_the_plain_search() {
        let mut seed = 0x51ED_2701_A5A5_0F0Fu64;
        let mut rand = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for (len, fixed, ops, most) in [(130u32, 2u32, 6000, 70u64), (4133, 3, 12_000, 200), (SINGLES, 2, 3000, 4096)] {
            let mut slots = DynamicSlots::new(len, fixed);
            let mut model = ModelSlots::new(len as usize, fixed as usize);
            let mut held: Vec<(usize, usize)> = Vec::new();
            for op in 0..ops {
                match rand(8) {
                    0..=2 => {
                        let n = 1 + rand(most) as usize;
                        let got = slots.take(n);
                        assert_eq!(got, model.take(n), "take({n}) at op {op}");
                        if let Some(first) = got {
                            held.push((first, first + n));
                        }
                    }
                    3..=4 => {
                        let n = 1 + rand(most.min(64)) as u32;
                        let preferred = [n, 32, 64, 128][rand(4) as usize].max(n);
                        let got = slots.take_batch(n, preferred);
                        assert_eq!(got, model.take_batch(n, preferred), "take_batch({n}, {preferred}) at op {op}");
                        if let Some((first, n)) = got {
                            held.push((first as usize, first as usize + n as usize));
                        }
                    }
                    _ if !held.is_empty() => {
                        let (first, end) = held.swap_remove(rand(held.len() as u64) as usize);
                        // Sometimes only part of it, the rest later.
                        let cut = first + rand((end - first) as u64 + 1) as usize;
                        if cut > first && cut < end && rand(2) == 0 {
                            held.push((cut, end));
                            assert_eq!(slots.clear_range_count(first, cut), model.clear(first, cut));
                        } else {
                            assert_eq!(slots.clear_range_count(first, end), model.clear(first, end));
                        }
                    }
                    _ => {}
                }
                assert_eq!((slots.next as usize, slots.free as usize), (model.next, model.free), "op {op}");
                if op % 97 == 0 {
                    check_summary(&slots);
                }
            }
            check_summary(&slots);
            // Every run the plain search finds, the single one does.
            for n in [1, 2, 7, 48, 64, 65, 300] {
                assert_eq!(slots.find_run_in(0, len as usize, n), model.run_in(0, len as usize, n), "run of {n}");
            }
        }
    }

    #[test]
    fn freeing_a_slot_keeps_the_failed_run_unless_the_joined_run_reaches_it() {
        let mut slots = DynamicSlots::new(256, 0);
        assert_eq!(slots.take(256), Some(0));
        assert_eq!(slots.clear_range_count(0, 32), 32);
        assert_eq!(slots.clear_range_count(100, 132), 32);
        assert_eq!(slots.take(48), None);
        assert_eq!(slots.too_long, 48);
        // A lone slot far from either hole: no run of 48 can have come of it.
        assert_eq!(slots.clear_range_count(200, 201), 1);
        assert_eq!(slots.too_long, 48);
        // Joined to [0, 32): 40 is still short of 48.
        assert_eq!(slots.clear_range_count(32, 40), 8);
        assert_eq!(slots.too_long, 48);
        // A run of 40 is had without a search of the whole bitmap.
        assert_eq!(slots.take(40), Some(0));
        assert_eq!(slots.clear_range_count(0, 40), 40);
        assert_eq!(slots.too_long, 48);
        // Joined on both sides: [0, 40) + [40, 41) + [41, 48) reaches 48.
        assert_eq!(slots.clear_range_count(41, 48), 7);
        assert_eq!(slots.too_long, 48);
        assert_eq!(slots.clear_range_count(40, 41), 1);
        assert_eq!(slots.too_long, u32::MAX);
        assert_eq!(slots.take(48), Some(0));
        // A run that grows to the end of the slots, from the right.
        let mut slots = DynamicSlots::new(130, 0);
        assert_eq!(slots.take(130), Some(0));
        assert_eq!(slots.clear_range_count(100, 129), 29);
        assert_eq!(slots.take(30), None);
        assert_eq!(slots.clear_range_count(129, 130), 1);
        assert_eq!(slots.too_long, u32::MAX);
        assert_eq!(slots.take(30), Some(100));
    }

    #[test]
    fn a_failed_batch_takes_the_smaller_run_in_the_same_pass() {
        let mut slots = DynamicSlots::new(130, 2);
        assert_eq!(slots.take(128), Some(2));
        // Runs of 16 at 10 and 20 at 90, `next` past both.
        assert_eq!(slots.clear_range_count(10, 26), 16);
        assert_eq!(slots.clear_range_count(90, 110), 20);
        slots.next = 120;
        // batch_size(16, 32, ...) wants 16 more than asked only with half free.
        assert_eq!(slots.take_batch(16, 64), Some((10, 16)));
        assert_eq!(slots.next, 26);
        assert_eq!(slots.take_batch(17, 64), Some((90, 17)));
        // Three left, at 107: too few for 4, which is no search.
        assert_eq!(slots.take_batch(4, 4), None);
        assert_eq!(slots.too_long, 32);
        assert_eq!(slots.take_batch(3, 64), Some((107, 3)));
        assert_eq!(slots.free, 0);
        check_summary(&slots);
    }

    #[test]
    fn release_takes_kept_resources_without_the_allocator_locked_and_clears_after() {
        use std::sync::atomic::{AtomicU64, Ordering::Acquire};
        use std::time::{Duration, Instant};

        let next = Mutex::new(DynamicSlots::new(128, 0));
        assert_eq!(next.lock().unwrap().take(16), Some(0));
        let base = 1000;
        let kept: Vec<Mutex<Option<u32>>> = (0..1128).map(|_| Mutex::new(None)).collect();
        let bits = [AtomicU64::new(0), AtomicU64::new(0)];
        for slot in [3usize, 5] {
            *kept[base + slot].lock().unwrap() = Some(slot as u32);
            bits[0].fetch_or(1 << slot, std::sync::atomic::Ordering::Release);
        }
        // A free slot with a stale resource is not the release's.
        *kept[base + 40].lock().unwrap() = Some(40);
        bits[0].fetch_or(1 << 40, std::sync::atomic::Ordering::Release);
        std::thread::scope(|scope| {
            // The slot's own lock is held (a keep in progress elsewhere).
            let holding = kept[base + 5].lock().unwrap();
            // Slots 16..32 of the range are free: one is taken while the
            // release waits, and must stay its taker's.
            let release = scope.spawn(|| release_range(&next, 0, 32, base, &bits, &kept));
            let deadline = Instant::now() + Duration::from_secs(5);
            // The release took the slot's bit and waits on its lock...
            while bits[0].load(Acquire) & (1 << 5) != 0 {
                assert!(Instant::now() < deadline, "release never reached the slot");
                std::thread::yield_now();
            }
            // ...with the allocator free for every other taker, and the
            // slots still allocated, so none of them can be taken.
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Ok(mut slots) = next.try_lock() {
                    assert_eq!(slots.words[0] & 0xFFFF, 0xFFFF);
                    assert_eq!(slots.take(1), Some(16));
                    break;
                }
                assert!(Instant::now() < deadline, "release held the allocator while waiting for a slot");
                std::thread::yield_now();
            }
            assert!(!release.is_finished());
            drop(holding);
            let mut old = release.join().unwrap();
            old.sort_unstable();
            assert_eq!(old, [3, 5]);
        });
        let slots = next.lock().unwrap();
        // Only after the resources were out: the range is clear but slot 16.
        assert_eq!(slots.words[0], 1 << 16);
        assert_eq!(slots.free, 127);
        assert_eq!(*kept[base + 40].lock().unwrap(), Some(40));
        assert_eq!(bits[0].load(Acquire), 1 << 40);
        check_summary(&slots);
    }

    #[test]
    fn only_typed_buffer_views_have_an_element_grid() {
        let view = |format: u32, stride: u32, flags: u32| {
            // Format, dimension 1 (a buffer), mapping, first element (two
            // words), elements, stride, flags.
            typed_element(&srv_desc(&[format, 1, 0, 0, 5, 0, 16, stride, flags, 0]))
        };
        let raw = D3D12_BUFFER_SRV_FLAG_RAW.0 as u32;
        for format in [DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32_UINT] {
            let bytes = crate::resource::element(format.0 as u32).unwrap().0;
            assert_eq!(view(format.0 as u32, 0, 0), bytes);
        }
        assert_eq!(view(DXGI_FORMAT_R32_TYPELESS.0 as u32, 0, raw), 0);
        assert_eq!(view(DXGI_FORMAT_UNKNOWN.0 as u32, 12, 0), 0);
    }

    #[test]
    fn typed_buffer_views_require_device_format_support() {
        if host().is_none() {
            eprintln!("no host GPU; skipped");
            return;
        }
        for format in [DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_D32_FLOAT] {
            assert!(!buffer_view_ok(format, 0, 16, 0, false, 4096, false));
            assert!(!buffer_view_ok(format, 0, 16, 0, false, 4096, true));
        }
        for format in [DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT] {
            for uav in [false, true] {
                assert!(buffer_view_ok(format, 2, 16, 0, false, 4096, uav));
                assert!(!buffer_view_ok(format, 1020, 16, 0, false, 4096, uav));
            }
        }
        let format = DXGI_FORMAT_R32G32B32_FLOAT;
        let uav = format_support(format).contains(D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW);
        assert!(buffer_view_ok(format, 0, 16, 0, false, 4096, false));
        assert_eq!(buffer_view_ok(format, 0, 16, 0, false, 4096, true), uav);
    }

    #[test]
    fn promoted_bundles_pack_without_tails_and_shader_slots_stay_fixed() {
        for (size, clamp) in [(PORTABLE_VIEWS, 606_782), (UNCAPPED_VIEWS, 1_703_934)] {
            assert_eq!(title_end(size), clamp);
            assert_eq!(clamp + 1 + SINGLES + STAGED, size - 1);
        }
        // Keep the fixed views and a permanent memory run live throughout.
        // 48-slot bundles take exactly 48 slots, no 64-slot batch tails, so
        // the single slots fill completely before a bundle is refused.
        let mut slots = DynamicSlots::new(SINGLES, 2);
        assert_eq!(slots.take(1024), Some(2));
        let fit = (SINGLES - 1026) / 48;
        for i in 0..fit {
            assert_eq!(slots.take_batch(48, 64), Some((1026 + i * 48, 48)));
        }
        assert_eq!(slots.free, SINGLES - 1026 - fit * 48);
        assert!(slots.free < 48);
        assert_eq!(slots.take_batch(48, 64), None);
        assert_eq!(slots.clear_range_count(1026, 1026 + fit as usize * 48), fit * 48);
        assert_eq!(slots.take(slots.free as usize), Some(1026));
        assert_eq!(slots.take(1), None);
    }

    #[test]
    fn default_split_keeps_the_long_standing_staged_region() {
        assert_eq!((SINGLES, STAGED), (131_072, 262_144));
        assert_eq!(SINGLES + STAGED, LIST_SLOTS);
    }

    #[test]
    fn singles_peak_only_rises() {
        // Process-wide: other tests may raise it concurrently, never lower it.
        let (before, capacity) = singles_peak();
        assert_eq!(capacity, SINGLES);
        note_singles_peak(before.saturating_sub(1), SINGLES);
        assert!(singles_peak().0 >= before);
        note_singles_peak(SINGLES / 2 + 1, SINGLES);
        assert!(singles_peak().0 >= SINGLES / 2 + 1);
        assert!(SINGLES_PEAK_EIGHTH.load(std::sync::atomic::Ordering::Relaxed) >= 4);
    }

    #[test]
    fn fragmented_bundle_retries_only_after_adjacent_slots_are_returned() {
        let mut slots = DynamicSlots::new(130, 2);
        assert_eq!(slots.take(128), Some(2));
        for _ in 0..100 {
            assert_eq!(slots.clear_range_count(2, 34), 32);
            assert_eq!(slots.clear_range_count(66, 98), 32);
            assert_eq!(slots.free, 64);
            assert_eq!(slots.take_batch(48, 64), None);
            assert_eq!(slots.too_long, 48);
            // Neither hole can span a still-live range. Return only the
            // neighboring allocation and reuse the newly joined run.
            assert_eq!(slots.clear_range_count(34, 50), 16);
            assert_eq!(slots.clear_range_count(34, 50), 0);
            assert_eq!(slots.take_batch(48, 64), Some((2, 48)));
            assert_eq!(slots.take(32), Some(66));
            assert_eq!(slots.free, 0);
            assert_eq!(slots.take(1), None);
        }
    }

    #[test]
    fn speculative_batch_failure_still_takes_a_smaller_free_run() {
        let mut slots = DynamicSlots::new(128, 0);
        assert_eq!(slots.take(128), Some(0));
        for first in [0, 48, 96] {
            slots.clear_range_count(first, first + 32);
        }
        assert_eq!(slots.take_batch(16, 64), Some((0, 16)));
        assert_eq!(slots.too_long, 64);
        assert_eq!(slots.free, 80);
    }

    #[test]
    fn dynamic_slots_single_and_runs_across_words() {
        let mut s = DynamicSlots::new(130, 2);
        // Fixed slots 0..2 are reserved; first allocation starts at 2.
        assert_eq!(s.take(1), Some(2));
        assert_eq!(s.take(62), Some(3)); // fills through bit 64 (word 0 + bit 0 of word 1)
        assert_eq!(s.take(65), Some(65)); // fills 65..130 exactly
        assert_eq!(s.take(1), None); // completely full (tail padding bits must not be allocated)

        // Release a non-contiguous middle run and check non-wrapping + wrap-around.
        assert_eq!(s.clear_range_count(60, 70), 10);
        assert_eq!(s.clear_range_count(60, 70), 0); // double release reports 0
        assert_eq!(s.take(11), None);
        assert_eq!(s.take(10), Some(60));
        assert_eq!(s.take(1), None);

        // Release tail [126, 130) and head [2, 6): a run of 5 must NOT wrap across 130->0.
        assert_eq!(s.clear_range_count(126, 130), 4);
        assert_eq!(s.clear_range_count(2, 6), 4);
        assert_eq!(s.take(5), None);
        assert_eq!(s.take(4), Some(126));
        assert_eq!(s.take(4), Some(2));
        assert_eq!(s.take(1), None);
    }

    #[test]
    fn dynamic_slots_wrap_single() {
        let mut s = DynamicSlots::new(70, 1);
        for expected in 1..70 {
            assert_eq!(s.take(1), Some(expected));
        }
        assert_eq!(s.take(1), None);
        // Advance next to 0, free slot 35, allocate -> 35; free slot 10, allocate -> 10 (wrap in same/earlier word).
        assert_eq!(s.clear_range_count(35, 36), 1);
        assert_eq!(s.take(1), Some(35));
        assert_eq!(s.clear_range_count(10, 11), 1);
        assert_eq!(s.take(1), Some(10));
        // Free slot 3 within word 0 while next == 11 (same word, lower bit).
        assert_eq!(s.clear_range_count(3, 4), 1);
        assert_eq!(s.take(1), Some(3));
        assert_eq!(s.take(1), None);
    }

    #[test]
    fn portable_layout_on_wine_and_radeon() {
        assert!(super::probe_large_heap(false, false, None));
        assert!(!super::probe_large_heap(false, true, None));
        assert!(super::probe_large_heap(false, true, Some("1")));
        assert!(!super::probe_large_heap(true, false, None));
        assert!(!super::probe_large_heap(true, true, Some("1")));
    }

    #[test]
    fn dynamic_slots_find_a_run_across_next() {
        let mut s = DynamicSlots::new(128, 0);
        assert_eq!(s.take(128), Some(0));
        // [60, 70) free, given back in two parts, the search starting at 64.
        assert_eq!(s.clear_range_count(60, 64), 4);
        assert_eq!(s.clear_range_count(64, 70), 6);
        s.next = 64;
        assert_eq!(s.take(11), None);
        assert_eq!(s.take(10), Some(60));
        assert_eq!(s.next, 70);
        assert_eq!(s.take(1), None);
    }

    #[test]
    fn dense_changes_cross_summary_words_and_stop_at_the_partial_tail() {
        let changed = AtomicChangeSet::new(4271);
        let expected = (4028..4271).filter(|&i| i != 4227).collect::<Vec<_>>();
        for &i in expected.iter().rev() {
            changed.insert(i);
            changed.insert(i);
        }
        assert_eq!(changed.drain(), expected);
        assert!(changed.drain().is_empty());
    }

    #[test]
    fn drain_buffer_changes_drains_and_clears_summary_bits() {
        let changed = AtomicChangeSet::new(10_000);
        for i in [0u32, 31, 63, 64, 4095, 4096, 9999] {
            changed.insert(i);
            assert!(changed.contains(i));
        }
        assert!(!changed.contains(1));
        assert!(!changed.contains(10_000));
        let drained = drain_buffer_changes(&changed);
        assert_eq!(drained, [0, 31, 63, 64, 4095, 4096, 9999]);
        assert!(!changed.contains(4096));
        assert!(changed.is_empty());
        assert!(drain_buffer_changes(&changed).is_empty());
    }

    #[test]
    fn mirror_tracks_rewrites_and_reuse_without_losing_adjacent_slots() {
        let buffers = AtomicSlotSet::new(64);
        let changed = AtomicChangeSet::new(64);
        let mirror = crate::renderopt::Mirror::allocate(0, 64);
        let write = |slot, buffer, by| {
            update_buffer_membership(&buffers, &changed, Some(&mirror), slot, buffer, by);
        };
        write(7, true, Some(By::Write));
        write(8, true, Some(By::Write));
        assert_eq!(drain_buffer_changes(&changed), [7, 8]);
        write(7, true, Some(By::HeapPass));
        assert!(changed.is_empty());
        write(7, true, Some(By::Write));
        assert_eq!(drain_buffer_changes(&changed), [7]);
        write(7, false, None);
        assert!(!mirror.is_buffer(7) && mirror.is_buffer(8));
        assert_eq!(drain_buffer_changes(&changed), [7]);
        write(7, false, None);
        assert!(changed.is_empty());
        write(7, true, Some(By::Write));
        assert!(mirror.is_buffer(7) && mirror.is_buffer(8));
        assert_eq!(buffers.collect_all(), [7, 8]);
        assert_eq!(drain_buffer_changes(&changed), [7]);
    }

    #[test]
    fn update_buffer_membership_tracks_transitions_and_heap_pass_without_nesting() {
        let buffers = AtomicSlotSet::new(64);
        let changed = AtomicChangeSet::new(64);
        // Non-buffer write on empty slot: no change queued.
        update_buffer_membership(&buffers, &changed, None, 7, false, Some(By::Write));
        assert!(buffers.is_empty());
        assert!(changed.is_empty());

        // Buffer write inserts and queues.
        update_buffer_membership(&buffers, &changed, None, 7, true, Some(By::Write));
        assert!(buffers.contains(7));
        assert_eq!(drain_buffer_changes(&changed), [7]);

        // HeapPass live buffer refresh keeps membership without re-queueing.
        update_buffer_membership(&buffers, &changed, None, 7, true, Some(By::HeapPass));
        assert!(buffers.contains(7));
        assert!(changed.is_empty());

        // Removal removes from buffers and queues change even when `by` is None.
        update_buffer_membership(&buffers, &changed, None, 7, false, None);
        assert!(!buffers.contains(7));
        assert_eq!(drain_buffer_changes(&changed), [7]);

        // Second removal is a no-op.
        update_buffer_membership(&buffers, &changed, None, 7, false, None);
        assert!(changed.is_empty());
    }

    #[test]
    fn lock_free_buffer_and_changed_bitsets_are_lossless_under_multithreaded_updates() {
        use std::sync::atomic::{AtomicBool, Ordering};

        const SLOTS: u32 = 10_000;
        const THREADS: u32 = 8;
        const PER_THREAD: u32 = 1_024;
        let buffers = AtomicSlotSet::new(SLOTS);
        let changed = AtomicChangeSet::new(SLOTS);
        let writers_done = AtomicBool::new(false);

        let start = std::sync::Barrier::new(THREADS as usize);
        let mut drained_total = vec![false; SLOTS as usize];
        std::thread::scope(|scope| {
            let drain_handle = scope.spawn(|| {
                let mut seen = vec![false; SLOTS as usize];
                while !writers_done.load(Ordering::Acquire) {
                    for idx in drain_buffer_changes(&changed) {
                        seen[idx as usize] = true;
                    }
                    std::thread::yield_now();
                }
                // Final drain after all writers complete must observe every remaining slot.
                for idx in drain_buffer_changes(&changed) {
                    seen[idx as usize] = true;
                }
                seen
            });

            let mut handles = Vec::new();
            for tid in 0..THREADS {
                let buffers = &buffers;
                let changed = &changed;
                let start = &start;
                handles.push(scope.spawn(move || {
                    start.wait();
                    for k in 0..PER_THREAD {
                        // Interleave threads within the same 64-bit words AND across
                        // multiple 4096-slot summary words to maximize word-level contention.
                        let slot = (k * THREADS + tid) % SLOTS;
                        update_buffer_membership(buffers, changed, None, slot, true, Some(By::Write));
                        if k % 4 == 0 {
                            update_buffer_membership(buffers, changed, None, slot, false, None);
                        }
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            writers_done.store(true, Ordering::Release);
            drained_total = drain_handle.join().unwrap();
        });

        let mut expected_live = Vec::new();
        for tid in 0..THREADS {
            for k in 0..PER_THREAD {
                let slot = (k * THREADS + tid) % SLOTS;
                assert!(drained_total[slot as usize], "lost change notification for slot {slot}");
                if k % 4 != 0 {
                    expected_live.push(slot);
                }
            }
        }
        expected_live.sort_unstable();
        expected_live.dedup();
        assert_eq!(buffers.collect_all(), expected_live);
        assert_eq!(buffers.count(), expected_live.len());
        assert_eq!(buffers.collect_from(4096, 16), expected_live.iter().copied().filter(|&s| s >= 4096).take(16).collect::<Vec<_>>());
        assert!(changed.is_empty());
        assert!(drain_buffer_changes(&changed).is_empty());
    }
}

#[cfg(test)]
mod paging_slot_and_null_kind_tests {
    use super::{
        Capture, NULL_KIND_BUF_SRV, NULL_KIND_BUF_UAV, NULL_KIND_CBV, NULL_KIND_OTHER, PAGING_CAPTURE, PagingCapture,
        PagingSlots, View, elides_null, null_kind_shape, null_kind_with,
    };
    use crate::residency::Publication;

    #[test]
    fn late_paging_slots_retry_once_their_fence_settles() {
        let mut slots = PagingSlots::<Publication>::default();
        let first = slots.queue((1, 5), 0x1000, Publication::Waiting);
        slots.queue((1, 6), 0x1020, Publication::Ready);
        slots.queue((2, 5), 0x9000, Publication::Lost);
        let mut settled = slots.settled(|p| *p);
        settled.sort_by_key(|s| s.0);
        assert_eq!(settled.len(), 2);
        assert_eq!((settled[0].0, settled[0].2, settled[0].3), ((1, 6), 0x1020, Publication::Ready));
        assert_eq!((settled[1].0, settled[1].3), ((2, 5), Publication::Lost));
        // A slot queued again replaces its earlier wait: the old ticket is stale.
        let second = slots.queue((1, 5), 0x1000, Publication::Ready);
        assert_ne!(first, second);
        assert!(!slots.remove((1, 5), Some(first)));
        assert!(slots.remove((1, 5), Some(second)));
        assert!(!slots.remove((1, 5), None));
    }

    #[test]
    fn overwritten_or_destroyed_heaps_forget_their_paging_slots() {
        let mut slots = PagingSlots::<Publication>::default();
        slots.queue((1, 5), 0x1000, Publication::Waiting);
        slots.queue((1, 6), 0x1020, Publication::Waiting);
        slots.queue((2, 5), 0x9000, Publication::Waiting);
        // Overwritten: any ticket.
        assert!(slots.remove((1, 6), None));
        // Destroyed: every slot of that heap.
        slots.forget(1);
        assert_eq!(slots.map.len(), 1);
        assert!(slots.map.contains_key(&(2, 5)));
    }

    #[test]
    fn paging_capture_is_armed_only_over_a_title_slot_making() {
        let off = || PAGING_CAPTURE.with(|c| {
            let now = c.take();
            let off = matches!(now, Capture::Off);
            c.set(now);
            off
        });
        assert!(off());
        let capture = PagingCapture::arm();
        assert!(!off());
        assert!(capture.finish().is_none());
        assert!(off());
        // A settle that timed out marks the making blocked (`None`: device lost).
        let capture = PagingCapture::arm();
        PAGING_CAPTURE.set(Capture::Blocked(None));
        assert!(matches!(capture.finish(), Some(None)));
        assert!(off());
        // Dropped without finishing (an early return): disarmed all the same.
        drop(PagingCapture::arm());
        assert!(off());
    }

    #[test]
    fn buffer_nulls_have_fixed_kinds_and_textures_none() {
        let buffer = |r: &usize| *r == 0xb0;
        let srv_desc = |dim: u32| Some([0, dim, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(null_kind_with(&View::Constant(0x1000, 256), buffer), NULL_KIND_CBV);
        assert_eq!(null_kind_with(&View::Shader(0xb0, srv_desc(1)), buffer), NULL_KIND_BUF_SRV);
        assert_eq!(null_kind_with(&View::Unordered(0xb0, 0, srv_desc(1)), buffer), NULL_KIND_BUF_UAV);
        // A texture view (`neutral_for` gives it a neutral texture or a
        // null of its own dimension): never elided.
        assert_eq!(null_kind_with(&View::Shader(0x7e, srv_desc(4)), buffer), NULL_KIND_OTHER);
        assert_eq!(null_kind_with(&View::Shader(0xb0, srv_desc(4)), buffer), NULL_KIND_OTHER);
        assert_eq!(null_kind_with(&View::Unordered(0x7e, 0, srv_desc(4)), buffer), NULL_KIND_OTHER);
        assert_eq!(null_kind_with(&View::Sampler([0; 13]), buffer), NULL_KIND_OTHER);
        let mut placed = [0u32; 14];
        placed[0] = 1;
        assert_eq!(null_kind_with(&View::Placed(false, placed, [0; 16]), buffer), NULL_KIND_BUF_SRV);
        assert_eq!(null_kind_with(&View::Placed(true, placed, [0; 16]), buffer), NULL_KIND_BUF_UAV);
        assert_eq!(null_kind_shape(NULL_KIND_BUF_SRV), 11);
        assert_eq!(null_kind_shape(NULL_KIND_CBV), 0);
        assert_eq!(null_kind_shape(NULL_KIND_BUF_UAV), 0);
    }

    #[test]
    fn a_null_is_elided_only_over_the_same_null() {
        assert!(elides_null(NULL_KIND_CBV, NULL_KIND_CBV, 0, false));
        assert!(!elides_null(NULL_KIND_CBV, NULL_KIND_BUF_SRV, 0, false));
        assert!(!elides_null(NULL_KIND_OTHER, NULL_KIND_OTHER, 0, false));
        // The slot showed a view since, or is made again on purpose.
        assert!(!elides_null(NULL_KIND_CBV, NULL_KIND_CBV, 1 << 32 | 3, false));
        assert!(!elides_null(NULL_KIND_CBV, NULL_KIND_CBV, 0, true));
    }
}

#[cfg(test)]
mod buffer_ahead_tests {
    use super::{View, ahead_is_new, ahead_range};

    #[test]
    fn written_constant_views_are_handed_by_their_range() {
        assert_eq!(ahead_range(&View::Constant(0x1_0000, 256)), Some((0x1_0000, 256)));
        assert_eq!(ahead_range(&View::Constant(0, 256)), None);
        assert_eq!(ahead_range(&View::Constant(0x1_0000, 0)), None);
    }

    #[test]
    fn a_page_is_handed_once_a_frame_a_thread() {
        let page = 0x7_0000_0000u64;
        assert!(ahead_is_new(page + 0x40, 10));
        // Another view in the same 64 KiB page, the same frame: skipped.
        assert!(!ahead_is_new(page + 0x800, 10));
        // The next frame hands it again.
        assert!(ahead_is_new(page + 0x800, 11));
        // Another page is its own.
        assert!(ahead_is_new(page + (1 << super::AHEAD_PAGE), 11));
        // On another thread nothing is shared.
        std::thread::spawn(move || assert!(ahead_is_new(page + 0x40, 11))).join().unwrap();
    }
}

#[cfg(test)]
mod wave6f_tests {
    use super::*;

    #[test]
    fn plane_ring_takes_the_last_singles_and_leaves_the_staged_views() {
        let ring = crate::host::PLANE_RING_SLOTS;
        assert_eq!(singles_for_lists(false), (SINGLES, None));
        let (lists, at) = singles_for_lists(true);
        assert_eq!(lists, SINGLES - ring);
        assert_eq!(at, Some(lists));
        // The ring ends exactly where the staged views begin.
        assert_eq!(at.unwrap() + ring, SINGLES);
        // Plenty of single slots stay with the lists.
        assert!(lists > SINGLES - SINGLES / 256);
    }

    fn ready(keys: &[(u32, u64)]) -> Vec<std::sync::atomic::AtomicU64> {
        let mut slots: Vec<_> = (0..64).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
        for &(at, key) in keys {
            slots[at as usize] = std::sync::atomic::AtomicU64::new(key);
        }
        slots
    }

    fn looked_up(index: &ReadySlots, key: u64) -> Vec<u32> {
        let mut out = Vec::new();
        index.slots_of(key, &mut out);
        assert!(out.iter().all(|&(_, k)| k == key));
        let mut slots: Vec<u32> = out.into_iter().map(|(at, _)| at).collect();
        slots.sort_unstable();
        slots
    }

    #[test]
    fn ended_view_sweep_finds_every_slot_a_key_was_published_in() {
        let index = ReadySlots::new();
        let shows = ready(&[]);
        let shows = |at: u32| shows[at as usize].load(std::sync::atomic::Ordering::Relaxed);
        let (a, b) = ((7u64 << 32) | 5, (9u64 << 32) | 6);
        index.note(a, 3, shows);
        index.note(a, 3, shows);
        index.note(a, 11, shows);
        index.note(b, 4, shows);
        assert_eq!(looked_up(&index, a), [3, 11]);
        assert_eq!(looked_up(&index, b), [4]);
        assert!(looked_up(&index, (7u64 << 32) | 6).is_empty());
        let listed: usize = index.shards.iter().map(|s| s.lock().unwrap().listed).sum();
        assert_eq!(listed, 3);
    }

    #[test]
    fn ended_view_sweep_prunes_slots_shown_again_with_other_keys() {
        let index = ReadySlots::new();
        // Keys of one shard (the view index's low bits are its shard).
        let key = |i: u64| (i << 32) | 64;
        // Slot 1 still shows key(1); the others were made again since.
        let slots = ready(&[(1, key(1))]);
        let shows = |at: u32| slots[at as usize].load(std::sync::atomic::Ordering::Relaxed);
        for i in 0..=READY_PRUNE_MIN as u64 {
            index.note(key(i), (i % 64) as u32, shows);
        }
        let shard = index.shards[64 % READY_SHARDS].lock().unwrap();
        // The pruning kept the key just published and the slot still shown.
        assert!(shard.listed <= 2, "{} still listed", shard.listed);
        assert!(shard.by_key.contains_key(&key(1)));
        assert!(shard.by_key.contains_key(&key(READY_PRUNE_MIN as u64)));
        assert_eq!(shard.prune_at, READY_PRUNE_MIN);
    }

    #[test]
    fn ended_view_sweep_keeps_shared_keys_as_one_list() {
        let mut shard = ReadyShard { by_key: Default::default(), listed: 3, prune_at: 1 };
        let k = 42u64;
        shard.by_key.insert(k, ReadyList::Many(vec![1, 2, 3]));
        // Only slot 2 still shows the key.
        shard.prune(0, &|at| if at == 2 { k } else { 0 });
        assert_eq!(shard.by_key.get(&k), Some(&ReadyList::One(2)));
        assert_eq!(shard.listed, 1);
        shard.prune(0, &|_| 0);
        assert!(shard.by_key.is_empty());
        assert_eq!(shard.listed, 0);
    }

    #[test]
    fn a_frame_reset_takes_the_held_slots_of_ended_views_alone() {
        let key = |generation: u64, i: u64| generation << 32 | i;
        let shows = ready(&[(1, key(2, 5)), (3, key(1, 6)), (8, key(4, 7)), (63, key(3, 5))]);
        let held = AtomicSlotSet::new(64);
        // Slot 2 holds something, but is not published as made; slot 8 is,
        // and holds nothing.
        for at in [1, 2, 3, 63] {
            held.insert(at);
        }
        // Entry 5 is at its third generation, the others are at their first.
        let ended = |i: u32, generation: u32| generation != if i == 5 { 3 } else { 1 };
        assert_eq!(holding_ended(&held, &shows, ended), [(1, key(2, 5))]);
        assert!(holding_ended(&held, &shows, |_, _| false).is_empty());
    }

    #[test]
    fn buffer_range_and_extent_resolves_buffer_bytes_once_for_non_placed_views() {
        let mut srv = [0u32; 10];
        srv[0] = DXGI_FORMAT_UNKNOWN.0 as u32;
        srv[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
        srv[4] = 2; // FirstElement
        srv[6] = 5; // NumElements
        srv[7] = 16; // StructureByteStride
        let view = View::Shader(7, Some(srv));
        let mut lookups = 0usize;
        let out = buffer_range_and_extent_with(&view, |r| {
            lookups += 1;
            assert_eq!(r, 7);
            Some((0x10_0000, 0x1000))
        });
        assert_eq!(lookups, 1);
        assert_eq!(out, Some(((0x10_0020, 80), Some((0x10_0000, 0x1000)))));

        // UAV path also performs a single lookup and honors zero-length early exit.
        // D3D12_UNORDERED_ACCESS_VIEW_DESC: [2..4]=FirstElement (u64), [4]=NumElements, [5]=StructureByteStride.
        let mut uav = [0u32; 10];
        uav[0] = DXGI_FORMAT_UNKNOWN.0 as u32;
        uav[1] = D3D12_UAV_DIMENSION_BUFFER.0 as u32;
        uav[2] = 1; // FirstElement
        uav[4] = 4; // NumElements
        uav[5] = 8; // StructureByteStride
        let view = View::Unordered(9, 0, Some(uav));
        lookups = 0;
        let out = buffer_range_and_extent_with(&view, |r| {
            lookups += 1;
            assert_eq!(r, 9);
            Some((0x20_0000, 0x400))
        });
        assert_eq!(lookups, 1);
        assert_eq!(out, Some(((0x20_0008, 32), Some((0x20_0000, 0x400)))));

        // Zero-length buffer view returns None without touching extent.
        uav[4] = 0;
        lookups = 0;
        assert_eq!(
            buffer_range_and_extent_with(&View::Unordered(9, 0, Some(uav)), |_| {
                lookups += 1;
                Some((0x20_0000, 0x400))
            }),
            None
        );
        assert_eq!(lookups, 1);

        // Placed buffer view avoids buffer_bytes entirely and keeps view_extent semantics.
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 0x2000;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&srv);
        desc[10] = 0x30_0000;
        let out = buffer_range_and_extent_with(&View::Placed(false, resource, desc), |_| {
            panic!("placed view must not query resource::buffer_bytes");
        });
        assert_eq!(out, Some(((0x30_0020, 80), Some((0x30_0000, 0x2000)))));
    }

    #[test]
    fn single_decode_stride_and_kind_match_helpers() {
        let mut srv = [0u32; 10];
        srv[0] = 42; // integer format (R32_UINT-family in console numbering)
        srv[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
        let view = View::Shader(1, Some(srv));
        let elements = view_elements(&view);
        assert_eq!(stride_from_elements(elements), view_stride(&view));
        assert_eq!(kind_from_elements(elements), view_kind(&view));
        assert_eq!(stride_from_elements(None), None);
        assert_eq!(kind_from_elements(None), 0);
    }
}

#[cfg(test)]
mod fastmirror_tests {
    use super::*;

    #[test]
    fn strides_elide_unchanged_wc_writes_and_update_on_change() {
        let mut backing = vec![0xDEAD_BEEFu32; 16];
        let strides = Strides::with_len((), backing.as_mut_ptr(), backing.len());

        // Matches initial RAM shadow (0): WC mapping is not touched.
        assert!(!write_stride(Some(&strides), 3, 0));
        assert_eq!(strides.held_for_test(3), 0);
        // SAFETY: test owns `backing` exclusively here.
        assert_eq!(unsafe { backing.as_ptr().add(3).read_volatile() }, 0xDEAD_BEEF);

        // First change writes both RAM shadow and mapped dword.
        assert!(write_stride(Some(&strides), 3, 16));
        assert_eq!(strides.held_for_test(3), 16);
        assert_eq!(unsafe { backing.as_ptr().add(3).read_volatile() }, 16);

        // Repeating the same value elides the WC write (sentinel stays untouched).
        unsafe { backing.as_mut_ptr().add(3).write_volatile(0xCAFE_BABE) };
        assert!(!write_stride(Some(&strides), 3, 16));
        assert_eq!(unsafe { backing.as_ptr().add(3).read_volatile() }, 0xCAFE_BABE);

        // Clearing back to 0 writes again.
        assert!(write_stride(Some(&strides), 3, 0));
        assert_eq!(strides.held_for_test(3), 0);
        assert_eq!(unsafe { backing.as_ptr().add(3).read_volatile() }, 0);

        // Out-of-bounds slot and `None` table are ignored.
        assert!(!write_stride(Some(&strides), 16, 4));
        assert!(!write_stride(None::<&Strides<()>>, 0, 4));

        // With `Mirror` active, `Strides::held` stays empty (zero duplicate RAM)
        // and `write_stride_with` delegates WC elision to `Mirror::stride_changes`.
        let mut mbacking = vec![0xDEAD_BEEFu32; 8];
        let mstrides = Strides::with_len((), mbacking.as_mut_ptr(), 0);
        let mirror = crate::renderopt::Mirror::allocate(8, 8);
        assert!(!write_stride_with(Some(&mstrides), Some(&mirror), 2, 0));
        assert_eq!(unsafe { mbacking.as_ptr().add(2).read_volatile() }, 0xDEAD_BEEF);
        assert!(write_stride_with(Some(&mstrides), Some(&mirror), 2, 32));
        assert_eq!(unsafe { mbacking.as_ptr().add(2).read_volatile() }, 32);
        unsafe { mbacking.as_mut_ptr().add(2).write_volatile(0xBEEF_CAFE) };
        assert!(!write_stride_with(Some(&mstrides), Some(&mirror), 2, 32));
        assert_eq!(unsafe { mbacking.as_ptr().add(2).read_volatile() }, 0xBEEF_CAFE);
    }

    #[test]
    fn strides_disjoint_slots_are_thread_safe() {
        struct SharedStrides(Strides<()>);
        // SAFETY: test threads write strictly disjoint indices within `backing`.
        unsafe impl Sync for SharedStrides {}

        let mut backing = vec![0u32; 6 * 128];
        let base = backing.as_mut_ptr() as usize;
        let strides = SharedStrides(Strides::with_len((), backing.as_mut_ptr(), backing.len()));
        let strides_ref = &strides;
        std::thread::scope(|scope| {
            for t in 0..6u32 {
                scope.spawn(move || {
                    for i in 0..128u32 {
                        let slot = t * 128 + i;
                        let val = (t + 1) * 1000 + i;
                        assert!(write_stride(Some(&strides_ref.0), slot, val));
                        assert!(!write_stride(Some(&strides_ref.0), slot, val));
                        assert_eq!(strides_ref.0.held_for_test(slot), val);
                    }
                });
            }
        });
        for t in 0..6u32 {
            for i in 0..128u32 {
                let slot = t * 128 + i;
                let val = (t + 1) * 1000 + i;
                // SAFETY: all writer threads joined.
                assert_eq!(unsafe { (base as *const u32).add(slot as usize).read_volatile() }, val);
            }
        }
    }

    #[test]
    fn write_slot_shape_skips_unchanged_stores() {
        let mut backing = vec![0u32; 8];
        let shifts = Shifts {
            buffer: (),
            card: backing.as_mut_ptr(),
            held: (0..8).map(|_| std::sync::atomic::AtomicU8::new(0)).collect(),
            shape: (0..8).map(|_| std::sync::atomic::AtomicU8::new(0)).collect(),
        };
        write_slot_shape(Some(&shifts), 5, 11);
        assert_eq!(shifts.shape[5].load(std::sync::atomic::Ordering::Relaxed), 11);
        write_slot_shape(Some(&shifts), 5, 11);
        assert_eq!(shifts.shape[5].load(std::sync::atomic::Ordering::Relaxed), 11);
        write_slot_shape(Some(&shifts), 5, UAV_SHAPE | 11);
        assert_eq!(shifts.shape[5].load(std::sync::atomic::Ordering::Relaxed), UAV_SHAPE | 11);
    }

    #[test]
    fn simple_bundle_requires_one_unbroken_source_range() {
        assert!(consecutive_slots(&[91]));
        assert!(consecutive_slots(&(23..5023).collect::<Vec<_>>()));
        assert!(consecutive_slots(&[u32::MAX - 1, u32::MAX]));
        assert!(!consecutive_slots(&[u32::MAX, 0]));
        assert!(!consecutive_slots(&[3, 4, 4]));
        assert!(!consecutive_slots(&[3, 4, 6]));
        assert!(!consecutive_slots(&[4, 3]));
    }

    #[test]
    fn bundle_batches_preserve_sources_and_metadata_across_range_boundaries() {
        fn check(slots: &[u32], expected: &[(usize, usize)]) {
            let mut handles = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); BUNDLE_RANGES];
            let mut sizes = [0; BUNDLE_RANGES];
            let mut copies = Vec::new();
            let mut metadata = Vec::new();
            let mut batches = Vec::new();
            while copies.len() < slots.len() {
                let base = copies.len();
                let (n, ranges) = bundle_batch(
                    &slots[base..], &mut handles, &mut sizes,
                    |from| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: from as usize },
                    |k, from| {
                        assert_eq!(base + k as usize, metadata.len());
                        metadata.push(from);
                    },
                );
                assert!(n > 0 && ranges > 0);
                batches.push((n, ranges));
                for i in 0..ranges {
                    copies.extend((0..sizes[i]).map(|j| handles[i].ptr as u32 + j));
                }
                assert_eq!(copies.len(), base + n);
            }
            assert_eq!(batches, expected);
            assert_eq!(copies, slots);
            assert_eq!(metadata, slots);
        }
        check(&(7..5007).collect::<Vec<_>>(), &[(5000, 1)]);
        check(&[9, 9, 10, 8, u32::MAX, 0, 1], &[(7, 5)]);
        let slots: Vec<_> = (0..64).map(|i| i * 2).chain(127..200).chain([5, 6, 8]).collect();
        check(&slots, &[(140, 66)]);
        check(&[1; 129], &[(128, 128), (1, 1)]);
        let slots: Vec<_> = (0..128).map(|i| i * 2).chain(255..328).chain([5, 6, 8]).collect();
        check(&slots, &[(201, 128), (3, 2)]);
    }

    #[test]
    fn copy_memo_probes_wrap_and_survive_failed_refresh_and_replacement() {
        use std::sync::Arc;
        let mut memo = CopyMemo::<u64>::default();
        let keys: Vec<_> = (1..1_000_000u64)
            .filter(|&a| CopyMemo::<u64>::slot_index(a, 64) == LIST_MEMO_SLOTS - 1)
            .take(5).collect();
        assert_eq!(keys.len(), 5);
        let mut owners: Vec<_> = keys.iter().copied().map(Arc::new).collect();
        let get = |memo: &mut CopyMemo<u64>, i: usize, owner: Option<&Arc<u64>>, hit: bool| {
            memo.get_or_insert_with(
                1, 1, 1, keys[i], 64, || 1, || 1, |v| {
                    assert!(hit);
                    assert_eq!(*v, keys[i]);
                }, |_, _| {
                    assert!(!hit);
                    owner.cloned()
                },
            )
        };
        for (i, owner) in owners.iter().take(4).enumerate() {
            assert!(get(&mut memo, i, Some(owner), false).is_some());
        }
        owners[1] = Arc::new(keys[1]);
        assert!(get(&mut memo, 1, None, false).is_none());
        assert!(get(&mut memo, 3, None, true).is_some());
        assert!(get(&mut memo, 1, Some(&owners[1]), false).is_some());
        assert!(get(&mut memo, 4, Some(&owners[4]), false).is_some());
        for i in 1..5 {
            assert!(get(&mut memo, i, None, true).is_some());
        }
        assert!(get(&mut memo, 0, None, false).is_none());
        assert_eq!(memo.occupied.len(), 4);
        memo.clear();
        assert!(owners.iter().all(|o| Arc::weak_count(o) == 0));
    }

    #[test]
    fn copy_memo_retains_aligned_tables_across_second_pass() {
        use std::sync::Arc;
        let mut memo = CopyMemo::default();
        let owners: Vec<_> = (0..5000).map(Arc::new).collect();
        for stride in [64, 256, 1024, 2048, 4096] {
            memo.clear();
            for pass in 0..2 {
                for (i, owner) in owners.iter().enumerate() {
                    let address = 0x1_0000_0000 + i as u64 * stride;
                    let found = memo.get_or_insert_with(
                        1, 1, 1, address, 256, || 1, || 1, |_| {}, |_, _| {
                            assert_eq!(pass, 0, "miss at stride {stride}, index {i}");
                            Some(owner.clone())
                        },
                    );
                    assert!(Arc::ptr_eq(&found.unwrap(), owner));
                }
            }
        }
    }

    #[test]
    fn copy_memo_holds_5000_ranges_and_clears_via_occupied_and_full_sweep() {
        use std::sync::Arc;

        let mut memo: CopyMemo<u64> = CopyMemo::default();
        let count = 5_000usize;
        let owners: Vec<Arc<u64>> = (0..count).map(|i| Arc::new(i as u64)).collect();
        let addr = |i: usize| 0x1_0000_0000u64 + (i as u64) * 0x1000;

        // First pass populates the memo (simulating mirror_for_heap_pass).
        let mut misses = 0usize;
        let mut hits = 0usize;
        for (i, owner) in owners.iter().enumerate() {
            let v = memo
                .get_or_insert_with(0x1000, 1, 1, addr(i), 256, || 1, || 1, |_| hits += 1, |_, _| {
                    misses += 1;
                    Some(owner.clone())
                })
                .expect("populate");
            assert_eq!(*v, i as u64);
        }
        assert_eq!((misses, hits), (count, 0));

        // Second pass (simulating buffer_copy_watched). The direct-mapped
        // cache hit only 3,762 of these 5,000 page-aligned ranges.
        let mut second_hits = 0usize;
        for (i, owner) in owners.iter().enumerate() {
            let v = memo
                .get_or_insert_with(0x1000, 1, 1, addr(i), 256, || 1, || 1, |_| second_hits += 1, |_, _| {
                    Some(owner.clone())
                })
                .expect("second pass");
            assert_eq!(*v, i as u64);
        }
        assert!(second_hits >= 4_900, "expected >=4900/5000 hits, got {second_hits}");

        // Push past half capacity to exercise the full-sweep clear branch.
        let extra_owners: Vec<Arc<u64>> = (0..4_000usize).map(|i| Arc::new(100_000 + i as u64)).collect();
        for (i, owner) in extra_owners.iter().enumerate() {
            memo.get_or_insert_with(0x1000, 1, 1, addr(count + i), 256, || 1, || 1, |_| {}, |_, _| Some(owner.clone()));
        }
        assert_eq!(memo.occupied.len(), LIST_MEMO_SLOTS / 2);
        memo.clear_for(0x1000);
        assert!(memo.occupied.is_empty());
        assert!(memo.slots.iter().all(Option::is_none));

        // Small draw below half capacity: clear_for drains only `occupied`.
        for i in 0..8 {
            memo.get_or_insert_with(0x2000, 2, 1, addr(i), 256, || 2, || 1, |_| {}, |_, _| Some(owners[i].clone()));
        }
        assert_eq!(memo.occupied.len(), 8);
        memo.clear_for(0x2000);
        assert!(memo.occupied.is_empty());
        assert!(memo.slots.iter().all(Option::is_none));

        // Repeated dead-weak evictions never grow `occupied` past half capacity.
        for i in 0..(LIST_MEMO_SLOTS + 100) {
            let temp = Arc::new(i as u64);
            memo.get_or_insert_with(0x3000, 3, 1, 0x9000, 64, || 3, || 1, |_| {}, |_, _| Some(temp.clone()));
            drop(temp);
        }
        assert_eq!(memo.occupied.len(), 1);
        memo.clear();
        assert!(memo.occupied.is_empty());
        assert!(memo.slots.iter().all(Option::is_none));
    }

    #[test]
    fn replace_kept_fast_path_skips_lock_when_both_none_and_is_thread_safe() {
        let kept: Vec<Mutex<Option<u32>>> = (0..64).map(|_| Mutex::new(None)).collect();
        let bits = AtomicSlotSet::new(64);

        // Hold slot 5's mutex on this thread: None -> None must return without
        // attempting to lock slot 5 (would deadlock otherwise).
        let guard = kept[5].lock().unwrap();
        let old = replace_kept_slot(&kept, Some(&bits), 5, None, PartialEq::eq, |_| {
            panic!("title slot must not call mark_dynamic");
        });
        assert_eq!(old, None);
        drop(guard);

        // Full lifecycle: None -> Some(10) -> Some(10) -> Some(20) -> None.
        assert_eq!(replace_kept_slot(&kept, Some(&bits), 5, Some(10), PartialEq::eq, |_| panic!("unexpected")), None);
        assert!(bits.contains(5));
        assert_eq!(replace_kept_slot(&kept, Some(&bits), 5, Some(10), PartialEq::eq, |_| panic!("unexpected")), None);
        assert!(bits.contains(5));
        assert_eq!(replace_kept_slot(&kept, Some(&bits), 5, Some(20), PartialEq::eq, |_| panic!("unexpected")), Some(10));
        assert!(bits.contains(5));
        assert_eq!(replace_kept_slot(&kept, Some(&bits), 5, None, PartialEq::eq, |_| panic!("unexpected")), Some(20));
        assert!(!bits.contains(5));

        // Dynamic path (`title_bits = None`) still notifies `mark_dynamic`.
        let mut marks = Vec::new();
        assert_eq!(replace_kept_slot(&kept, None, 7, Some(1), PartialEq::eq, |on| marks.push(on)), None);
        assert_eq!(replace_kept_slot(&kept, None, 7, Some(1), PartialEq::eq, |on| marks.push(on)), None);
        assert_eq!(replace_kept_slot(&kept, None, 7, None, PartialEq::eq, |on| marks.push(on)), Some(1));
        assert_eq!(marks, [true, true, false]);

        // 6-thread disjoint-slot safety.
        let kept_wide: Vec<Mutex<Option<u32>>> = (0..6 * 64).map(|_| Mutex::new(None)).collect();
        let bits_wide = AtomicSlotSet::new(6 * 64);
        std::thread::scope(|scope| {
            for t in 0..6u32 {
                let kept_ref = &kept_wide;
                let bits_ref = &bits_wide;
                scope.spawn(move || {
                    for i in 0..64u32 {
                        let slot = t * 64 + i;
                        assert_eq!(replace_kept_slot(kept_ref, Some(bits_ref), slot, None, PartialEq::eq, |_| {}), None);
                        assert_eq!(replace_kept_slot(kept_ref, Some(bits_ref), slot, Some(slot), PartialEq::eq, |_| {}), None);
                        assert!(bits_ref.contains(slot));
                        assert_eq!(replace_kept_slot(kept_ref, Some(bits_ref), slot, Some(slot), PartialEq::eq, |_| {}), None);
                        if i % 2 == 0 {
                            assert_eq!(replace_kept_slot(kept_ref, Some(bits_ref), slot, None, PartialEq::eq, |_| {}), Some(slot));
                            assert!(!bits_ref.contains(slot));
                        }
                    }
                });
            }
        });
        for slot in 0..6 * 64u32 {
            let expected = (slot % 2 == 1).then_some(slot);
            assert_eq!(bits_wide.contains(slot), expected.is_some());
            assert_eq!(*kept_wide[slot as usize].lock().unwrap(), expected);
        }
    }

    #[test]
    fn update_buffer_membership_without_mirror_tracks_transitions_and_heap_pass() {
        let buffers = AtomicSlotSet::new(64);
        let changed = AtomicChangeSet::new(64);

        // Non-buffer on empty slot: no change queued.
        update_buffer_membership(&buffers, &changed, None, 4, false, Some(By::Write));
        assert!(!buffers.contains(4));
        assert!(changed.is_empty());

        // Insert buffer by Write queues change.
        update_buffer_membership(&buffers, &changed, None, 4, true, Some(By::Write));
        assert!(buffers.contains(4));
        assert_eq!(drain_buffer_changes(&changed), [4]);

        // Steady-state buffer by HeapPass keeps membership and queues nothing.
        update_buffer_membership(&buffers, &changed, None, 4, true, Some(By::HeapPass));
        assert!(buffers.contains(4));
        assert!(changed.is_empty());

        // Leaving buffer set removes membership and queues change.
        update_buffer_membership(&buffers, &changed, None, 4, false, Some(By::Write));
        assert!(!buffers.contains(4));
        assert_eq!(drain_buffer_changes(&changed), [4]);
    }
}
