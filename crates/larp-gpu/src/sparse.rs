//! Buffers whose card memory follows their use: ray tracing's structure memory and positions'
//! pool (`crate::rt`) and the buffers of streamed geometry's pieces (`crate::pieces`), named by
//! addresses that must not change but used in a part of their size.
//!
//! A [`Sparse`] is a D3D12 reserved buffer (`CreateReservedResource`): its address range is its
//! whole size, and card memory is mapped into it chunk by chunk, a chunk a whole number of
//! 64 KiB tiles (`ID3D12CommandQueue::UpdateTileMappings`, whose ranges count "in tiles (not
//! bytes)"; a reserved resource may "have tiles from multiple heaps"). The memory of a chunk is
//! a piece of a heap of `crate::heaps` (kind `Card`, [`crate::heaps::Tiles`]), counted in the
//! memory account (`crate::hostmem`, the pool of the buffer's [`Class`]) while the chunk holds
//! it and back in the heaps when it does not. A buffer's layout is row-major, reserved or not, so its bytes
//! are where a whole buffer's are.
//!
//! Reserved resources need tiled resources tier 1 (`D3D12_FEATURE_D3D12_OPTIONS`); below it
//! they "cannot be used, not even for buffers". There, or where the creation fails,
//! [`Sparse::new`] makes nothing and the caller makes the buffer whole.
//!
//! "Mappings start off all NULL when a resource is initially created", and on tier 1 "GPU
//! reads or writes to NULL mappings are undefined": nothing may touch a chunk that is not
//! mapped. So what uses bytes of a buffer holds a [`Span`] of them ([`Sparse::span`]): each
//! chunk it touches counts one more user, and a chunk with no memory takes its piece then, at
//! the call, so that a want of heap memory is known where the work can still be refused. The
//! span's drop counts the users down. A chunk is unmapped (no memory), taken (its piece, the
//! mapping not yet on a queue) or mapped. A taken chunk whose users go to none gives its piece
//! back at once: nothing on a queue maps it. A mapped chunk idle for [`idle_timeout_us`] is
//! unmapped: a structure freed and another built in its place a frame later costs no queue
//! operation. Past the card's budget, at streaming pressure 3 or more, or while the card
//! recovers from a spill (`crate::cardmem::recovering`), that is 0.5 s instead of 2 s: an
//! underground garage's structures go back in time for the drive out. (Ported from VODKA
//! v0.7.7 `7132b81`, GPL-3.0-or-later.)
//!
//! Acceleration structures (the ray-tracing specification, "Acceleration structure memory
//! restrictions"): "if a tile is ever mapped into an ASB and a non-ASB simultaneously ... this
//! is an error", so a piece is in one buffer at a time: it goes back to the heaps only after
//! its mapping to NULL has run ([`send`]), and a buffer that ends maps its chunks to NULL
//! before its pieces go. "Mapping a tile into or out of an acceleration structure invalidates
//! that tile's contents": a chunk is mapped before the first build into it, and unmapped only
//! with no user, so with no structure that lies in it.
//!
//! The queue operations ([`send`], from `Host::submit` beside the layer's other sends, ahead of
//! the submission's lists and under the submission lock): every taken chunk is mapped, on the
//! graphics queue, the send marked so that every compute submission from here on goes behind
//! it; every chunk to be unmapped is mapped to NULL there, behind every compute flight in the
//! air, and its piece goes back once the submission has finished (`crate::host::retire`). All
//! of a buffer's mappings go to the one queue, so they run in the order they were decided. A
//! span taken while a list is recorded has its chunks mapped at the start of the next
//! submission, whichever it is, ahead of that submission's lists; the list is submitted then or
//! later, behind the mapping in the graphics queue's order or by the compute queue's wait for
//! the sends.
//!
//! The pieces' buffers ([`Class::Geometry`]) are written from the copy queue (a piece's bytes
//! going up, `Host::pieces_send`), which nothing above orders against the graphics queue. So
//! every send that maps a chunk of theirs is followed by a signal of a fence of its own on the
//! graphics queue (`Host::geometry_tiles_sent`), and the copy queue waits for it before the
//! copies of that submission or any later one (`Host::copies_behind_tiles`): a copy into a
//! piece runs with the piece's chunks mapped. With resource-wide ordering, also signal for
//! idle unmaps: a later copy can write another chunk of the same live buffer. Dead buffers
//! cannot receive new copies. Before unmapping, graphics always waits on copies already
//! submitted (`Host::tiles_send`). Geometry still needs tier 2 for reads rounded past a
//! piece's end into an unmapped chunk to give zeros.
//!
//! Lock order: [`SPARSE`] is taken under any of `crate::rt`'s locks (a span dropped with a
//! structure's record, a range of the positions' pool, what a top level holds or what a heap
//! slot shows, under the lock of what held it) and under `crate::pieces`' state (a piece's
//! span taken and dropped), never before one. No piece is taken or given back under it, as
//! that can make or release a heap in the driver, which was seen to take up to 55 ms: every
//! other span, and the submission, would wait for it. The submission lock is held around
//! [`send`] and never taken under [`SPARSE`]; nothing is retired under it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// D3D12's tile.
const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;

/// How long a mapped chunk stands with no user before it is unmapped, in microseconds.
const NORMAL_IDLE_US: u64 = 2_000_000;
/// [`NORMAL_IDLE_US`] under pressure ([`idle_timeout_for`]).
const PRESSURE_IDLE_US: u64 = 500_000;

/// The idle time at streaming pressure `level`: [`PRESSURE_IDLE_US`] at 3 or
/// more, while the card recovers from a spill, or past the budget
/// (`over_budget`, asked only when the rest do not decide).
fn idle_timeout_for(level: u32, recovering: bool, over_budget: impl FnOnce() -> bool) -> u64 {
    if level >= 3 || recovering || over_budget() {
        PRESSURE_IDLE_US
    } else if level == 2 {
        // Pressure can linger at the margin after a burst. Keep a full
        // second of reuse for quick reversals before returning tiles.
        1_000_000
    } else {
        NORMAL_IDLE_US
    }
}

fn idle_timeout_us() -> u64 {
    idle_timeout_for(crate::cardmem::pressure_level(), crate::cardmem::recovering(), || {
        // Avoid taking the card figures lock on every calm submission.
        // Like cardmem's frame sample, expire the hint even if frames stop.
        thread_local! {
            static CALM: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
        }
        let frame = crate::frame::current();
        let now = crate::host::now_us();
        if CALM.get().is_some_and(|(last, until)| frame == last && now < until) {
            return false;
        }
        let over = crate::cardmem::figures().is_some_and(|f| f.over_budget());
        if !over {
            CALM.set(Some((frame, now + 50_000)));
        }
        over
    })
}

/// Last idle start eligible this submission. Sample pressure only once
/// the oldest chunk could expire, before taking the registry lock.
fn idle_cutoff(now: u64, oldest: u64, timeout: impl FnOnce() -> u64) -> Option<u64> {
    if now.saturating_sub(oldest) < PRESSURE_IDLE_US {
        return None;
    }
    now.checked_sub(timeout()).filter(|&cutoff| oldest <= cutoff)
}

/// What a buffer is for, for the counts.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// The positions' pool.
    Positions = 0,
    /// The title's structure memory.
    Structures = 1,
    /// The buffers of streamed geometry's pieces.
    Geometry = 2,
}

/// How many [`Class`]es there are.
const CLASSES: usize = 3;

impl Class {
    /// The pool of the memory account its chunks' memory is counted in.
    fn pool(self) -> crate::hostmem::Pool {
        match self {
            Class::Positions | Class::Structures => crate::hostmem::Pool::RayTracing,
            Class::Geometry => crate::hostmem::Pool::Geometry,
        }
    }

    /// The least tiled resources tier a buffer of it is reserved at: where nothing touches a
    /// chunk that is not mapped, the first; where a read or a late write may (module comment,
    /// the pieces' buffers), the second.
    fn tier(self) -> i32 {
        match self {
            Class::Positions | Class::Structures => D3D12_TILED_RESOURCES_TIER_1.0,
            Class::Geometry => D3D12_TILED_RESOURCES_TIER_2.0,
        }
    }
}

/// A reserved buffer, mapped where it is used. Its memory is let go when the last holder drops
/// it: the owner and every [`Span`] of it.
pub(crate) struct Sparse {
    id: u64,
    resource: ID3D12Resource,
    width: u64,
    /// A chunk's bytes: whole tiles.
    chunk: u64,
    class: Class,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Sparse {}
// SAFETY: as above.
unsafe impl Sync for Sparse {}

/// Chunks `first` to `last` of a [`Sparse`] in use: mapped from the next submission on, and not
/// unmapped while the span is held.
pub(crate) struct Span {
    sparse: Arc<Sparse>,
    first: u32,
    last: u32,
}

/// A chunk with memory: its users, its piece, whether its mapping was sent, and since when it
/// has had no user (the time its last user went, in [`crate::host::now_us`]'s microseconds).
struct Chunk<T = crate::heaps::Tiles> {
    users: u32,
    tiles: T,
    mapped: bool,
    idle_at: Option<u64>,
}

/// A buffer alive, by its id: its chunks with memory, by index. `dead`: its owner and spans are
/// gone; its mapped chunks are mapped to NULL at the next [`send`], then it goes.
struct Entry {
    resource: ID3D12Resource,
    chunk: u64,
    width: u64,
    class: Class,
    chunks: BTreeMap<u32, Chunk>,
    dead: bool,
}

/// The buffers alive and the work for the next [`send`]: chunks taken (to be mapped), chunks
/// whose last user went (by that time, oldest first; one used again since is passed over), and
/// buffers ended with chunks mapped.
struct Registry {
    buffers: BTreeMap<u64, Entry>,
    next: u64,
    to_map: BTreeSet<(u64, u32)>,
    idle: VecDeque<(u64, u64, u32)>,
    dead: Vec<u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Registry {}

static SPARSE: Mutex<Registry> =
    Mutex::new(Registry { buffers: BTreeMap::new(), next: 0, to_map: BTreeSet::new(), idle: VecDeque::new(), dead: Vec::new() });

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    let _wait = larp_tracy::zone!("reserved buffers' lock");
    SPARSE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether [`send`] has immediate work (`to_map` or `dead` non-empty):
/// set under [`SPARSE`]'s lock, read without it.
static URGENT: AtomicBool = AtomicBool::new(false);

/// Start of the oldest idle interval (`u64::MAX` when empty). Keeping
/// the start lets pressure changes advance or postpone an existing wake.
static NEXT_IDLE_US: AtomicU64 = AtomicU64::new(u64::MAX);

/// The device's tiled resources tier, asked once (-1: not yet).
static TIER: AtomicI32 = AtomicI32::new(-1);

/// Per [`Class`]: reserved buffers alive, their bytes, bytes of chunks with memory, chunks
/// mapped; buffers made whole in place of reserved ones and spans refused for want of heap
/// memory, since the start; chunks mapped and unmapped since the last report.
static BUFFERS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static RESERVED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static HELD: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPPED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static WHOLE: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static REFUSED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static UNMAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

/// The device's tiled resources tier (0 where it is not known).
fn tier(device: &ID3D12Device) -> i32 {
    let known = TIER.load(Ordering::Relaxed);
    if known >= 0 {
        return known;
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
    };
    let mut tier = if asked.is_ok() { options.TiledResourcesTier.0 } else { 0 };
    // NVIDIA's driver can exhaust GPU address mappings under vkd3d
    // (PR #204). Leave Radeon and native Windows on their existing path.
    let whole = std::env::var("LARP_WINE_NO_SPARSE").map_or_else(
        |_| crate::host::on_wine() && larp_shader::emit::host_nvidia(),
        |v| v.trim() != "0",
    );
    if whole && tier >= D3D12_TILED_RESOURCES_TIER_1.0 {
        tracing::info!(tier, "LARP_WINE_NO_SPARSE: using whole buffers");
        TIER.store(0, Ordering::Relaxed);
        return 0;
    }
    // `LARP_RT_WHOLE`: the buffers are made whole whatever the device has, for a frame
    // capture: a replay builds the structures again in buffers it maps itself, and one of a
    // capture with reserved buffers stopped the card in a structure build (NVIDIA Nsight
    // Graphics 2026.4 under Proton; whether the mappings are why is not shown).
    if tier >= D3D12_TILED_RESOURCES_TIER_1.0 && std::env::var_os("LARP_RT_WHOLE").is_some() {
        tracing::info!(
            tier,
            "LARP_RT_WHOLE: ray tracing's structure memory and positions' pool are made whole although the host \
             device has tiled resources"
        );
        tier = 0;
        TIER.store(tier, Ordering::Relaxed);
        return tier;
    }
    TIER.store(tier, Ordering::Relaxed);
    if tier < D3D12_TILED_RESOURCES_TIER_1.0 {
        tracing::warn!(
            tier,
            "no tiled resources on the host device: ray tracing's structure memory and positions' pool and the buffers of \
             streamed geometry are made whole"
        );
    } else {
        tracing::info!(
            tier,
            "tiled resources on the host device: ray tracing's structure memory and positions' pool are reserved buffers, \
             mapped where they are used; the buffers of streamed geometry too from tier 2"
        );
    }
    tier
}

/// A buffer of `class` was made whole where a reserved one was asked for (counted).
pub(crate) fn whole(class: Class) {
    WHOLE[class as usize].fetch_add(1, Ordering::Relaxed);
}

/// A non-empty byte width rounded up to whole chunks, or `None` where that
/// passes `u64::MAX` (`next_multiple_of` would wrap in release builds).
fn round_up_to_chunk(size: u64, chunk: u64) -> Option<u64> {
    if chunk == 0 {
        return None;
    }
    let size = size.max(1);
    match size % chunk {
        0 => Some(size),
        rest => size.checked_add(chunk - rest),
    }
}

/// The first and last chunk a byte span touches, clamped to the buffer. A
/// zero-length use still holds the byte at `at`; an end past `u64::MAX`
/// saturates and covers the rest of the buffer instead of wrapping back to
/// an earlier chunk.
fn span_chunks(width: u64, chunk: u64, at: u64, len: u64) -> Option<(u32, u32)> {
    if chunk == 0 || at >= width {
        return None;
    }
    let end = at.saturating_add(len.max(1)).min(width);
    Some(((at / chunk) as u32, ((end - 1) / chunk) as u32))
}

/// Chunks `first` to `last` count a user more, and those with no memory take one of `pieces`
/// each (`taken` is told of them). Where there are too few of these nothing is counted: how
/// many it takes.
fn hold<T>(
    chunks: &mut BTreeMap<u32, Chunk<T>>, first: u32, last: u32, pieces: &mut Vec<T>, mut taken: impl FnMut(u32),
) -> Option<usize> {
    let bare = (last - first) as usize + 1 - chunks.range(first..=last).count();
    if bare > pieces.len() {
        return Some(bare);
    }
    // The last chunk first, as the pieces come off their end: those cut side by side from a
    // heap then lie in neighbouring chunks, which are mapped as one range.
    for c in (first..=last).rev() {
        if let Some(k) = chunks.get_mut(&c) {
            k.users += 1;
            k.idle_at = None;
        } else if let Some(tiles) = pieces.pop() {
            chunks.insert(c, Chunk { users: 1, tiles, mapped: false, idle_at: None });
            taken(c);
        }
    }
    None
}

impl Sparse {
    /// A reserved buffer of `size` bytes (on `chunk`, whole tiles) starting in `state`, with
    /// unordered access, nothing mapped. `None` below the tiled resources tier its class needs
    /// ([`Class::tier`]) or where it cannot be made (said once): the caller makes the buffer
    /// whole.
    pub(crate) fn new(size: u64, chunk: u64, state: D3D12_RESOURCE_STATES, class: Class) -> Option<Arc<Sparse>> {
        let host = crate::host::host()?;
        if tier(&host.device) < class.tier() || chunk == 0 || !chunk.is_multiple_of(TILE) {
            return None;
        }
        let width = round_up_to_chunk(size, chunk)?;
        if width / chunk > u64::from(u32::MAX) {
            return None;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        let _driver = larp_tracy::zone!("driver: a reserved buffer made");
        // SAFETY: plain creation of a buffer.
        let r = unsafe { host.device.CreateReservedResource(&desc, state, None, &mut made) };
        let Some(resource) = r.as_ref().ok().and(made) else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(error = ?r.err(), size, "a reserved buffer could not be made: made whole instead (said once)");
            });
            return None;
        };
        let id = {
            let mut r = registry();
            let id = r.next;
            r.next += 1;
            r.buffers.insert(
                id,
                Entry { resource: resource.clone(), chunk, width, class, chunks: BTreeMap::new(), dead: false },
            );
            id
        };
        BUFFERS[class as usize].fetch_add(1, Ordering::Relaxed);
        RESERVED[class as usize].fetch_add(width, Ordering::Relaxed);
        Some(Arc::new(Sparse { id, resource, width, chunk, class }))
    }

    /// The buffer (its width the size asked for, on its chunk).
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// A span of the `len` bytes at `at` (from its start): every chunk they touch counts a user
    /// more, and one with no memory takes a piece of a heap now. `None` (counted, said once)
    /// where a piece cannot be had: nothing is taken. `None` too for bytes past its end (not
    /// reached: its users' ranges lie in it). The pieces are had with the lock let go (module
    /// comment, "Lock order"), and what has memory by then is looked at anew.
    pub(crate) fn span(self: &Arc<Self>, at: u64, len: u64) -> Option<Span> {
        let (first, last) = span_chunks(self.width, self.chunk, at, len)?;
        let host = crate::host::host()?;
        // (those left over, another thread having been quicker, go back behind the lock)
        let mut pieces = Vec::new();
        loop {
            let wanted = {
                let mut r = registry();
                let Registry { buffers, to_map, .. } = &mut *r;
                let entry = buffers.get_mut(&self.id)?;
                let wanted = hold(&mut entry.chunks, first, last, &mut pieces, |c| {
                    to_map.insert((self.id, c));
                    HELD[self.class as usize].fetch_add(self.chunk, Ordering::Relaxed);
                });
                if wanted.is_none() && !r.to_map.is_empty() {
                    URGENT.store(true, Ordering::Release);
                }
                wanted
            };
            let Some(wanted) = wanted else { return Some(Span { sparse: self.clone(), first, last }) };
            while pieces.len() < wanted {
                let piece =
                    crate::heaps::tiles(&host.device, crate::heaps::Kind::Card, self.class.pool(), self.chunk);
                let Some(piece) = piece else {
                    REFUSED[self.class as usize].fetch_add(1, Ordering::Relaxed);
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            bytes = self.chunk,
                            "no heap memory for a chunk of a reserved buffer: what would use it is refused (said once, \
                             counted)"
                        );
                    });
                    return None;
                };
                pieces.push(piece);
            }
        }
    }
}

impl Drop for Sparse {
    /// Its chunks that are not mapped give their pieces back now; those mapped are mapped to
    /// NULL at the next [`send`], and the buffer goes then. (No span of it is left: each holds
    /// it.)
    fn drop(&mut self) {
        let ended = {
            let mut r = registry();
            let Some(entry) = r.buffers.get_mut(&self.id) else { return };
            let before = entry.chunks.len() as u64;
            entry.chunks.retain(|_, k| k.mapped);
            let freed = before - entry.chunks.len() as u64;
            HELD[self.class as usize].fetch_sub(freed * self.chunk, Ordering::Relaxed);
            if entry.chunks.is_empty() {
                RESERVED[self.class as usize].fetch_sub(self.width, Ordering::Relaxed);
                BUFFERS[self.class as usize].fetch_sub(1, Ordering::Relaxed);
                r.buffers.remove(&self.id).map(|e| e.resource)
            } else {
                entry.dead = true;
                r.dead.push(self.id);
                URGENT.store(true, Ordering::Release);
                None
            }
        };
        // (a submission running now may have used it)
        if let Some(resource) = ended {
            crate::host::retire(resource);
        }
    }
}

impl Span {
    /// Its chunks: the buffer's id, the first and the last.
    pub(crate) fn chunks(&self) -> (u64, u32, u32) {
        (self.sparse.id, self.first, self.last)
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        // (the lock is let go with this statement, the pieces go back after it)
        let _back = release(&mut registry(), self.sparse.id, self.first, self.last);
    }
}

/// Chunks `first` to `last` of buffer `id` count a user less (under [`SPARSE`]'s lock). One
/// left with none gives its piece back if it is not mapped (nothing on a queue maps it), else
/// stands idle from now. The pieces are the caller's to drop, behind the lock.
fn release(r: &mut Registry, id: u64, first: u32, last: u32) -> Vec<crate::heaps::Tiles> {
    let Registry { buffers, to_map, idle, .. } = r;
    let mut back = Vec::new();
    let Some(entry) = buffers.get_mut(&id) else { return back };
    let mut idle_time = None;
    for c in first..=last {
        let Some(k) = entry.chunks.get_mut(&c) else { continue };
        k.users = k.users.saturating_sub(1);
        if k.users > 0 {
            continue;
        }
        if k.mapped {
            let now = *idle_time.get_or_insert_with(crate::host::now_us);
            k.idle_at = Some(now);
            idle.push_back((now, id, c));
            if idle.len() == 1 {
                NEXT_IDLE_US.store(now, Ordering::Release);
            }
        } else {
            back.extend(entry.chunks.remove(&c).map(|k| k.tiles));
            to_map.remove(&(id, c));
            HELD[entry.class as usize].fetch_sub(entry.chunk, Ordering::Relaxed);
        }
    }
    back
}

/// A mapping to send: tiles of `resource` from `tile`, `tiles` of them, to a heap's tiles from
/// the second of `heap`, or to NULL.
struct Op {
    resource: ID3D12Resource,
    tile: u32,
    tiles: u32,
    heap: Option<(ID3D12Heap, u32)>,
}

/// The buffers' queue operations, ahead of the lists of the submission being prepared
/// (`Host::submit`, under the submission lock): every taken chunk mapped; every chunk idle for
/// [`idle_timeout_us`], and every mapped chunk of a buffer that ended, mapped to NULL, its piece going
/// back once this submission has finished (and an ended buffer with it).
pub(crate) fn send(host: &crate::host::Host) {
    let urgent = URGENT.load(Ordering::Acquire);
    let oldest = NEXT_IDLE_US.load(Ordering::Acquire);
    if !urgent && oldest == u64::MAX {
        return;
    }
    let now = crate::host::now_us();
    #[cfg(all(test, windows))]
    let now = if urgent { now } else { idle_test::NOW.take().unwrap_or(now) };
    let cutoff = idle_cutoff(now, oldest, idle_timeout_us);
    if !urgent && cutoff.is_none() {
        return;
    }
    let mut ops = smallvec::SmallVec::<[Op; 8]>::new();
    let mut mapped = [0u64; CLASSES];
    let mut unmapped = [0u64; CLASSES];
    let mut released_bytes = [0u64; CLASSES];
    let mut removed = Vec::new();
    // Whether a chunk of the pieces' buffers is among those mapped (module comment).
    let mut geometry = false;
    let mut idle_geometry = false;
    let mut back: Vec<crate::heaps::Tiles> = Vec::new();
    let mut ended: Vec<ID3D12Resource> = Vec::new();
    {
        let mut r = registry();
        let Registry { buffers, to_map, idle, dead, .. } = &mut *r;
        ops.reserve(to_map.len());
        for (id, c) in std::mem::take(to_map) {
            let Some(e) = buffers.get_mut(&id) else { continue };
            let Some(k) = e.chunks.get_mut(&c) else { continue };
            if k.mapped {
                continue;
            }
            k.mapped = true;
            geometry |= e.class == Class::Geometry;
            let tiles = (e.chunk / TILE) as u32;
            ops.push(Op {
                resource: e.resource.clone(),
                tile: c * tiles,
                tiles,
                heap: Some((k.tiles.heap().clone(), (k.tiles.at() / TILE) as u32)),
            });
            mapped[e.class as usize] += 1;
        }
        while let Some(&(at, id, c)) = idle.front() {
            if cutoff.is_none_or(|last| at > last) {
                break;
            }
            idle.pop_front();
            let Some(e) = buffers.get_mut(&id).filter(|e| !e.dead) else { continue };
            let std::collections::btree_map::Entry::Occupied(chunk) = e.chunks.entry(c) else { continue };
            let k = chunk.get();
            if !k.mapped || k.users != 0 || k.idle_at != Some(at) {
                continue;
            }
            let k = chunk.remove();
            idle_geometry |= e.class == Class::Geometry;
            let tiles = (e.chunk / TILE) as u32;
            ops.push(Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None });
            back.push(k.tiles);
            let class = e.class as usize;
            unmapped[class] += 1;
            released_bytes[class] += e.chunk;
        }
        removed.extend(dead.drain(..).filter_map(|id| buffers.remove(&id)));
        URGENT.store(false, Ordering::Release);
        NEXT_IDLE_US.store(idle.front().map_or(u64::MAX, |&(at, _, _)| at), Ordering::Release);
    }
    // No span can reach a dead entry. Expand its chunks and release its
    // tree outside the registry lock, keeping the tiles until retirement.
    for e in removed {
        let (tiles, class) = ((e.chunk / TILE) as u32, e.class as usize);
        let count = e.chunks.len() as u64;
        ops.reserve(e.chunks.len());
        back.reserve(e.chunks.len());
        for (c, k) in e.chunks {
            ops.push(Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None });
            back.push(k.tiles);
        }
        unmapped[class] += count;
        released_bytes[class] += count * e.chunk;
        RESERVED[class].fetch_sub(e.width, Ordering::Relaxed);
        BUFFERS[class].fetch_sub(1, Ordering::Relaxed);
        ended.push(e.resource);
    }
    // Publish telemetry once per active class outside the registry lock.
    for class in 0..CLASSES {
        if mapped[class] != 0 {
            MAPPED[class].fetch_add(mapped[class], Ordering::Relaxed);
            MAPS[class].fetch_add(mapped[class], Ordering::Relaxed);
        }
        if unmapped[class] != 0 {
            MAPPED[class].fetch_sub(unmapped[class], Ordering::Relaxed);
            UNMAPS[class].fetch_add(unmapped[class], Ordering::Relaxed);
            HELD[class].fetch_sub(released_bytes[class], Ordering::Relaxed);
        }
    }
    if !ops.is_empty() {
        // Every NULL operation puts its previous tiles in back. The
        // stronger unmap ordering covers the whole mixed submission.
        host.tiles_send(!back.is_empty(), |queue| update(queue, &mut ops));
    }
    if geometry || (idle_geometry && host.tiles_after_copies()) {
        host.geometry_tiles_sent();
    }
    // The buffers before their pieces: no buffer left maps a piece given back.
    if !back.is_empty() || !ended.is_empty() {
        crate::host::retire((ended, back));
    }
}

/// UpdateTileMappings consumes two ordered streams of equal total length.
/// Their boundaries needn't coincide: adjacent resource regions can use
/// disjoint heap ranges, and one NULL range can cover many regions.
#[derive(Default)]
struct TileBatch {
    coords: smallvec::SmallVec<[D3D12_TILED_RESOURCE_COORDINATE; 8]>,
    sizes: smallvec::SmallVec<[D3D12_TILE_REGION_SIZE; 8]>,
    flags: smallvec::SmallVec<[D3D12_TILE_RANGE_FLAGS; 8]>,
    offsets: smallvec::SmallVec<[u32; 8]>,
    counts: smallvec::SmallVec<[u32; 8]>,
}

impl TileBatch {
    fn clear(&mut self) {
        self.coords.clear();
        self.sizes.clear();
        self.flags.clear();
        self.offsets.clear();
        self.counts.clear();
    }

    fn push(&mut self, tile: u32, tiles: u32, heap: Option<u32>) {
        if let (Some(coord), Some(size)) = (self.coords.last(), self.sizes.last_mut())
            && coord.X.checked_add(size.NumTiles) == Some(tile)
            && let Some(total) = size.NumTiles.checked_add(tiles)
        {
            size.NumTiles = total;
        } else {
            self.coords.push(D3D12_TILED_RESOURCE_COORDINATE { X: tile, ..Default::default() });
            self.sizes.push(D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() });
        }
        let flag = if heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
        if let (Some(&offset), Some(count)) = (self.offsets.last(), self.counts.last_mut())
            && self.flags.last() == Some(&flag)
            && (heap.is_none() || offset.checked_add(*count) == heap)
            && let Some(total) = count.checked_add(tiles)
        {
            *count = total;
        } else {
            self.flags.push(flag);
            self.offsets.push(heap.unwrap_or(0));
            self.counts.push(tiles);
        }
    }
}

// Sorted NULL ranges precede all physical heaps of this resource.
// D3D12 ignores the heap offset for NULL ranges, so they can ride with
// the first real heap. A NULL-only buffer still passes a null heap.
fn same_batch((resource, heap): (usize, usize), next: (usize, usize)) -> bool {
    resource == next.0 && (heap == 0 || heap == next.1)
}

fn update(queue: &ID3D12CommandQueue, ops: &mut [Op]) {
    let key = |o: &Op| (o.resource.as_raw() as usize, o.heap.as_ref().map_or(0, |h| h.0.as_raw() as usize));
    // Each chunk is either newly mapped or removed, never both.
    ops.sort_unstable_by_key(|o| (key(o), o.tile));
    let mut batch = TileBatch::default();
    for group in ops.chunk_by(|a, b| same_batch(key(a), key(b))) {
        batch.clear();
        for op in group {
            batch.push(op.tile, op.tiles, op.heap.as_ref().map(|h| h.1));
        }
        // SAFETY: our queue, a live reserved buffer and heap. push extends
        // both streams by the same number of tiles within these allocations.
        unsafe {
            let _driver = larp_tracy::zone!("driver: tiles mapped");
            queue.UpdateTileMappings(
                &group[0].resource,
                batch.coords.len() as u32,
                Some(batch.coords.as_ptr()),
                Some(batch.sizes.as_ptr()),
                group.last().unwrap().heap.as_ref().map(|h| &h.0),
                batch.counts.len() as u32,
                Some(batch.flags.as_ptr()),
                Some(batch.offsets.as_ptr()),
                Some(batch.counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }
}

/// A class's counts for the ray-tracing report.
#[cfg(feature = "diagnostics")]
pub(crate) struct Counts {
    /// The device's tiled resources tier (0: none, or not asked yet).
    pub(crate) tier: i32,
    /// Reserved buffers alive, their bytes, bytes with memory (chunks taken or mapped), chunks
    /// mapped.
    pub(crate) buffers: u64,
    pub(crate) reserved: u64,
    pub(crate) held: u64,
    pub(crate) mapped: u64,
    /// Since the start: buffers made whole in place of reserved ones, spans refused for want
    /// of heap memory.
    pub(crate) whole: u64,
    pub(crate) refused: u64,
    /// Since the last report: chunks mapped, unmapped.
    pub(crate) maps: u64,
    pub(crate) unmaps: u64,
}

/// [`Counts`] of `class` (the report takes those since the last).
#[cfg(feature = "diagnostics")]
pub(crate) fn counts(class: Class) -> Counts {
    let i = class as usize;
    let get = |a: &[AtomicU64; CLASSES]| a[i].load(Ordering::Relaxed);
    Counts {
        tier: TIER.load(Ordering::Relaxed).max(0),
        buffers: get(&BUFFERS),
        reserved: get(&RESERVED),
        held: get(&HELD),
        mapped: get(&MAPPED),
        whole: get(&WHOLE),
        refused: get(&REFUSED),
        maps: MAPS[i].swap(0, Ordering::Relaxed),
        unmaps: UNMAPS[i].swap(0, Ordering::Relaxed),
    }
}

#[cfg(all(test, windows))]
pub(crate) mod idle_test {
    use super::*;
    use crate::host::Host;

    thread_local! {
        pub(super) static NOW: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    }

    pub(crate) fn two_tiles(host: &Host) -> (Arc<Sparse>, Span, Span) {
        assert!(registry().buffers.is_empty(), "run the hardware test in isolation");
        let buffer = Sparse::new(2 * TILE, TILE, D3D12_RESOURCE_STATE_COMMON, Class::Geometry)
            .expect("reserved geometry needs tiled resources tier 2");
        // Seed the two pending chunks from a 4 MiB heap instead of opening
        // the normal 64/128 MiB geometry pool for this tiny fixture.
        {
            let mut r = registry();
            for c in 0..2 {
                let tiles = crate::heaps::tiles(
                    &host.device,
                    crate::heaps::Kind::CardTilesFixed,
                    Class::Geometry.pool(),
                    TILE,
                )
                .expect("back one geometry tile");
                r.buffers.get_mut(&buffer.id).unwrap().chunks.insert(
                    c,
                    Chunk { users: 0, tiles, mapped: false, idle_at: None },
                );
                r.to_map.insert((buffer.id, c));
                HELD[Class::Geometry as usize].fetch_add(TILE, Ordering::Relaxed);
            }
        }
        let first = buffer.span(0, TILE).unwrap();
        let second = buffer.span(TILE, TILE).unwrap();
        send(host);
        (buffer, first, second)
    }

    pub(crate) fn unmap_first(host: &Host, buffer: &Sparse, first: Span) {
        drop(first);
        let oldest = NEXT_IDLE_US.load(Ordering::Acquire);
        {
            let r = registry();
            assert!(!URGENT.load(Ordering::Acquire));
            assert!(r.to_map.is_empty() && r.dead.is_empty());
            assert_eq!(r.idle.len(), 1);
            let (at, id, chunk) = r.idle[0];
            assert_eq!((id, chunk), (buffer.id, 0));
            assert_eq!(oldest, at);
        }
        // Inject only the next non-urgent send's clock sample on this thread.
        NOW.set(Some(oldest + NORMAL_IDLE_US));
        send(host);
        assert_eq!(NOW.take(), None, "missed the idle-only path");
        let r = registry();
        let entry = &r.buffers[&buffer.id];
        assert!(!entry.dead && r.idle.is_empty());
        assert_eq!(entry.chunks.len(), 1);
        assert!(entry.chunks[&1].mapped && entry.chunks[&1].users == 1);
    }
}

#[cfg(test)]
mod tests {
    use super::{NORMAL_IDLE_US, PRESSURE_IDLE_US, TileBatch, idle_cutoff, idle_timeout_for};

    // Ported from VODKA v0.7.7 `7132b81` (GPL-3.0-or-later).
    #[test]
    fn sparse_idle_timeout_shortens_under_over_budget_pressure() {
        assert_eq!(idle_timeout_for(0, false, || false), 2_000_000);
        assert_eq!(idle_timeout_for(1, false, || false), 2_000_000);
        assert_eq!(idle_timeout_for(2, false, || false), 1_000_000);
        assert_eq!(idle_timeout_for(2, false, || true), PRESSURE_IDLE_US);
        assert_eq!(idle_timeout_for(0, false, || true), 500_000);
        assert_eq!(idle_timeout_for(3, false, || unreachable!()), 500_000);
        assert_eq!(idle_timeout_for(4, false, || unreachable!()), 500_000);
    }

    #[test]
    fn a_spill_recovery_unmaps_after_half_a_second_without_asking_the_figures() {
        // Back out of the garage, under the budget but still recovering.
        assert_eq!(idle_timeout_for(0, true, || unreachable!()), PRESSURE_IDLE_US);
        // Calm at level 0: the normal grace period, as before.
        assert_eq!(idle_timeout_for(0, false, || false), NORMAL_IDLE_US);
        let at = 1_000;
        let wake = |age, recovering| idle_cutoff(at + age, at, || idle_timeout_for(0, recovering, || false));
        assert_eq!(wake(PRESSURE_IDLE_US - 1, true), None);
        assert_eq!(wake(PRESSURE_IDLE_US, true), Some(at));
        assert_eq!(wake(PRESSURE_IDLE_US, false), None);
        assert_eq!(wake(NORMAL_IDLE_US, false), Some(at));
    }

    #[test]
    fn pending_idle_wake_tracks_pressure_without_requeueing() {
        let at = 100;
        assert_eq!(idle_cutoff(at + 499_999, at, || unreachable!()), None);
        assert_eq!(idle_cutoff(at + 2_000_000, u64::MAX, || unreachable!()), None);
        let cutoff = |age, over| idle_cutoff(at + age, at, || idle_timeout_for(2, false, || over));
        assert_eq!(cutoff(500_000, false), None);
        assert_eq!(cutoff(500_000, true), Some(at));
        assert_eq!(cutoff(999_999, false), None);
        assert_eq!(cutoff(1_000_000, false), Some(at));
        assert_eq!(cutoff(2_000_000, true), Some(at + 1_500_000));
    }

    #[test]
    fn null_ranges_share_only_the_first_heap_of_their_resource() {
        let keys = [(1, 0), (1, 0), (1, 7), (1, 7), (1, 8), (2, 0), (3, 7)];
        let groups: Vec<_> = keys.chunk_by(|&a, &b| super::same_batch(a, b))
            .map(|g| (g.len(), g.last().unwrap().1)).collect();
        assert_eq!(groups, [(4, 7), (1, 8), (1, 0), (1, 7)]);
    }

    #[test]
    fn coalesce_contiguous_mapped_and_null_runs() {
        let mut b = TileBatch::default();
        let regions = |b: &TileBatch| b.coords.iter().zip(&b.sizes).map(|(c, s)| (c.X, s.NumTiles)).collect::<Vec<_>>();
        for tile in [0, 16, 48, 64] {
            b.push(tile, 16, None);
        }
        assert_eq!(regions(&b), [(0, 32), (48, 32)]);
        assert_eq!(&b.flags[..], &[super::D3D12_TILE_RANGE_FLAG_NULL]);
        assert_eq!(&b.counts[..], &[64]);
        b.clear();
        for (tile, heap) in [(0, 100), (16, 116), (32, 200), (48, 216), (96, 232)] {
            b.push(tile, 16, Some(heap));
        }
        assert_eq!(regions(&b), [(0, 64), (96, 16)]);
        assert_eq!(&b.flags[..], &[super::D3D12_TILE_RANGE_FLAG_NONE; 2]);
        assert_eq!(&b.offsets[..], &[100, 200]);
        assert_eq!(&b.counts[..], &[32, 48]);
    }

    #[test]
    fn independent_tile_streams_preserve_every_pair_across_gaps_and_spills() {
        let mut batch = TileBatch::default();
        for mapped in [Some(true), Some(false), None] {
            batch.clear();
            let mut expected = Vec::new();
            let (mut tile, mut offset) = (0, 1000);
            for i in 0..100 {
                let n = 1 + i % 5;
                let mapped = mapped.unwrap_or(i >= 47);
                batch.push(tile, n, mapped.then_some(offset));
                expected.extend((0..n).map(|j| (tile + j, mapped.then_some(offset + j))));
                tile += n + u32::from(i % 3 == 0);
                offset += n + u32::from(i % 4 == 0);
            }
            let regions = batch.coords.iter().zip(&batch.sizes)
                .flat_map(|(c, s)| c.X..c.X + s.NumTiles);
            let ranges = batch.offsets.iter().zip(&batch.counts).zip(&batch.flags)
                .flat_map(|((&at, &n), &flag)| (at..at + n).map(move |t| {
                    (flag == super::D3D12_TILE_RANGE_FLAG_NONE).then_some(t)
                }));
            assert_eq!(regions.clone().count(), expected.len());
            assert_eq!(ranges.clone().count(), expected.len());
            assert_eq!(regions.zip(ranges).collect::<Vec<_>>(), expected);
        }
    }
}

#[cfg(test)]
mod span_tests {
    use super::{Chunk, hold, round_up_to_chunk, span_chunks};
    use std::collections::BTreeMap;

    /// Chunks 3 (one user) and 5 (idle) have memory.
    fn some_chunks() -> BTreeMap<u32, Chunk<&'static str>> {
        BTreeMap::from([
            (3, Chunk { users: 1, tiles: "three", mapped: false, idle_at: None }),
            (5, Chunk { users: 0, tiles: "five", mapped: true, idle_at: Some(7) }),
        ])
    }

    #[test]
    fn a_span_counts_nothing_until_there_is_a_piece_for_every_chunk() {
        let mut chunks = some_chunks();
        let mut pieces = vec!["a", "b"];
        assert_eq!(hold(&mut chunks, 2, 6, &mut pieces, |_| unreachable!()), Some(3));
        assert_eq!(pieces, ["a", "b"]);
        assert_eq!(chunks.keys().copied().collect::<Vec<_>>(), [3, 5]);
        assert_eq!((chunks[&3].users, chunks[&5].users, chunks[&5].idle_at), (1, 0, Some(7)));

        pieces.push("c");
        let mut taken = Vec::new();
        assert_eq!(hold(&mut chunks, 2, 6, &mut pieces, |c| taken.push(c)), None);
        assert!(pieces.is_empty());
        taken.sort_unstable();
        assert_eq!(taken, [2, 4, 6]);
        // In the order they were cut, and what had memory keeps its own.
        assert_eq!(chunks.values().map(|k| k.tiles).collect::<Vec<_>>(), ["a", "three", "b", "five", "c"]);
        assert_eq!(chunks.values().map(|k| k.users).collect::<Vec<_>>(), [1, 2, 1, 1, 1]);
        assert!(chunks.values().all(|k| k.idle_at.is_none()));
        assert!(chunks[&5].mapped && !chunks[&2].mapped);
    }

    #[test]
    fn pieces_another_thread_was_quicker_than_are_left_over() {
        let mut chunks = some_chunks();
        // Fetched while chunk 3 had none yet.
        let mut pieces = vec!["a", "b"];
        assert_eq!(hold(&mut chunks, 3, 4, &mut pieces, |c| assert_eq!(c, 4)), None);
        assert_eq!(pieces, ["a"]);
        assert_eq!((chunks[&3].tiles, chunks[&3].users), ("three", 2));
        // A chunk that has memory takes none.
        assert_eq!(hold(&mut chunks, 3, 3, &mut Vec::new(), |_| unreachable!()), None);
        assert_eq!(chunks[&3].users, 3);
        // And one more chunk lost its own since: another piece, not a refusal.
        chunks.remove(&4);
        assert_eq!(hold(&mut chunks, 3, 6, &mut pieces, |_| unreachable!()), Some(2));
    }

    #[test]
    fn widths_round_up_to_whole_chunks_without_overflow() {
        assert_eq!(round_up_to_chunk(0, 4), Some(4));
        assert_eq!(round_up_to_chunk(4, 4), Some(4));
        assert_eq!(round_up_to_chunk(5, 4), Some(8));
        assert_eq!(round_up_to_chunk(u64::MAX, 4), None);
        assert_eq!(round_up_to_chunk(1, 0), None);
    }

    #[test]
    fn spans_hold_one_byte_when_empty_and_stop_at_the_buffer_end() {
        assert_eq!(span_chunks(16, 4, 3, 0), Some((0, 0)));
        assert_eq!(span_chunks(16, 4, 3, 2), Some((0, 1)));
        assert_eq!(span_chunks(16, 4, 12, 100), Some((3, 3)));
        assert_eq!(span_chunks(16, 4, 16, 1), None);
        // A zero-length use at the last byte still holds that byte's chunk.
        assert_eq!(span_chunks(16, 4, 15, 0), Some((3, 3)));
        assert_eq!(span_chunks(17, 4, 16, 0), Some((4, 4)));
    }

    #[test]
    fn a_span_whose_end_overflows_covers_the_rest_of_the_buffer() {
        assert_eq!(span_chunks(16, 4, 15, u64::MAX), Some((3, 3)));
        assert_eq!(span_chunks(16, 4, 8, u64::MAX), Some((2, 3)));
    }
}
