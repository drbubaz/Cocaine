// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not, nor is a new
//! heap of the PC's memory zeroed ([`quick_pc_heaps`]). So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), a list's indirect arguments, and its scratch
//! chunks in card memory that the CPU fills. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`), but for a buffer object's in card
//! memory that the CPU maps, which its maker zeroes (`crate::shadow`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool, and streamed geometry (`crate::sparse`).
//! Their takers write every byte before it is read. Fixed chunks live apart
//! from transient buffers in [`Kind::CardTilesFixed`] and [`Kind::CardGeometryTiles`],
//! but for ray tracing's that found no room there ([`borrows`]).
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers (uploads keep a bounded burst reserve): made and let go every frame, they would
//! otherwise make and release a heap at the boundary. When memory use
//! reaches the target through 12 GiB, or pressure rises on any card,
//! the sweep can release each idle card spare. Past the budget it
//! shortens the wait. Large cards shed surplus spares after twelve idle seconds,
//! those of the frame's buffers after a minute and down to what the run was
//! seen to need ([`card_fit`]).
//! A heap's number stays
//! its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **Locks.** Each kind in `POOLS` protects its own heaps and free pieces.
//! The driver call that makes a heap is made outside the pool lock; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;
/// Let buffers made every frame keep reusing the spare under pressure.
const SPARE_IDLE_MS: u64 = 5_000;
/// A speculative card heap can finish after another heap has emptied.
const SURPLUS_IDLE_MS: u64 = 12_000;
/// VGLALALA's vodka-rdna 9cd83d07: one sweep interval past the budget.
const OVER_BUDGET_IDLE_MS: u64 = 1_000;

/// A heap's size for [`Kind::CardTilesFixed`]. Port of the standalone
/// fixed-heap sizing of LarpCity PR #5692 (commit `15e0c686`), without the
/// PR's chunk moves. Its chunks are the ray tracing structures' single
/// tiles (`crate::rt` `BLOCK_CHUNK`, 64 KiB) and the positions' pool's
/// 1 MiB (`crate::rt` `POOL_CHUNK`), let go in no order and never moved, so
/// a heap goes back only once its last chunk does. Among the frame's
/// buffers in the card's [`HEAP`]s they kept those from emptying; in heaps
/// of 16 MiB of their own a 6 GB card still kept 13 of them with 125-145 MB
/// free after the world loaded. In 4 MiB heaps: 39 heaps holding 15-38 MB
/// free, about 90 MB back to the texture streamer, fps unchanged (#5692).
pub(crate) const FIXED_TILE_HEAP: u64 = 4 << 20;

/// A heap's size for [`Kind::CardMapped`]: small, for while the graphics
/// kernel maps the card's memory for the CPU it lets no other call for memory
/// through, whichever thread's it is: 0.22 ms for each MiB, 7 ms for a heap of
/// 32 MiB, and up to 26 behind several (measured with driver 621.14).
const MAPPED_HEAP: u64 = 8 << 20;
/// The largest piece taken of one as a rule, a list's scratch chunk
/// (`crate::host` `SCRATCH_CHUNK`). The next heaps are made once fewer than
/// [`MAPPED_AHEAD`] more of them fit: every recording thread may ask for one
/// in the same millisecond, and eight did.
const MAPPED_CHUNK: u64 = 4 << 20;
const MAPPED_AHEAD: u64 = 8;

/// The same for [`Kind::CardObjects`]. A copy is 256 KiB large on average; one
/// of more than [`OBJECTS_CHUNK`] is a buffer of its own.
const OBJECTS_HEAP: u64 = 4 << 20;
pub(crate) const OBJECTS_CHUNK: u64 = 2 << 20;
const OBJECTS_AHEAD: u64 = 4;
/// Whether the first heaps of the two kinds were made ([`mapped_early`]).
static MAPPED_EARLY: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];

/// A heap's size for [`Kind::Shared`], whose only pieces are the sizes the card
/// writes of the structures it built. A thread of the title's makes it in the
/// first frame of the world. One of [`HEAP`] took 6 to 34 ms there (79 runs, 9
/// ms in the middle), nearly all of it the wait until the system had it ready,
/// and what 5 to 12 other threads began to make after it was ready only behind
/// it. The pieces took 2 MiB at the most, but that was seen standing still only
/// (8 runs), with up to 3 structures built a frame; four played sessions built
/// 12 to 26 in the middle and up to 139. So it holds 16 times what was seen: a
/// thread of the title's would make the next one too, with a frame waiting.
const SHARED_HEAP: u64 = MOST;

/// Use the effective budget, falling back to dedicated memory when the
/// system reports no figures. Latched with the chunk size in pieces.
pub(crate) fn geometry_tight() -> bool {
    if crate::cardmem::figures().is_some() {
        crate::cardmem::tight_budget()
    } else {
        heap_size() <= SMALL_CARD_HEAP
    }
}

fn geometry_heap_size(chunk: u64, tight: bool) -> u64 {
    chunk * if tight { 4 } else { 8 }
}

/// Where a buffer's memory is and how it is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
    /// The card's memory for [`Tiles`] of chunks that never move: ray
    /// tracing's structures and positions' pool (`crate::sparse`), in heaps
    /// of [`FIXED_TILE_HEAP`] apart from the buffers a frame makes (LarpCity
    /// #5692). [`tiles`] chooses it for them, whose callers ask for
    /// [`Kind::Card`]. Small buffers that stay as long are asked for here (a
    /// list's indirect budget): the next heap stands ready ([`tiles_ahead`]).
    CardTilesFixed = 4,
    /// Streamed geometry chunks must not pin the frame's buffer heaps.
    CardGeometryTiles = 5,
    /// The card's memory that the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`), for
    /// a list's scratch chunks, which the CPU writes and the card reads in
    /// place (`Host::card_mapped_piece`). Its heaps are made ahead or not at
    /// all ([`take`]): a taker that finds no room makes a buffer of its own.
    CardMapped = 6,
    /// The same memory for the copies of buffer objects (`crate::shadow`),
    /// which stay as long as the title uses the object: apart, so that the
    /// chunks' heaps empty once their lists let them go.
    CardObjects = 7,
}

/// How many [`Kind`]s there are.
const KINDS: usize = 8;
const CARD_KINDS: [Kind; 5] =
    [Kind::Card, Kind::CardTilesFixed, Kind::CardGeometryTiles, Kind::CardMapped, Kind::CardObjects];

/// `LARP_CARD_MAPPED_HEAPS` (on by default, `0|off|false|no` turns it off):
/// whether heaps that the CPU maps are in use ([`Kind::mapped`]). Not on a
/// small card, which has better uses for what is free in them.
pub(crate) fn card_mapped_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_CARD_MAPPED_HEAPS")) && !crate::cardmem::tight_budget()
}

/// A heap's size on a card with under [`SMALL_CARD`] of its own memory. A
/// heap goes back only when every piece of it is free, and the buffers a
/// frame makes come and go a few megabytes at a time. Use the smallest
/// heap that still fits [`MOST`] to let a heap empty sooner.
/// (LarpCity PR #5691.)
const SMALL_CARD_HEAP: u64 = 32 << 20;
const MEDIUM_CARD_HEAP: u64 = 64 << 20;
const SMALL_CARD: u64 = 10 << 30;

/// The heap size for a card of `dedicated` bytes of its own memory (0:
/// unknown).
/// (LarpCity PR #5691.)
fn heap_size_for(dedicated: u64) -> u64 {
    if dedicated != 0 && dedicated < SMALL_CARD {
        SMALL_CARD_HEAP
    } else if crate::texheap::compact_budget(dedicated) {
        MEDIUM_CARD_HEAP
    } else {
        HEAP
    }
}

/// The heaps' size for the run, by the adapter's memory at the first heap.
/// (LarpCity PR #5691.)
fn heap_size() -> u64 {
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(&size) = SIZE.get() {
        return size;
    }
    // Before the host is made the default, not kept: each heap keeps its own size.
    let Some(host) = crate::host::host() else { return HEAP };
    *SIZE.get_or_init(|| heap_size_for(host.adapter_memory()))
}

// Isolate the buffer part of iguessrob's LarpCity #4574, following Fr4nzz's
// #5100. Preserve MOST even with a 32 MiB heap so the same buffers stay
// placed in both runs. Smaller heaps could not fit the largest piece.
fn card_heap_override(raw: &str) -> Option<u64> {
    match raw.trim() {
        "32" => Some(32 << 20),
        "64" => Some(64 << 20),
        "128" => Some(128 << 20),
        _ => None,
    }
}

fn selected_heap_size(kind: Kind, automatic: impl FnOnce() -> u64, card: Option<u64>) -> u64 {
    selected_heap_size_with(kind, automatic, card, crate::pieces::geometry_sizing)
}

fn selected_heap_size_with(
    kind: Kind,
    automatic: impl FnOnce() -> u64,
    card: Option<u64>,
    geometry: impl FnOnce() -> (u64, bool),
) -> u64 {
    match kind {
        Kind::CardTilesFixed => FIXED_TILE_HEAP,
        Kind::CardGeometryTiles => {
            let (chunk, tight) = geometry();
            geometry_heap_size(chunk, tight)
        }
        Kind::CardMapped => MAPPED_HEAP,
        Kind::CardObjects => OBJECTS_HEAP,
        Kind::Card => card.unwrap_or_else(automatic),
        Kind::Shared if quick_pc_heaps() => SHARED_HEAP,
        // Preserve system memory heap sizing and the upload refill window.
        Kind::Upload | Kind::ReadBack | Kind::Shared => if automatic() == SMALL_CARD_HEAP { 64 << 20 } else { HEAP },
    }
}

fn heap_size_of(kind: Kind) -> u64 {
    if kind == Kind::Card && card_fit() {
        return SMALL_CARD_HEAP;
    }
    let card = if kind == Kind::Card { card_heap_asked() } else { None };
    selected_heap_size(kind, heap_size, card)
}

/// The size `LARP_CARD_HEAP_MB` asks for the heaps of [`Kind::Card`].
fn card_heap_asked() -> Option<u64> {
    static CARD: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CARD.get_or_init(|| {
        let raw = std::env::var("LARP_CARD_HEAP_MB").ok()?;
        let size = card_heap_override(&raw);
        if let Some(bytes) = size {
            tracing::info!("card buffer heap override: {} MiB", bytes >> 20);
        } else {
            tracing::warn!("LARP_CARD_HEAP_MB expects 32, 64 or 128, using automatic sizing");
        }
        size
    })
}

/// `LARP_CARD_HEAPS_FIT` (on by default, `0|off|false|no` turns it off): on a
/// card of more than 12 GiB too the frame's buffers ([`Kind::Card`]) lie in
/// heaps of [`SMALL_CARD_HEAP`], which can empty and go back. Of [`HEAP`]'s
/// size two or three stayed for good: 66 to 132 MB of buffers held 114 to
/// 317 MB more that nothing else could use, on a card that has textures
/// thinned out for want of memory. As much as before is made ahead
/// ([`card_ready`]), and how many empty heaps stay is learned from what had to
/// be made again ([`card_kept`]): let go of and made all the time, they would
/// hold up every other call into the driver.
fn card_fit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = crate::optimization("LARP_CARD_HEAPS_FIT");
        tracing::info!(on, "placed buffer heaps: small card heaps on a large card too (LARP_CARD_HEAPS_FIT)");
        on
    });
    card_fit_with(on, card_heap_asked(), heap_size())
}

fn card_fit_with(on: bool, asked: Option<u64>, automatic: u64) -> bool {
    on && asked.is_none() && automatic == HEAP
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self.on_card() { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }

    /// Whether its heaps are in the card's own memory.
    fn on_card(self) -> bool {
        matches!(self, Kind::Card | Kind::CardTilesFixed | Kind::CardGeometryTiles) || self.mapped()
    }

    /// Whether its heaps are there and the CPU maps them.
    fn mapped(self) -> bool {
        matches!(self, Kind::CardMapped | Kind::CardObjects)
    }
}

struct Heap<H = ID3D12Heap> {
    /// The buffer that keeps a heap that the CPU maps mapped ([`map_whole`]).
    /// Dropped ahead of the heap.
    _mapped: Option<ID3D12Resource>,
    heap: H,
    /// Its size ([`heap_size_of`] its kind).
    size: u64,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    /// Number of whole MOST-sized allocations still possible, accounting
    /// for holes. Keep prefill checks out of the individual free lists.
    large_slots: u64,
    /// When a DEFAULT or upload heap became completely free, cleared on reuse.
    empty_since: Option<u64>,
    /// No heap of its own but a chunk of one of geometry's ([`lend`]): that
    /// one's number and where the chunk starts in it, as every offset here does.
    lent: Option<(usize, u64)>,
}

impl<H> Heap<H> {
    fn first_fit(&self, len: u64) -> Option<(u64, u64)> {
        if self.free_bytes < len || (len == MOST && self.large_slots == 0) {
            return None;
        }
        self.free.iter().find(|&(_, &n)| n >= len).map(|(&at, &n)| (at, n))
    }

    fn cut(&mut self, at: u64, n: u64, len: u64) {
        self.free.remove(&at);
        if n > len {
            self.free.insert(at + len, n - len);
        }
        self.large_slots -= n / MOST - (n - len) / MOST;
        self.free_bytes -= len;
        self.empty_since = None;
    }

    fn give_back(&mut self, at: u64, mut len: u64) {
        self.free_bytes += len;
        // Remove the right neighbour once, then extend the left one in place.
        if let Some(right) = self.free.remove(&(at + len)) {
            self.large_slots -= right / MOST;
            len += right;
        }
        if let Some((&left, width)) = self.free.range_mut(..at).next_back()
            && left + *width == at
        {
            self.large_slots -= *width / MOST;
            *width += len;
            self.large_slots += *width / MOST;
        } else {
            self.large_slots += len / MOST;
            self.free.insert(at, len);
        }
    }

    fn empty(&self) -> bool {
        self.free_bytes == self.size
    }
}

// Prefer the fullest heap that fits, retaining the first on ties. Once
// a candidate fits, skip free-list scans that cannot improve on it.
fn fullest_fit<H>(heaps: &[Option<Heap<H>>], len: u64) -> Option<(usize, u64, u64)> {
    let mut best = None;
    let mut least_free = u64::MAX;
    for (i, heap) in heaps.iter().enumerate() {
        let Some(h) = heap else { continue };
        if best.is_some() && h.free_bytes >= least_free {
            continue;
        }
        if let Some((at, n)) = h.first_fit(len) {
            best = Some((i, at, n));
            least_free = h.free_bytes;
            if least_free == len {
                break;
            }
        }
    }
    best
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    growth: Growth,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
enum Growth {
    #[default]
    Ready,
    RetryAfter(u64),
    Unsupported,
}

impl Growth {
    fn allowed(self, now: u64) -> bool {
        match self {
            Self::Ready => true,
            Self::RetryAfter(deadline) => now >= deadline,
            Self::Unsupported => false,
        }
    }

    fn failed(self, error: Option<HRESULT>, now: u64) -> Self {
        if self != Self::Unsupported && error == Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            Self::RetryAfter(now.saturating_add(1_000))
        } else {
            Self::Unsupported
        }
    }
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (PR #219).
// Isolate independently contended locks and counters, never individual pieces.
#[repr(align(64))]
pub(crate) struct CacheLine<T>(pub(crate) T);

static POOLS: [CacheLine<Mutex<Pool>>; KINDS] =
    [const { CacheLine(Mutex::new(Pool { heaps: Vec::new(), growth: Growth::Ready })) }; KINDS];

static PLACED: CacheLine<AtomicU64> = CacheLine(AtomicU64::new(0));
static GIVEN: CacheLine<AtomicU64> = CacheLine(AtomicU64::new(0));
static RELEASED: CacheLine<AtomicU64> = CacheLine(AtomicU64::new(0));

fn pool(kind: Kind) -> std::sync::MutexGuard<'static, Pool> {
    POOLS[kind as usize].0.lock().unwrap_or_else(|e| e.into_inner())
}

fn free_mb<H>(heaps: &[Option<Heap<H>>]) -> u64 {
    heaps.iter().flatten().map(|h| h.free_bytes).sum::<u64>() >> 20
}

/// Free pieces including empty spares, in CARD_KINDS order. Omit a busy
/// kind from the summary instead of waiting for allocations on the frame thread.
pub(crate) fn card_free_mb() -> [Option<u64>; CARD_KINDS.len()] {
    CARD_KINDS.map(|kind| POOLS[kind as usize].0.try_lock().ok().map(|p| free_mb(&p.heaps)))
}

/// The heaps alive of every kind and what is free in them, for the log.
pub(crate) fn alive() -> String {
    let of = |pool: &CacheLine<Mutex<Pool>>| {
        let pool = pool.0.lock().unwrap_or_else(|e| e.into_inner());
        format!("{}/{}", pool.heaps.iter().flatten().count(), free_mb(&pool.heaps))
    };
    POOLS.iter().map(of).collect::<Vec<_>>().join(" ")
}

// Adapted from iPixzl/larp's upload burst handling. Keep VODKA's
// independent heap kinds, variable sizes and card pressure policy.
static GROWTH: [CacheLine<Mutex<()>>; KINDS] = [const { CacheLine(Mutex::new(())) }; KINDS];
// Foreground uploads and the speculative worker share one bounded gate.
// It is independent of the texture arena, which itself needs upload heaps.
static UPLOAD_GROWTH: crate::refill::Refill = crate::refill::Refill::new();
const UPLOAD_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
/// The upload spares kept on a system without RAM pressure; fewer is
/// pressure.
const UPLOAD_LIMIT: usize = 2;
/// The upload spares kept where RAM and both video memory groups have room
/// ([`ample`]). An ADS zoom (or a Vice City fly-in) streams a burst of finer
/// mips whose uploads outran two spares, so heaps were made and released
/// around every zoom (Tequila 0.3.0 feedback).
const UPLOAD_AMPLE: usize = 4;
/// The RAM headroom (commit and physical) [`ample`] needs.
const UPLOAD_AMPLE_RAM: u64 = 8 << 30;
/// The upload spares kept, and never let go for standing idle, where RAM has
/// [`UPLOAD_KEPT_RAM`] to spare ([`keeps`]). Making a heap of 128 MiB of system
/// memory holds up every other thread's calls into the graphics kernel, the
/// submissions and presents among them, until the system has found, cleared and
/// mapped its pages: 50-165 ms each, eight times in five minutes of driving
/// with two spares and ten seconds of rest (2026-12-21).
const UPLOAD_KEPT: usize = 8;
/// The RAM headroom (commit and physical) [`keeps`] needs.
const UPLOAD_KEPT_RAM: u64 = 12 << 30;
/// The upload heaps alive that are made early where they are kept: on the
/// heaps' thread behind the first one, while the title still loads.
const UPLOAD_EARLY: usize = 6;
const UPLOAD_IDLE_MS: u64 = 10_000;
// Publish the entire reserve policy at once to growth and return paths.
static UPLOAD_SPARES: AtomicUsize = AtomicUsize::new(UPLOAD_LIMIT);
static LOW_RAM: AtomicBool = AtomicBool::new(false);
/// The shared video memory, where the upload heaps lie, is nearly used up.
/// Kept apart from [`LOW_RAM`]: only this makes a heap's release wait on the
/// thread that lets it go. With little RAM left the release thread takes the
/// spares one by one and what it has no room for stays, so that no frame
/// waits for the driver (tens of milliseconds a heap). From VODKA v0.9.1
/// (f1a64c91, 5c40aa0c), GPL-3.0-or-later.
static SHARED_SHORT: AtomicBool = AtomicBool::new(false);

pub(crate) fn low_ram() -> bool {
    LOW_RAM.load(Ordering::Relaxed)
}

// Adapted from JamesCicada's #1675. The arena and upload reserve share
// one sample and stay lean until both commit and physical RAM recover.
fn ram_pressure(previous: bool, headroom: Option<(u64, u64)>) -> bool {
    let Some((commit, physical)) = headroom else { return previous };
    commit.min(physical) < if previous { 3 << 30 } else { 2 << 30 }
}

/// Whether entering RAM pressure (`was` to `now`) with physical RAM the
/// short side asks the driver cache to trim its mappings: commit pressure
/// alone is not relieved by unmapping pages.
fn retrims_on_pressure(was: bool, now: bool, headroom: Option<(u64, u64)>) -> bool {
    now && !was && headroom.is_some_and(|(commit, physical)| physical <= commit)
}

/// Room for [`UPLOAD_AMPLE`] spares: RAM headroom of [`UPLOAD_AMPLE_RAM`]
/// both ways, at most half the shared video memory budget in use (where the
/// upload heaps live), and the card under seven eighths of its own.
fn ample(headroom: Option<(u64, u64)>, video: Option<[u64; 4]>) -> bool {
    headroom.is_some_and(|(commit, physical)| commit.min(physical) >= UPLOAD_AMPLE_RAM)
        && video.is_some_and(|[own_budget, own_used, budget, used]| {
            budget > 0 && used <= budget / 2 && own_budget > 0 && own_used <= own_budget / 8 * 7
        })
}

/// Room to keep [`UPLOAD_KEPT`] spares for good: RAM headroom of
/// [`UPLOAD_KEPT_RAM`] both ways and at most half the shared video memory
/// budget in use. How full the card is says nothing here: the heaps are not on
/// it, and a full card in a system with that much RAM left moves what it must.
fn keeps(headroom: Option<(u64, u64)>, video: Option<[u64; 4]>) -> bool {
    headroom.is_some_and(|(commit, physical)| commit.min(physical) >= UPLOAD_KEPT_RAM)
        && video.is_some_and(|[_, _, budget, used]| budget > 0 && used <= budget / 2)
}

fn shared_short(video: Option<[u64; 4]>) -> bool {
    video.is_some_and(|[_, _, budget, used]| budget > 0 && used > budget / 4 * 3)
}

/// Whether idle upload heaps are left for the sweep, which offers them to the
/// release thread.
fn defers(ram: bool, shared_short: bool) -> bool {
    ram && !shared_short
}

fn upload_spares(ram: bool, headroom: Option<(u64, u64)>, video: Option<[u64; 4]>, previous: usize) -> usize {
    if shared_short(video) {
        return 0; // Preserve the shared video memory budget guard.
    }
    if !ram {
        return if keeps(headroom, video) {
            UPLOAD_KEPT
        } else if ample(headroom, video) {
            UPLOAD_AMPLE
        } else {
            UPLOAD_LIMIT
        };
    }
    // Match the pipeline workers' critical floor. A failed sample must
    // not relax an existing critical limit.
    headroom.map_or(previous.min(1), |(commit, physical)| usize::from(commit.min(physical) >= 1 << 30))
}

fn upload_growth_allowed() -> bool {
    UPLOAD_SPARES.load(Ordering::Relaxed) >= UPLOAD_LIMIT
}

fn needs_room(pool: &Pool) -> bool {
    if pool.growth != Growth::Ready || !upload_growth_allowed() {
        return false;
    }
    let mut chunks = 0u64;
    for h in pool.heaps.iter().flatten() {
        chunks += h.large_slots;
        if chunks >= 2 {
            return false;
        }
    }
    true
}

fn should_prefill_upload(one: bool, kind: Kind, pool: &Pool) -> bool {
    one && kind == Kind::Upload && needs_room(pool)
}

/// The upload heaps alive.
fn upload_heaps() -> usize {
    pool(Kind::Upload).heaps.iter().flatten().count()
}

/// [`keeps`] as things stand, published for the returns that follow.
fn keeps_now() -> bool {
    let video = crate::host::host().and_then(|h| h.video_memory());
    let keep = keeps(crate::pipeline::avail_memory_headroom(), video);
    if keep {
        UPLOAD_SPARES.store(UPLOAD_KEPT, Ordering::Relaxed);
    }
    keep
}

fn request_growth(device: &ID3D12Device) {
    use std::sync::{OnceLock, mpsc};
    static WORKER: OnceLock<Option<mpsc::SyncSender<()>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(1);
        let device = device.clone();
        let work = move || {
            let mut early = false;
            while rx.recv().is_ok() {
                let Some(growth) = UPLOAD_GROWTH.begin(UPLOAD_WAIT) else { continue };
                let needed = needs_room(&pool(Kind::Upload));
                if needed {
                    let _ = grow(&device, Kind::Upload, 0);
                }
                drop(growth);
                // The first time only: what a burst while playing would have made. One at a
                // time, so that a thread out of room looks again behind each.
                while !early && upload_heaps() < UPLOAD_EARLY && keeps_now() {
                    let Some(_growth) = UPLOAD_GROWTH.begin(UPLOAD_WAIT) else { break };
                    if grow(&device, Kind::Upload, 0).is_none() {
                        break;
                    }
                }
                early = true;
            }
        };
        std::thread::Builder::new().name("larp-upload-heaps".into()).spawn(work).ok().map(|_| tx)
    });
    if let Some(tx) = worker {
        let _ = tx.try_send(());
    }
}

/// `LARP_CARD_HEAP_PREFILL` (default on; `0`/`off` makes card heaps only
/// on a miss, as before): a card heap is made ahead on a thread of its own
/// when the card pool's room runs low ([`card_needs_room`]) and the card
/// has room to spare ([`card_prefill_size`]), so a translator or submitter
/// that crosses into new cells while driving (streamed, texture and
/// geometry pools grow) finds room instead of waiting on a 128 MiB
/// `CreateHeap`.
fn card_prefill_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_card_prefill(std::env::var("LARP_CARD_HEAP_PREFILL").ok().as_deref());
        tracing::info!(
            on,
            headroom_mb = CARD_PREFILL_HEADROOM >> 20,
            "placed buffer heaps: card heaps made ahead in the background while the card has room \
             (LARP_CARD_HEAP_PREFILL)"
        );
        on
    })
}

fn parse_card_prefill(raw: Option<&str>) -> bool {
    raw.is_none_or(|raw| !matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// What the card must keep below its target past a heap made ahead.
const CARD_PREFILL_HEADROOM: u64 = 2 << 30;
/// The same past a heap of [`SMALL_CARD_HEAP`]. A 16 GB card at 4K with ray
/// tracing and neural rendering stays 0.4 to 0.8 GB under its target for a
/// whole session, where the room above is never there: each heap was then
/// made by the thread that found none.
const CARD_PREFILL_SMALL_HEADROOM: u64 = 256 << 20;
/// The least time between two card heaps asked for ahead. Small ones
/// ([`card_fit`]) wait that long only behind a time that none was made.
const CARD_PREFILL_EVERY_MS: u64 = 1_000;

/// Whether the card has room for a heap of `heap` bytes made ahead: figures
/// with a budget, not a card that shares its alias pool for want of
/// memory (`tight`), and more than [`CARD_PREFILL_HEADROOM`] left under the
/// target with the heap made. With no figures, no.
fn card_prefill_room(figures: Option<crate::cardmem::Figures>, heap: u64, tight: bool) -> bool {
    figures.is_some_and(|f| {
        !tight && f.budget != 0 && f.target().saturating_sub(f.used) > CARD_PREFILL_HEADROOM.saturating_add(heap)
    })
}

/// The size of the card heap to make ahead, if any: `heap` bytes where the card has room for
/// one ([`card_prefill_room`]), else a small one, which still fits the largest buffer placed,
/// while [`CARD_PREFILL_SMALL_HEADROOM`] stays under the target with it. None while the card
/// is short (`held`, [`card_held`]): it would be let go again as soon as it was made, one a
/// second for as long as that lasts.
fn card_prefill_size(figures: Option<crate::cardmem::Figures>, heap: u64, tight: bool, held: bool) -> Option<u64> {
    if held {
        None
    } else if card_prefill_room(figures, heap, tight) {
        Some(heap)
    } else {
        let small = SMALL_CARD_HEAP.min(heap);
        let left = figures.filter(|f| !tight && f.budget != 0).map(|f| f.target().saturating_sub(f.used))?;
        (left > CARD_PREFILL_SMALL_HEADROOM + small).then_some(small)
    }
}

/// Whether the card is too short of memory for a heap that nothing needs yet:
/// streamed textures are thinned out, or what the system moved to the PC's
/// memory is on its way back.
fn card_held() -> bool {
    crate::cardmem::pressure_level() >= 1 || crate::cardmem::recovering()
}

/// Whether the card pool's room has run low: it can grow, and its heaps'
/// free bytes are under one heap of `heap` bytes, or none of them has a
/// free piece for the largest buffer placed ([`MOST`]).
fn card_needs_room<H>(growth: Growth, heaps: &[Option<Heap<H>>], heap: u64) -> bool {
    if growth != Growth::Ready {
        return false;
    }
    let (mut free, mut fits) = (0, false);
    for h in heaps.iter().flatten() {
        free += h.free_bytes;
        fits |= h.large_slots != 0;
        if free >= heap && fits {
            return false;
        }
    }
    true
}

/// When a card heap was last asked for ahead ([`CARD_PREFILL_EVERY_MS`]).
static CARD_PREFILL_ASKED: AtomicU64 = AtomicU64::new(0);
/// Card heaps made ahead.
static CARD_PREFILLED: AtomicU64 = AtomicU64::new(0);

/// What is to be free in the card pool for the next buffers: a heap's worth.
/// Of small ones ([`card_fit`]) that is a [`HEAP`]'s while the card has room for
/// it, else one of theirs ([`trim_idle_card_spare`] looks, once a second).
fn card_ready() -> u64 {
    if card_fit() { CARD_READY.load(Ordering::Relaxed) } else { heap_size_of(Kind::Card) }
}
static CARD_READY: AtomicU64 = AtomicU64::new(HEAP);

/// How many small card heaps with nothing in them stay ([`card_fit`]): as many
/// as make up a [`HEAP`] while the card has `room`, else [`CARD_KEPT`]. A card
/// that is short of memory keeps one ([`trim_idle_card_spare`]).
fn card_kept(room: bool) -> usize {
    if room { CARD_KEPT_MOST } else { CARD_KEPT.load(Ordering::Relaxed) }
}
const CARD_KEPT_MOST: usize = (HEAP / SMALL_CARD_HEAP) as usize;
/// Two at first, what these buffers come and go by while the title stands
/// still, and one more ([`kept_after`]) each time that heaps have to be made
/// within [`CARD_AGAIN_MS`] of one let go of.
static CARD_KEPT: AtomicUsize = AtomicUsize::new(2);
/// When the last one was let go of ([`crate::host::now_ms`]; 0: none yet).
static CARD_LET_GO: AtomicU64 = AtomicU64::new(0);
const CARD_AGAIN_MS: u64 = 600_000;
/// A small card heap past those that stay goes once nothing lay in it for so long.
const CARD_IDLE_MS: u64 = 60_000;

/// How many of `kept` empty heaps stay from now on, as one is made.
fn kept_after(kept: usize, let_go: u64, now: u64) -> usize {
    let again = let_go != 0 && now.saturating_sub(let_go) < CARD_AGAIN_MS;
    (kept + usize::from(again)).min(CARD_KEPT_MOST)
}

/// A small card heap is made (by one thread at a time, [`GROWTH`]). What was
/// let go of counts once, or the next load, which makes several in a row,
/// would have the most of them stay for good.
fn card_heap_made() {
    let kept = CARD_KEPT.load(Ordering::Relaxed);
    let more = kept_after(kept, CARD_LET_GO.swap(0, Ordering::Relaxed), crate::host::now_ms());
    if more != kept {
        CARD_KEPT.store(more, Ordering::Relaxed);
        tracing::info!(
            kept = more,
            "placed buffer heaps: a card heap let go of had to be made again, one more stays (LARP_CARD_HEAPS_FIT)"
        );
    }
}

/// Whether a take of the card pool asks for a heap ahead (under the pool
/// lock: the cheap checks first).
fn should_prefill_card(one: bool, kind: Kind, pool: &Pool) -> bool {
    one && kind == Kind::Card
        && card_prefill_on()
        && crate::host::now_ms().saturating_sub(CARD_PREFILL_ASKED.load(Ordering::Relaxed)) >= CARD_PREFILL_EVERY_MS
        && card_needs_room(pool.growth, &pool.heaps, card_ready())
}

/// Asks the card heaps' thread for a heap ahead. It looks again, with the
/// card's figures sampled then, under the card pool's growth lock, so a
/// miss meanwhile waits for its heap instead of making one of its own.
fn request_card_growth(device: &ID3D12Device) {
    use std::sync::{OnceLock, mpsc};
    static WORKER: OnceLock<Option<mpsc::SyncSender<()>>> = OnceLock::new();
    let now = crate::host::now_ms();
    let last = CARD_PREFILL_ASKED.load(Ordering::Relaxed);
    if now.saturating_sub(last) < CARD_PREFILL_EVERY_MS
        || CARD_PREFILL_ASKED.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err()
    {
        return;
    }
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(1);
        let device = device.clone();
        let work = move || {
            while rx.recv().is_ok() {
                let mut made = false;
                while make_card_heap_ahead(&device) && card_fit() {
                    made = true;
                }
                if made {
                    // Small ones are used up within milliseconds as the title
                    // loads: the next may be asked for at once, or its own
                    // threads make them (one took 42 ms).
                    CARD_PREFILL_ASKED.store(0, Ordering::Relaxed);
                }
            }
        };
        std::thread::Builder::new().name("larp-card-heaps".into()).spawn(work).ok().map(|_| tx)
    });
    if let Some(tx) = worker {
        let _ = tx.try_send(());
    }
}

/// Makes one card heap if the room is low and the card can spare it: whether
/// it was made. The growth lock is held for this one only, so that a miss
/// never waits for all the small ones that make up what is wanted.
fn make_card_heap_ahead(device: &ID3D12Device) -> bool {
    let _growth = GROWTH[Kind::Card as usize].0.lock().unwrap_or_else(|e| e.into_inner());
    let size = heap_size_of(Kind::Card);
    let whole = if card_fit() { HEAP } else { size };
    let Some(ready) = card_prefill_size(
        crate::cardmem::fresh_figures(), whole, crate::cardmem::tight_budget(), card_held(),
    ) else {
        return false;
    };
    let needed = {
        let pool = pool(Kind::Card);
        card_needs_room(pool.growth, &pool.heaps, ready)
    };
    let heap = size.min(ready);
    if !needed || grow_of(device, Kind::Card, heap, 0).is_none() {
        return false;
    }
    let made = CARD_PREFILLED.fetch_add(1, Ordering::Relaxed) + 1;
    if made == 1 {
        tracing::info!(
            heap_mb = heap >> 20,
            "placed buffer heaps: a card heap was made ahead of a miss (the first; LARP_CARD_HEAP_PREFILL)"
        );
    }
    true
}

/// Runs `work` on the heaps' thread, for what makes a heap before it is
/// needed: its driver call then holds no thread that records a list.
/// `false` where it was not taken.
pub(crate) fn ahead(work: fn()) -> bool {
    use std::sync::{OnceLock, mpsc};
    static WORKER: OnceLock<Option<mpsc::SyncSender<fn()>>> = OnceLock::new();
    WORKER
        .get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<fn()>(8);
            let run = move || {
                for work in rx {
                    work();
                }
            };
            std::thread::Builder::new().name("larp-heaps-ahead".into()).spawn(run).ok().map(|_| tx)
        })
        .as_ref()
        .is_some_and(|tx| tx.try_send(work).is_ok())
}

/// The next heap of tiles is made once fewer of the largest chunks fit.
const TILES_AHEAD: u64 = 4;
/// The same for ray tracing's, whose largest chunk is a whole heap: a slab of
/// structures (`crate::rt` `slab_size`). However much is free in heaps with a
/// tile in them, a slab finds no room there, and its heap was made by the
/// thread that asked for it, for up to 40 ms while playing.
const WHOLE_AHEAD: u64 = 2;
/// The least time between two looks at the room of the heaps of tiles.
const TILES_LOOK_MS: u64 = 50;
/// When the heaps of tiles were last looked at, by kind (fixed, geometry; and
/// those the CPU maps), and whether a heap was asked for and is not there yet.
static TILES_LOOKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static TILES_ASKED: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
/// The heaps of ray tracing's tiles kept with nothing in them: one, and
/// [`WHOLE_STAY`] where the next ones are made ahead ([`request_tiles`]).
static WHOLE_KEPT: AtomicUsize = AtomicUsize::new(1);
/// With two of these 4 MiB heaps kept, a card near its target made and let go
/// of one every two seconds in a quiet street.
const WHOLE_STAY: usize = 8;

/// The largest chunk taken of `kind`'s heaps and how many more of it are to
/// fit, for the kinds whose next heap is made ahead whatever the card has
/// left ([`tiles_ahead`]): they are small (4 and 32 MiB), and what is
/// streamed in needs them the moment they run out. Those the CPU maps are
/// made ahead while the card has room ([`mapped_room`]).
fn tile_chunk(kind: Kind) -> Option<(usize, u64, u64)> {
    match kind {
        Kind::CardTilesFixed => Some((0, FIXED_TILE_HEAP, WHOLE_AHEAD)),
        Kind::CardGeometryTiles => Some((1, crate::pieces::chunk_size(), TILES_AHEAD)),
        Kind::CardMapped => Some((2, MAPPED_CHUNK, MAPPED_AHEAD)),
        Kind::CardObjects => Some((3, OBJECTS_CHUNK, OBJECTS_AHEAD)),
        _ => None,
    }
}

/// Whether the card has room for one more heap of `heap` bytes that the CPU
/// maps: its target is kept with it, and it is not short of memory (`held`,
/// [`card_held`]).
fn mapped_room(figures: Option<crate::cardmem::Figures>, heap: u64, held: bool) -> bool {
    !held && figures.is_some_and(|f| f.budget != 0 && f.used.saturating_add(heap) <= f.target())
}

/// How many heaps of `kind` with nothing in them stay for the next pieces. Of
/// the small ones of the frame's buffers ([`card_fit`]) as many as make up a
/// large one. The sweep thins those out, but it does nothing without figures
/// to go by, nor on a large card with a small budget that is not used up.
fn spares_kept(kind: Kind) -> usize {
    if kind == Kind::Card && card_fit() {
        return CARD_KEPT_MOST;
    }
    spares_kept_with(kind, WHOLE_KEPT.load(Ordering::Relaxed), AMPLE_CARD.load(Ordering::Relaxed))
}

/// Whether the card has so much room that the small heaps' empties stay
/// ([`ample_card`]), looked at once a second.
static AMPLE_CARD: AtomicBool = AtomicBool::new(false);
/// What is left under the target before that starts, and once it runs.
const AMPLE_CARD_FROM: u64 = 1536 << 20;
const AMPLE_CARD_UNTIL: u64 = 1 << 30;

/// Whether to keep the small kinds' empty heaps (`was`: now), some 400 MiB of
/// them at the most: on a card with more than 12 GiB while more than that is
/// left under its target and it is not short of memory (`held`,
/// [`card_held`]).
fn ample_card(figures: Option<crate::cardmem::Figures>, was: bool, held: bool) -> bool {
    let least = if was { AMPLE_CARD_UNTIL } else { AMPLE_CARD_FROM };
    !held && figures.is_some_and(|f| f.budget > 12 << 30 && f.target().saturating_sub(f.used) >= least)
}

/// [`spares_kept`] with `whole` kept for ray tracing's slabs. A street full of
/// cars and people makes and lets go of structures all the time: standing
/// still, a heap was made every four seconds and another released, and each of
/// these calls can hold every thread that wants something of the driver. Where
/// the card has room for it (`ample`), what one moment leaves empty stays for
/// the next.
fn spares_kept_with(kind: Kind, whole: usize, ample: bool) -> usize {
    match kind {
        Kind::CardTilesFixed if ample => whole.max(24),
        Kind::CardTilesFixed => whole,
        Kind::CardGeometryTiles if ample => 3,
        Kind::CardMapped | Kind::CardObjects if ample => 16,
        Kind::CardMapped | Kind::CardObjects => 4,
        _ => 1,
    }
}

/// Whether `ahead` more chunks of `chunk` bytes would not fit.
fn tiles_short<H>(growth: Growth, heaps: &[Option<Heap<H>>], chunk: u64, ahead: u64) -> bool {
    if growth != Growth::Ready {
        return false;
    }
    let mut left = ahead;
    // The emptiest heaps are the last ones made, as a rule.
    for &n in heaps.iter().rev().flatten().filter(|h| h.free_bytes >= chunk).flat_map(|h| h.free.values()) {
        left = left.saturating_sub(n / chunk);
        if left == 0 {
            return false;
        }
    }
    true
}

/// Under the pool lock, after `len` bytes of `kind` were taken: whether to
/// ask for the next heap. Behind one of the largest chunks, and behind any
/// piece of a heap that had nothing in it (`opened`: one less for a slab), it
/// looks at once, as the next of them may be asked for in the same frame.
fn should_make_tiles_ahead(kind: Kind, pool: &Pool, len: u64, opened: bool) -> bool {
    let Some((i, chunk, ahead)) = tile_chunk(kind) else { return false };
    if TILES_ASKED[i].load(Ordering::Relaxed) {
        return false;
    }
    let now = crate::host::now_ms();
    let soon = now.saturating_sub(TILES_LOOKED[i].load(Ordering::Relaxed)) < TILES_LOOK_MS;
    if soon && len < chunk && !opened {
        return false;
    }
    TILES_LOOKED[i].store(now, Ordering::Relaxed);
    tiles_short(pool.growth, &pool.heaps, chunk, ahead)
}

fn request_tiles(kind: Kind) {
    let Some((i, ..)) = tile_chunk(kind) else { return };
    // A small card has better uses for a heap nothing is in.
    if crate::cardmem::tight_budget() || TILES_ASKED[i].swap(true, Ordering::Relaxed) {
        return;
    }
    if kind == Kind::CardTilesFixed {
        WHOLE_KEPT.store(WHOLE_STAY, Ordering::Relaxed);
    }
    let work: fn() = match i {
        0 => || tiles_ahead(Kind::CardTilesFixed),
        1 => || tiles_ahead(Kind::CardGeometryTiles),
        2 => || tiles_ahead(Kind::CardMapped),
        _ => || tiles_ahead(Kind::CardObjects),
    };
    if !ahead(work) {
        TILES_ASKED[i].store(false, Ordering::Relaxed);
    }
}

/// How many heaps to make at once for the first piece ever asked of a kind
/// that the CPU maps, where the card has room to keep them: what a busy scene
/// wants of them, while the title still loads and no frame waits.
fn mapped_early(kind: Kind) -> Option<usize> {
    let first = match kind {
        Kind::CardMapped => &MAPPED_EARLY[0],
        Kind::CardObjects => &MAPPED_EARLY[1],
        _ => return None,
    };
    (!first.swap(true, Ordering::Relaxed) && ample_card(crate::cardmem::sweep_figures(), false, card_held()))
        .then(|| spares_kept_with(kind, 0, true))
}

/// On the heaps' thread. A miss meanwhile waits for this heap instead of
/// making one of its own ([`take_or_grow`]); the lock is let go behind each
/// heap, so that it waits for one and not for all that are wanted.
fn tiles_ahead(kind: Kind) {
    let Some((i, chunk, ahead)) = tile_chunk(kind) else { return };
    if let Some(host) = crate::host::host() {
        let early = mapped_early(kind);
        for _ in 0..early.unwrap_or(ahead as usize) {
            if kind.mapped() && !mapped_room(crate::cardmem::sweep_figures(), heap_size_of(kind), card_held()) {
                break;
            }
            let _growth = GROWTH[kind as usize].0.lock().unwrap_or_else(|e| e.into_inner());
            let short = early.is_some() || {
                let pool = pool(kind);
                tiles_short(pool.growth, &pool.heaps, chunk, ahead)
            };
            if !short || grow(&host.device, kind, 0).is_none() {
                break;
            }
        }
    }
    TILES_ASKED[i].store(false, Ordering::Relaxed);
}

/// `LARP_RT_HEAP_BORROW` (on by default, `0|off|false|no` turns it off): what
/// finds no room in ray tracing's heaps takes a piece of the general card heaps
/// where these have more than they need ([`borrow_fit`]), and the next heap is
/// still made ahead ([`tiles_ahead`]). To make it there and then, or to wait for
/// the heaps' thread, held a thread that records the title's structures for up
/// to 55 ms. Not on a small card, whose general heaps are to empty
/// ([`FIXED_TILE_HEAP`]).
fn borrows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_RT_HEAP_BORROW")) && !crate::cardmem::tight_budget()
}

/// Where `len` bytes are borrowed of the general card heaps: in the fullest one
/// with room that something lies in, as a structure's piece may stay for long
/// and an empty heap is to go back. With `opens` in an empty one too, if it is
/// small ([`SMALL_CARD_HEAP`]) and no other has room: of small heaps, nearly
/// all that is made ahead lies in empty ones. Nowhere if less than `reserve`
/// bytes or no piece for the largest buffer ([`MOST`]) were left to the
/// frame's own buffers ([`card_needs_room`]).
fn borrow_fit<H>(heaps: &[Option<Heap<H>>], len: u64, reserve: u64, opens: bool) -> Option<(usize, u64, u64)> {
    let (mut free, mut slots) = (0, 0);
    let mut best: Option<((bool, u64), usize, u64, u64)> = None;
    for (i, h) in heaps.iter().enumerate().filter_map(|(i, h)| Some((i, h.as_ref()?))) {
        free += h.free_bytes;
        slots += h.large_slots;
        let order = (h.empty(), h.free_bytes);
        if (!h.empty() || opens && h.size <= SMALL_CARD_HEAP)
            && best.is_none_or(|(least, ..)| order < least)
            && let Some((at, n)) = h.first_fit(len)
        {
            best = Some((order, i, at, n));
        }
    }
    let (_, i, at, n) = best?;
    (free - len >= reserve && slots > n / MOST - (n - len) / MOST).then_some((i, at, n))
}

/// A piece of the general card heaps for `kind`, if it borrows and they have it
/// to spare: with the kind it goes back to.
fn borrowed(kind: Kind, len: u64) -> Option<(Kind, ID3D12Heap, usize, u64)> {
    static BORROWED: AtomicU64 = AtomicU64::new(0);
    if kind != Kind::CardTilesFixed || !borrows() {
        return None;
    }
    let piece = {
        let mut pool = pool(Kind::Card);
        // One that cannot grow now needs all it has.
        if pool.growth != Growth::Ready {
            return None;
        }
        // (a card short of memory lets go of its empty ones)
        let (i, at, n) = borrow_fit(&pool.heaps, len, heap_size_of(Kind::Card), !card_held())?;
        let h = pool.heaps[i].as_mut()?;
        h.cut(at, n, len);
        (Kind::Card, h.heap.clone(), i, at)
    };
    let times = BORROWED.fetch_add(1, Ordering::Relaxed) + 1;
    if times.is_power_of_two() {
        tracing::info!(
            times,
            kb = len >> 10,
            "placed buffer heaps: ray tracing found no room in its own and took a piece of the general ones \
             (LARP_RT_HEAP_BORROW)"
        );
    }
    Some(piece)
}

fn trim_upload(empty: usize, since: Option<u64>, now: u64, limit: usize, newest: bool) -> bool {
    match limit {
        0 => true,
        UPLOAD_KEPT.. => false,
        1 => !newest || since.is_none_or(|t| now.saturating_sub(t) >= UPLOAD_IDLE_MS),
        _ => empty > 1 && !newest && since.is_some_and(|t| now.saturating_sub(t) >= UPLOAD_IDLE_MS),
    }
}

/// Trim one cold spare per tick. Under moderate RAM pressure only the
/// newest warm spare survives, and under critical pressure none do.
/// Freeing a heap can enter the driver, so release after unlocking the table.
pub(crate) fn second() {
    crate::reflex::reports_second();
    if tracing::enabled!(tracing::Level::DEBUG) {
        let [
            placed_card_free_mb, placed_fixed_tiles_free_mb, placed_geometry_tiles_free_mb, placed_mapped_free_mb,
            placed_objects_free_mb,
        ] = card_free_mb();
        tracing::debug!(
            placed_card_free_mb,
            placed_fixed_tiles_free_mb,
            placed_geometry_tiles_free_mb,
            placed_mapped_free_mb,
            placed_objects_free_mb,
            "free space in placed buffer heaps (MiB)"
        );
    }
    let headroom = crate::pipeline::avail_memory_headroom();
    let was = low_ram();
    let ram = ram_pressure(was, headroom);
    LOW_RAM.store(ram, Ordering::Relaxed);
    if retrims_on_pressure(was, ram, headroom) {
        crate::drivercache::physical_pressure_rose();
    }
    if ram {
        crate::pager::reclaim_kept();
    }
    let ample = ample_card(crate::cardmem::sweep_figures(), AMPLE_CARD.load(Ordering::Relaxed), card_held());
    AMPLE_CARD.store(ample, Ordering::Relaxed);
    let video = crate::host::host().and_then(|h| h.video_memory());
    let limit = upload_spares(ram, headroom, video, UPLOAD_SPARES.load(Ordering::Relaxed));
    UPLOAD_SPARES.store(limit, Ordering::Relaxed);
    let shared_short = shared_short(video);
    SHARED_SHORT.store(shared_short, Ordering::Relaxed);
    // A full reaper can retry next second without making the presenting
    // thread free scratch arenas or up to 128 MiB of read buffers.
    if let Some(tx) = reaper() {
        let _ = tx.try_send(ReleaseWork::TrimIdle);
    } else {
        crate::detile_gpu::trim_idle();
    }
    let pressure = limit < UPLOAD_LIMIT;
    if !pressure && !crate::perf_flags::upload_heap_retain() {
        return;
    }
    let now = crate::host::now_ms();
    let defer = defers(ram, shared_short) && reaper().is_some();
    let mut retired = Vec::new();
    {
        let mut pool = pool(Kind::Upload);
        let empties = pool.heaps.iter().enumerate().filter_map(|(i, h)| {
            h.as_ref().filter(|h| h.empty()).map(|h| (i, h.empty_since))
        });
        let empty = empties.clone().count();
        let newest = empties.max_by_key(|&(_, since)| since).map(|(i, _)| i);
        for (i, slot) in pool.heaps.iter_mut().enumerate() {
            if slot.as_ref().is_some_and(|h| h.empty() && trim_upload(empty, h.empty_since, now, limit, newest == Some(i))) {
                if defer {
                    *slot = slot.take().and_then(|heap| defer_heap(Kind::Upload, heap));
                } else if let Some(heap) = slot.take() {
                    retired.push((Kind::Upload, heap));
                }
                if !pressure {
                    break;
                }
            }
        }
    }
    if !retired.is_empty() {
        retire_heaps(retired);
    }
}

// Charge the entire batch, including the one in the driver, until destruction
// finishes. A queue slot alone can hold several 128 MiB heaps.
const MAX_DEFERRED_BYTES: u64 = 256 << 20;
static PENDING_RELEASE: AtomicU64 = AtomicU64::new(0);

struct DeferredBytes<'a> {
    pending: &'a AtomicU64,
    bytes: u64,
}

/// Only video memory running short refuses: little RAM is no reason to
/// destroy a heap on the calling thread.
fn reserve_release(
    pending: &AtomicU64,
    bytes: u64,
    shared_short: bool,
    card: Option<crate::cardmem::Figures>,
) -> Option<DeferredBytes<'_>> {
    if shared_short || card.is_some_and(|f| f.budget != 0 && f.used >= f.target()) {
        return None;
    }
    reserve_bytes(pending, bytes, false)
}

// An individual detached allocation can exceed the queue budget. Accept
// one only when idle, with no more work admitted until its drop finishes.
fn reserve_bytes(pending: &AtomicU64, bytes: u64, single: bool) -> Option<DeferredBytes<'_>> {
    pending.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
        used.checked_add(bytes).filter(|&total| total <= MAX_DEFERRED_BYTES || (single && used == 0))
    }).ok()?;
    Some(DeferredBytes { pending, bytes })
}

impl Drop for DeferredBytes<'_> {
    fn drop(&mut self) {
        self.pending.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

struct ReleaseBatch {
    heaps: Vec<(Kind, Heap)>,
    reservation: Option<DeferredBytes<'static>>,
}

impl Drop for ReleaseBatch {
    fn drop(&mut self) {
        for (kind, heap) in self.heaps.drain(..) {
            release(kind, Some(heap));
        }
        // The reservation drops after every driver release, including on
        // worker startup failure, queue overflow or disconnection.
    }
}

/// WDDM destruction can block a translator for tens of milliseconds. Defer
/// only while there is headroom. Every fallback drops the batch off-lock.
fn retire_heaps(heaps: Vec<(Kind, Heap)>) {
    let bytes = heaps.iter().map(|(_, heap)| heap.size).sum();
    let reservation =
        reserve_release(&PENDING_RELEASE, bytes, SHARED_SHORT.load(Ordering::Relaxed), crate::cardmem::figures());
    let batch = ReleaseBatch { heaps, reservation };
    if batch.reservation.is_none() {
        return;
    }
    if let Some(tx) = reaper() {
        let _ = tx.try_send(ReleaseWork::Heaps(batch));
    }
}

/// Offers a heap in the PC's memory to the release thread without waiting, and
/// gives it back where that has no room. Called with the pool's lock held,
/// once [`reaper`] has started: nothing is destroyed here. The card's state
/// does not matter to such a heap.
fn defer_heap(kind: Kind, heap: Heap) -> Option<Heap> {
    debug_assert!(!kind.on_card());
    let Some(tx) = reaper() else { return Some(heap) };
    let Some(reservation) = reserve_release(&PENDING_RELEASE, heap.size, false, None) else { return Some(heap) };
    let batch = ReleaseBatch { heaps: vec![(kind, heap)], reservation: Some(reservation) };
    use std::sync::mpsc::TrySendError::{Disconnected, Full};
    match tx.try_send(ReleaseWork::Heaps(batch)) {
        Ok(()) => None,
        Err(Full(ReleaseWork::Heaps(mut back)) | Disconnected(ReleaseWork::Heaps(mut back))) => {
            back.heaps.pop().map(|(_, heap)| heap)
        }
        Err(_) => None,
    }
}

/// Offer independent, fence-complete backing after releasing the pool
/// lock. A refusal drops only this allocation on the caller. The worker
/// holds the byte reservation through the final driver release.
pub(crate) fn release_later<T: Send + 'static>(item: T, bytes: u64) {
    let Some(tx) = reaper() else { return };
    let Some(charge) = reserve_bytes(&PENDING_RELEASE, bytes, true) else { return };
    let _ = tx.try_send(ReleaseWork::Backing(Box::new(item), charge));
}

enum ReleaseWork {
    Heaps(ReleaseBatch),
    Backing(Box<dyn Send>, DeferredBytes<'static>),
    TrimIdle,
    TrimCard { kind: Kind, idle_ms: u64, keep: usize },
}

static REAPER: std::sync::OnceLock<Option<std::sync::mpsc::SyncSender<ReleaseWork>>> = std::sync::OnceLock::new();

fn reaper() -> Option<&'static std::sync::mpsc::SyncSender<ReleaseWork>> {
    use std::sync::mpsc;
    const REAPER_QUEUE: usize = 256;
    REAPER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(REAPER_QUEUE);
        std::thread::Builder::new().name("larp-heap-release".into()).spawn(move || {
            // SAFETY: lowers only this background reaper thread's priority so
            // WDDM teardown never preempts title or list-translator threads.
            unsafe {
                use windows::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                };
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            for work in rx {
                let _zone = larp_tracy::zone!("heap release: one let go");
                match work {
                    ReleaseWork::Heaps(batch) => drop(batch),
                    ReleaseWork::Backing(item, charge) => {
                        drop(item);
                        drop(charge);
                    }
                    ReleaseWork::TrimIdle => {
                        crate::detile_gpu::trim_idle();
                        crate::mips::trim_idle_read_pool();
                    }
                    ReleaseWork::TrimCard { kind, idle_ms, keep } => {
                        // One a sweep, and what was kept for a card with room
                        // at once when it has none left.
                        let small = kind != Kind::Card || card_fit();
                        let most = if idle_ms < SURPLUS_IDLE_MS && small { 8 } else { 1 };
                        for _ in 0..most {
                            let Some(spare) = take_spare(kind, crate::host::now_ms(), idle_ms, keep) else { break };
                            if kind == Kind::Card {
                                CARD_LET_GO.store(crate::host::now_ms().max(1), Ordering::Relaxed);
                            }
                            release(kind, Some(spare));
                        }
                    }
                }
            }
        }).ok().map(|_| tx)
    }).as_ref()
}

/// A piece of `len` bytes of a heap of `kind`: the kind it is of (`kind`, or
/// the one it was [`borrowed`] from), the heap, its number and the offset.
/// Taken from the fullest heap with a free piece that long (module comment,
/// "Heaps go back"), first fit within it; a heap is made when none has room.
///
/// `POOLS` protects the table only: the heap is made outside the pool lock, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Only misses serialize, and only within the same kind.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(Kind, ID3D12Heap, usize, u64)> {
    let one = crate::perf_flags::heap_grow_one();
    // Some(None) is a refusal, not a request for more space.
    let available = || {
        let mut pool = pool(kind);
        if let Some((i, at, n)) = fullest_fit(&pool.heaps, len)
            && let Some(h) = pool.heaps[i].as_mut()
        {
            let opened = h.empty();
            h.cut(at, n, len);
            let result = (kind, h.heap.clone(), i, at);
            // Trigger background upload refill for any allocation size so small
            // command-list scratch chunks cannot drain the pool to zero and hit
            // a synchronous 128 MiB CreateHeap stall on a translator thread.
            let ahead = should_prefill_upload(one, kind, &pool)
                || should_prefill_card(one, kind, &pool)
                || one && should_make_tiles_ahead(kind, &pool, len, opened);
            return Some(Some((result, ahead)));
        }
        let growth = pool.growth;
        drop(pool);
        if let Some(piece) = borrowed(kind, len) {
            return Some(Some((piece, one)));
        }
        (growth != Growth::Ready && !growth.allowed(crate::host::now_ms())).then_some(None)
    };
    let make = || {
        let (heap, number, at) = grow(device, kind, len)?;
        // A miss on the card pool made its heap here: the next one is made
        // ahead if the room runs low again (the thread looks). As for tiles,
        // of which there was none ahead.
        let ahead = one
            && (kind == Kind::Upload && heap_size_of(kind) - len < 2 * MOST
                || kind == Kind::Card && card_prefill_on()
                || tile_chunk(kind).is_some());
        Some(((kind, heap, number, at), ahead))
    };
    // For what the CPU maps, no heap is made here nor waited for: the taker has
    // a way of its own, and the next one finds the heap asked for now.
    let taken = if kind.mapped() { available().flatten() } else { take_or_grow(kind, one, available, make) };
    let Some((piece, ahead)) = taken else {
        if one && kind.mapped() {
            request_tiles(kind);
        }
        return None;
    };
    if ahead {
        match kind {
            Kind::Upload if upload_growth_allowed() => request_growth(device),
            Kind::Card => request_card_growth(device),
            _ => request_tiles(kind),
        }
    }
    Some(piece)
}

fn take_or_grow<T>(
    kind: Kind,
    one: bool,
    available: impl Fn() -> Option<Option<T>>,
    make: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if !one {
        available().unwrap_or_else(make)
    } else if kind == Kind::Upload {
        UPLOAD_GROWTH.get_or_grow(UPLOAD_WAIT, available, make)
    } else {
        available().unwrap_or_else(|| {
            let _growth = {
                let _wait = larp_tracy::zone!("placed buffer heaps: wait for one being made");
                GROWTH[kind as usize].0.lock().unwrap_or_else(|e| e.into_inner())
            };
            available().unwrap_or_else(make)
        })
    }
}

// DRED can report released heaps alongside live ones. Pool slots are reused,
// so give each named heap a generation shared across all kinds and devices.
fn heap_name(kind: Kind, size: u64) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let generation = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("placed buffer heap {kind:?} gen={generation} bytes={size}")
}

fn grow(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    if kind == Kind::CardTilesFixed && let Some(piece) = lend(len) {
        return Some(piece);
    }
    grow_of(device, kind, heap_size_of(kind), len)
}

/// `LARP_RT_HEAP_LEND` (off by default, `1|on|true|yes` turns it on): where
/// geometry's heaps have more chunks free than the next ones it streams in need
/// ([`LEND_PAST`]), one of them serves as ray tracing's next heap, which is as
/// large. No driver call, and no more of the card's memory: geometry's chunks
/// never move, so behind a crowded street hundreds of megabytes lie free
/// between them, while ray tracing made heap after heap.
///
/// What was one's is the other's by the rule under which either's heap may be
/// released: only free pieces are lent and go back, which no submission uses
/// and no tile is mapped to (module comment).
fn lends() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_RT_HEAP_LEND")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    }) && crate::pieces::chunk_size() == FIXED_TILE_HEAP
}

/// The chunks geometry keeps free for itself: twice what has its own next heap
/// made ([`TILES_AHEAD`]).
const LEND_PAST: u64 = 2 * TILES_AHEAD;
/// Chunks lent now.
static LENT: AtomicU64 = AtomicU64::new(0);

/// The bytes of geometry's heaps lent to ray tracing's, for the log.
pub(crate) fn lent_bytes() -> u64 {
    LENT.load(Ordering::Relaxed) * FIXED_TILE_HEAP
}

/// The chunk of geometry's heaps to lend, if they can spare one: of the fullest
/// with one free, so that the others may still empty.
fn chunk_to_lend<H>(heaps: &[Option<Heap<H>>]) -> Option<(usize, u64, u64)> {
    let free: u64 = heaps.iter().flatten().map(|h| h.free_bytes / FIXED_TILE_HEAP).sum();
    if free > LEND_PAST { fullest_fit(heaps, FIXED_TILE_HEAP) } else { None }
}

/// A chunk of geometry's as a heap for ray tracing's tiles, its first `len`
/// bytes taken: as [`grow_of`].
fn lend(len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    if !lends() || len > FIXED_TILE_HEAP {
        return None;
    }
    let (heap, parent, base) = {
        let mut pool = pool(Kind::CardGeometryTiles);
        let (i, at, n) = chunk_to_lend(&pool.heaps)?;
        let h = pool.heaps[i].as_mut()?;
        h.cut(at, n, FIXED_TILE_HEAP);
        (h.heap.clone(), i, at)
    };
    LENT.fetch_add(1, Ordering::Relaxed);
    let made = lent_heap(heap.clone(), parent, base, len);
    let number = install(&mut pool(Kind::CardTilesFixed).heaps, made);
    Some((heap, number, base))
}

fn lent_heap<H>(heap: H, parent: usize, base: u64, len: u64) -> Heap<H> {
    let free_bytes = FIXED_TILE_HEAP - len;
    Heap {
        _mapped: None,
        heap,
        size: FIXED_TILE_HEAP,
        free: (free_bytes > 0).then_some((base + len, free_bytes)).into_iter().collect(),
        free_bytes,
        large_slots: free_bytes / MOST,
        empty_since: (len == 0).then(crate::host::now_ms),
        lent: Some((parent, base)),
    }
}

/// Gives a lent chunk back to geometry's heaps; any other heap is still to be
/// released. No pool may be locked.
fn lent_back(h: Heap) -> Option<Heap> {
    let Some((parent, base)) = h.lent else { return Some(h) };
    // (geometry's heap may go with it: not while this holds a reference)
    drop(h);
    LENT.fetch_sub(1, Ordering::Relaxed);
    put_back(Kind::CardGeometryTiles, parent, base, FIXED_TILE_HEAP);
    None
}

/// Puts a heap in the table: its number.
fn install<H>(heaps: &mut Vec<Option<Heap<H>>>, made: Heap<H>) -> usize {
    match heaps.iter().position(Option::is_none) {
        Some(i) => {
            heaps[i] = Some(made);
            i
        }
        None => {
            heaps.push(Some(made));
            heaps.len() - 1
        }
    }
}

// A zero reservation installs a whole spare. Failure to make a speculative
// heap must never blacklist normal allocations.
fn grow_of(device: &ID3D12Device, kind: Kind, size: u64, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let free_bytes = size.checked_sub(len)?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card | Kind::CardTilesFixed | Kind::CardGeometryTiles => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
            }
            Kind::CardMapped | Kind::CardObjects => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() }
            }
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let _driver = match kind {
        Kind::CardTilesFixed => larp_tracy::zone!("driver: a heap made (ray tracing's tiles)"),
        Kind::CardGeometryTiles => larp_tracy::zone!("driver: a heap made (geometry's tiles)"),
        Kind::Card => larp_tracy::zone!("driver: a heap made (the card's buffers)"),
        Kind::CardMapped | Kind::CardObjects => larp_tracy::zone!("driver: a heap made (the card's, the CPU maps)"),
        Kind::Upload | Kind::ReadBack | Kind::Shared => larp_tracy::zone!("driver: a heap made"),
    };
    let made = create_heap(device, desc, unzeroed(kind));
    let error = made.as_ref().err().map(|e| e.code());
    let Ok(heap) = made else {
        if len == 0 {
            return None;
        }
        let mut pool = pool(kind);
        let previous = pool.growth;
        pool.growth = previous.failed(error, crate::host::now_ms());
        let state = pool.growth;
        drop(pool);
        if previous == Growth::Ready || (previous != state && state == Growth::Unsupported) {
            tracing::warn!(kind = kind as usize, ?error, ?state, "heap growth failed, falling back to committed buffers");
        }
        return None;
    };
    crate::made::at("heap of placed buffers", size);
    if kind == Kind::Card && card_fit() {
        card_heap_made();
    }
    crate::hostmem::heap_of_pieces(kind.place(), size);
    crate::host::name(&heap, || heap_name(kind, size));
    let mapped = if kind.mapped() {
        // As the buffers of their own that these pieces stand for.
        crate::residency::set_heap(device, &heap, crate::residency::Priority::Elevated);
        map_whole(device, &heap, size)
    } else {
        None
    };
    let mut free = BTreeMap::new();
    if free_bytes > 0 {
        free.insert(len, free_bytes);
    }
    let made = Heap {
        _mapped: mapped, heap: heap.clone(), size, free, free_bytes, large_slots: free_bytes / MOST,
        empty_since: (len == 0).then(crate::host::now_ms),
        lent: None,
    };
    let mut pool = pool(kind);
    // Returns or a pressure sweep can race a speculative CreateHeap.
    if len == 0 && match kind {
        Kind::Upload => !upload_growth_allowed()
            || pool.heaps.iter().flatten().filter(|h| h.empty()).count() >= UPLOAD_SPARES.load(Ordering::Relaxed),
        // (a small one that came too late stays as a spare)
        Kind::Card => card_held() || (!card_fit() && !card_needs_room(pool.growth, &pool.heaps, size)),
        _ => kind.mapped() && card_held(),
    } {
        drop(pool);
        release(kind, Some(made));
        return None;
    }
    if len != 0 && matches!(pool.growth, Growth::RetryAfter(_)) {
        pool.growth = Growth::Ready;
    }
    let number = install(&mut pool.heaps, made);
    Some((heap, number, 0))
}

/// `LARP_PC_HEAPS_QUICK` (on by default, `0` or `off` turns it off): heaps of
/// the PC's memory that take less time to make, for other threads' textures
/// and heaps wait meanwhile. [`Kind::Shared`]'s are small ([`SHARED_HEAP`]),
/// and none is zeroed ([`unzeroed`]).
fn quick_pc_heaps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_PC_HEAPS_QUICK", "the PC's buffer heaps not zeroed, ray tracing's small")
}

/// Whoever takes a piece expects old bytes in it (module comment), so the
/// system need not zero the PC's memory for a heap. Made again and again, one
/// of 64 MiB took 5.5 and 15.9 ms zeroed (two runs), and 1.3 and 1.8 not
/// zeroed. For the card's memory it made no difference.
fn unzeroed(kind: Kind) -> D3D12_HEAP_FLAGS {
    if !kind.on_card() && quick_pc_heaps() { D3D12_HEAP_FLAG_CREATE_NOT_ZEROED } else { D3D12_HEAP_FLAG_NONE }
}

/// The heap of `desc`, without `extra` flags where the system does not know them.
fn create_heap(device: &ID3D12Device, mut desc: D3D12_HEAP_DESC, extra: D3D12_HEAP_FLAGS) -> windows::core::Result<ID3D12Heap> {
    let make = |desc: &D3D12_HEAP_DESC| {
        let mut heap: Option<ID3D12Heap> = None;
        let started = std::time::Instant::now();
        // SAFETY: plain creation.
        let made = unsafe { device.CreateHeap(desc, &mut heap) };
        crate::host::note_hitch_us(crate::host::HITCH_HEAPS, started.elapsed().as_micros() as u64);
        made?;
        heap.ok_or_else(windows::core::Error::empty)
    };
    let plain = desc.Flags;
    desc.Flags |= extra;
    make(&desc).or_else(|e| {
        if extra == D3D12_HEAP_FLAG_NONE || e.code() != windows::Win32::Foundation::E_INVALIDARG {
            return Err(e);
        }
        desc.Flags = plain;
        make(&desc)
    })
}

/// A buffer over the whole of `heap`, mapped as long as the heap lives: the
/// mapping of a piece then never is the heap's first one, which the thread
/// that takes the piece would wait for.
fn map_whole(device: &ID3D12Device, heap: &ID3D12Heap, size: u64) -> Option<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: a heap of ours. Nothing reads or writes this buffer, so the
    // pieces' own may lie over it.
    unsafe {
        device
            .CreatePlacedResource(
                heap, 0, &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None, &mut made,
            )
            .ok()?;
        made.as_ref()?.Map(0, None, Some(&mut data)).ok()?;
    }
    made
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: Kind, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    GIVEN.0.fetch_add(1, Ordering::Relaxed);
}

// At moderate pressure keep the newly emptied heap in preference to a
// colder spare. A burst ending just before the sweep still gets reused.
fn retire_on_return(limit: usize, returned: usize, mut others: impl Iterator<Item = usize>) -> Option<usize> {
    match limit {
        0 => Some(returned),
        1 => others.next(),
        _ => others.nth(limit - 1).map(|_| returned),
    }
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare ([`spares_kept`];
/// module comment, "Heaps go back").
fn put_back(kind: Kind, heap: usize, at: u64, len: u64) {
    let retain = kind == Kind::Upload && crate::perf_flags::upload_heap_retain();
    let released = {
        let mut pool = pool(kind);
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.give_back(at, len);
        if !h.empty() {
            return;
        }
        if kind.on_card() || kind == Kind::Upload {
            h.empty_since = Some(crate::host::now_ms());
        }
        // A lent chunk waits in geometry's heaps for whoever needs it next.
        let lent = h.lent.is_some();
        let mut others = pool.heaps.iter().enumerate().filter_map(|(i, h)| {
            (i != heap && h.as_ref().is_some_and(Heap::empty)).then_some(i)
        });
        let limit = UPLOAD_SPARES.load(Ordering::Relaxed);
        let retire = if lent {
            Some(heap)
        } else if kind == Kind::Upload && (retain || limit < UPLOAD_LIMIT) {
            if defers(low_ram(), SHARED_SHORT.load(Ordering::Relaxed)) && limit < UPLOAD_LIMIT {
                None // The next sweep offers it, within the second.
            } else {
                retire_on_return(limit, heap, others)
            }
        } else {
            others.nth(spares_kept(kind) - 1).map(|_| heap)
        };
        retire.and_then(|i| pool.heaps[i].take())
    };
    // The pool lock is gone before either deferred or immediate destruction.
    if let Some(heap) = released.and_then(lent_back) {
        retire_heaps(vec![(kind, heap)]);
    }
}

fn release(kind: Kind, released: Option<Heap>) {
    if let Some(h) = released.and_then(lent_back) {
        let size = h.size;
        {
            let _driver = larp_tracy::zone!("driver: a heap let go of");
            drop(h);
        }
        crate::hostmem::heap_of_pieces_gone(kind.place(), size);
        RELEASED.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CardTrim {
    Surplus,
    Pressure(u64),
}

/// The card heaps' sweep for figures `f`. Past the budget, and while the card
/// recovers from a spill (`crate::cardmem::recovering`, Wave 5L) even once
/// back under it, a spare empty for one sweep goes: what the system moved to
/// the PC's memory needs that room to come back.
fn card_trim(f: crate::cardmem::Figures, tight: bool, recovering: bool, level: u32) -> Option<CardTrim> {
    if f.over_budget() || (recovering && f.budget != 0) {
        Some(CardTrim::Pressure(OVER_BUDGET_IDLE_MS))
    } else if f.budget != 0 && (level >= 1 || ((tight || crate::texheap::compact_budget(f.budget)) && f.used >= f.target())) {
        Some(CardTrim::Pressure(SPARE_IDLE_MS))
    } else if !tight && f.budget != 0 {
        Some(CardTrim::Surplus)
    } else {
        None
    }
}

// Adapted from hodenbaer's VODKA #1541. A pool that cannot grow may
// still be able to serve the next allocation from its spare.
fn trim_card_spare(growth: Growth, empty: bool, empty_since: Option<u64>, now: u64, idle_ms: u64) -> bool {
    empty && growth.allowed(now) && empty_since.is_some_and(|since| now.saturating_sub(since) >= idle_ms)
}

// Under normal load remove only surplus spares, oldest first. Keep the
// decision and the removal under the same lock as allocation and return.
fn take_spare(kind: Kind, now: u64, idle_ms: u64, keep: usize) -> Option<Heap> {
    let mut pool = pool(kind);
    let growth = pool.growth;
    take_cold_spare(&mut pool.heaps, growth, now, idle_ms, keep)
}

fn take_cold_spare<H>(
    heaps: &mut [Option<Heap<H>>], growth: Growth, now: u64, idle_ms: u64, keep: usize,
) -> Option<Heap<H>> {
    if keep != 0 && heaps.iter().flatten().filter(|h| h.empty()).nth(keep).is_none() {
        return None;
    }
    heaps.iter_mut()
        .filter(|h| h.as_ref().is_some_and(|h| trim_card_spare(growth, h.empty(), h.empty_since, now, idle_ms)))
        .min_by_key(|h| h.as_ref().and_then(|h| h.empty_since))
        .and_then(Option::take)
}

/// Releases cold, fully empty DEFAULT heaps. Under pressure even the last spare can go.
/// The pool lock covers the age check and removal, so a racing allocation
/// either gets the heap and clears its age or searches for another one.
pub(crate) fn trim_idle_card_spare() {
    let Some(f) = crate::cardmem::figures() else { return };
    let room = card_prefill_room(Some(f), HEAP, crate::cardmem::tight_budget());
    CARD_READY.store(if room { HEAP } else { SMALL_CARD_HEAP }, Ordering::Relaxed);
    let idle_ms = match card_trim(f, crate::cardmem::tight_budget(), crate::cardmem::recovering(), crate::cardmem::pressure_level()) {
        None => return,
        Some(CardTrim::Surplus) => {
            // This sweep runs under the submission lock. Let the reaper
            // check the pool and release any surplus without blocking it.
            if let Some(tx) = reaper() {
                let ample = AMPLE_CARD.load(Ordering::Relaxed);
                let (idle_ms, keep) =
                    if card_fit() { (CARD_IDLE_MS, card_kept(room || ample)) } else { (SURPLUS_IDLE_MS, 1) };
                let _ = tx.try_send(ReleaseWork::TrimCard { kind: Kind::Card, idle_ms, keep });
                if !ample {
                    for kind in CARD_KINDS.into_iter().filter(|&k| k != Kind::Card) {
                        let _ = tx.try_send(ReleaseWork::TrimCard { kind, idle_ms: SURPLUS_IDLE_MS, keep: spares_kept(kind) });
                    }
                }
            }
            return;
        }
        Some(CardTrim::Pressure(idle_ms)) => idle_ms,
    };
    // Queue the cold check itself. A refused offer leaves the spare in
    // the pool, available for reuse or a later sweep. The worker rechecks
    // age and growth under the pool lock and releases after unlocking.
    let Some(tx) = reaper() else { return };
    let small = usize::from(!crate::cardmem::tight_budget());
    for kind in CARD_KINDS {
        // A spare for tiles is 4 or 32 MiB: on a card of 10 GB and more it
        // stays, for what is streamed in next ([`tiles_ahead`]). So does one
        // of the small ones of the frame's buffers: none is made ahead now.
        let keep = match kind {
            Kind::Card if card_fit() => small,
            Kind::Card | Kind::CardMapped | Kind::CardObjects => 0,
            _ => small * spares_kept(kind),
        };
        let _ = tx.try_send(ReleaseWork::TrimCard { kind, idle_ms, keep });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_KINDS: [Kind; KINDS] = [
        Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared, Kind::CardTilesFixed, Kind::CardGeometryTiles,
        Kind::CardMapped, Kind::CardObjects,
    ];

    #[test]
    fn free_mb_sums_fragments_and_spares_before_rounding_and_skips_released_heaps() {
        let fragments = || card_heap(2 << 20, &[(0, 384 << 10), (1 << 20, 384 << 10)]);
        let spare = card_heap(FIXED_TILE_HEAP, &[(0, FIXED_TILE_HEAP)]);
        assert_eq!(free_mb(&[fragments(), None, fragments(), spare]), 1 + (FIXED_TILE_HEAP >> 20));
    }

    #[test]
    fn fullest_fit_skips_fragmented_heaps_and_keeps_first_tie() {
        let heaps = [
            None,
            card_heap(64, &[(0, 48)]),
            card_heap(64, &[(0, 8), (16, 8)]),
            card_heap(64, &[(0, 8), (24, 16)]),
            card_heap(64, &[(0, 24)]),
            card_heap(64, &[(32, 16)]),
        ];
        assert_eq!(fullest_fit(&heaps[..5], 16), Some((3, 24, 16)));
        assert_eq!(fullest_fit(&heaps, 16), Some((5, 32, 16)));
        assert_eq!(fullest_fit(&heaps, 49), None);
    }

    #[test]
    fn kinds_lock_independently_and_pieces_coalesce_on_return() {
        assert_eq!(std::mem::align_of_val(&POOLS[0]), 64);
        assert_eq!(std::mem::align_of_val(&GROWTH[0]), 64);
        assert_eq!(std::mem::align_of_val(&PLACED), 64);
        let mut guards = Vec::new();
        for kind in ALL_KINDS {
            guards.push(POOLS[kind as usize].0.try_lock().expect("independent pool"));
        }
        assert_eq!(card_free_mb(), [None; CARD_KINDS.len()]);
        drop(guards);

        for kind in ALL_KINDS {
            let mut heap = Heap {
                _mapped: None, heap: kind, size: 64, free: BTreeMap::from([(0, 64)]), free_bytes: 64, large_slots: 0,
                empty_since: Some(0), lent: None,
            };
            for len in [16, 32] {
                let (at, n) = heap.first_fit(len).unwrap();
                heap.cut(at, n, len);
            }
            assert_eq!(heap.first_fit(17), None);
            assert_eq!(heap.empty_since, None);
            heap.give_back(0, 16);
            assert_eq!(heap.free_bytes, 32);
            assert_eq!(heap.first_fit(32), None); // Two separate pieces.
            heap.give_back(16, 32);
            assert!(heap.empty());
            assert_eq!(heap.first_fit(64), Some((0, 64)));
        }
    }

    fn card_heap(size: u64, pieces: &[(u64, u64)]) -> Option<Heap<()>> {
        let free: BTreeMap<u64, u64> = pieces.iter().copied().collect();
        let free_bytes = free.values().sum();
        let large_slots = free.values().map(|&n| n / MOST).sum();
        Some(Heap { _mapped: None, heap: (), size, free, free_bytes, large_slots, empty_since: None, lent: None })
    }

    #[test]
    fn geometry_lends_ray_tracing_whole_chunks_it_has_more_than_enough_of() {
        const MIB: u64 = 1 << 20;
        let size = geometry_heap_size(crate::pieces::CHUNK_NORMAL, false);
        assert_eq!((crate::pieces::CHUNK_NORMAL, size), (FIXED_TILE_HEAP, 8 * FIXED_TILE_HEAP));
        // What stays free is more than what has the next heap made.
        assert!(LEND_PAST > TILES_AHEAD);
        let chunk = |i: u64| (i * FIXED_TILE_HEAP, FIXED_TILE_HEAP);
        let mut heaps = vec![card_heap(size, &[(0, size)]), None, card_heap(size, &[chunk(5)]), card_heap(size, &[chunk(1), chunk(3)])];
        assert_eq!(chunk_to_lend::<()>(&[]), None);
        assert_eq!(chunk_to_lend(&heaps[..1]), None, "eight are geometry's own");
        // The fullest one's, and the chunk is a heap like another, but that its
        // offsets are those of the heap it lies in.
        let (parent, base, n) = chunk_to_lend(&heaps).unwrap();
        assert_eq!((parent, base, n), (2, 20 * MIB, 4 * MIB));
        heaps[parent].as_mut().unwrap().cut(base, n, FIXED_TILE_HEAP);
        let mut lent = lent_heap((), parent, base, STEP);
        assert_eq!(lent.first_fit(FIXED_TILE_HEAP), None);
        let (at, n) = lent.first_fit(MIB).unwrap();
        assert_eq!((at, n), (base + STEP, FIXED_TILE_HEAP - STEP));
        lent.cut(at, n, MIB);
        lent.give_back(base, STEP);
        assert!(!lent.empty());
        lent.give_back(at, MIB);
        assert!(lent.empty());
        assert_eq!(lent.free, BTreeMap::from([(base, FIXED_TILE_HEAP)]));
        assert_eq!(lent.lent, Some((parent, base)));
        let whole = lent_heap((), parent, base, FIXED_TILE_HEAP);
        assert!(whole.free.is_empty() && whole.free_bytes == 0 && whole.empty_since.is_none());
        assert!(lent_heap((), parent, base, 0).empty());
        // Lent until geometry has no more than its own, then back as it was.
        let mut out = vec![(parent, base)];
        while let Some((i, at, n)) = chunk_to_lend(&heaps) {
            heaps[i].as_mut().unwrap().cut(at, n, FIXED_TILE_HEAP);
            out.push((i, at));
        }
        assert_eq!(out, [(2, 20 * MIB), (3, 4 * MIB), (3, 12 * MIB)]);
        for (i, at) in out {
            heaps[i].as_mut().unwrap().give_back(at, FIXED_TILE_HEAP);
        }
        assert_eq!(heaps[3].as_ref().unwrap().free, BTreeMap::from([chunk(1), chunk(3)]));
        assert_eq!(free_mb(&heaps), 11 * 4);
    }

    #[test]
    fn a_heap_installed_takes_the_first_number_free() {
        let mut heaps = vec![card_heap(STEP, &[]), None, None];
        assert_eq!(install(&mut heaps, card_heap(STEP, &[]).unwrap()), 1);
        assert_eq!(install(&mut heaps, card_heap(STEP, &[]).unwrap()), 2);
        assert_eq!(install(&mut heaps, card_heap(STEP, &[]).unwrap()), 3);
        assert!(heaps.iter().all(Option::is_some));
    }

    #[test]
    fn the_next_heap_of_tiles_is_asked_for_while_a_few_chunks_still_fit() {
        const MIB: u64 = 1 << 20;
        let whole = || card_heap(FIXED_TILE_HEAP, &[(0, FIXED_TILE_HEAP)]);
        let holes = || card_heap(FIXED_TILE_HEAP, &[(0, 64 << 10), (MIB, 960 << 10)]);
        assert!(tiles_short::<()>(Growth::Ready, &[], MIB, TILES_AHEAD));
        assert!(!tiles_short(Growth::Ready, &[holes(), None, whole()], MIB, TILES_AHEAD));
        // Free bytes in pieces a chunk does not fit in are no room for it.
        assert!(tiles_short(Growth::Ready, &[holes(), holes(), holes(), holes(), holes()], MIB, TILES_AHEAD));
        let used = || card_heap(FIXED_TILE_HEAP, &[(MIB, 3 * MIB)]);
        assert!(tiles_short(Growth::Ready, &[used(), holes()], MIB, TILES_AHEAD));
        assert!(!tiles_short(Growth::Ready, &[used(), used()], MIB, TILES_AHEAD));
        // A pool that cannot grow asks for nothing.
        assert!(!tiles_short::<()>(Growth::Unsupported, &[], MIB, TILES_AHEAD));
        assert!(!tiles_short::<()>(Growth::RetryAfter(5), &[], MIB, TILES_AHEAD));
    }

    #[test]
    fn slabs_of_structures_need_heaps_with_nothing_in_them() {
        const MIB: u64 = 1 << 20;
        let (_, chunk, ahead) = tile_chunk(Kind::CardTilesFixed).unwrap();
        assert_eq!((chunk, ahead), (FIXED_TILE_HEAP, WHOLE_AHEAD));
        let short = |heaps: &[Option<Heap<()>>]| tiles_short(Growth::Ready, heaps, chunk, ahead);
        let whole = || card_heap(FIXED_TILE_HEAP, &[(0, FIXED_TILE_HEAP)]);
        let used = || card_heap(FIXED_TILE_HEAP, &[(MIB, 3 * MIB)]);
        // 24 MiB free, and no room for one slab.
        let many: Vec<_> = (0..8).map(|_| used()).collect();
        assert!(fullest_fit(&many, FIXED_TILE_HEAP).is_none());
        assert!(short(&many));
        assert!(short(&[used(), None, whole()]));
        assert!(!short(&[whole(), used(), None, whole()]));
        // Two whole heaps are room for the smaller chunks too.
        assert!(!tiles_short(Growth::Ready, &[whole(), whole()], MIB, TILES_AHEAD));
        // Kept once they are made ahead; every other kind keeps one, or as
        // many of the small ones that the CPU maps as are made ahead.
        let kept = |kind| spares_kept_with(kind, WHOLE_STAY, false);
        assert_eq!(kept(Kind::CardTilesFixed), WHOLE_STAY);
        assert!(WHOLE_STAY as u64 >= WHOLE_AHEAD);
        assert!(ALL_KINDS.into_iter().filter(|&k| k != Kind::CardTilesFixed && !k.mapped()).all(|k| kept(k) == 1));
        for (kind, heap) in [(Kind::CardMapped, MAPPED_HEAP), (Kind::CardObjects, OBJECTS_HEAP)] {
            let (_, chunk, ahead) = tile_chunk(kind).unwrap();
            assert!(kept(kind) as u64 * heap >= chunk * ahead, "{kind:?}");
        }
    }

    #[test]
    fn structures_borrow_only_what_the_frames_buffers_do_not_need() {
        let mib = |n: u64| n << 20;
        let spare = || card_heap(HEAP, &[(0, HEAP)]);
        // The fullest heap with room, not the empty one, nor a small empty one.
        let heaps = [
            card_heap(HEAP, &[(0, mib(40))]),
            spare(),
            None,
            card_heap(HEAP, &[(0, STEP), (mib(8), mib(5))]),
            card_heap(HEAP, &[(mib(4), mib(3))]),
            card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP)]),
        ];
        for opens in [false, true] {
            assert_eq!(borrow_fit(&heaps, FIXED_TILE_HEAP, HEAP, opens), Some((3, mib(8), mib(5))));
            assert_eq!(borrow_fit(&heaps, mib(1), HEAP, opens), Some((4, mib(4), mib(3))));
            assert_eq!(borrow_fit(&heaps, mib(6), HEAP, opens), Some((0, 0, mib(40))));
            assert_eq!(borrow_fit(&heaps, mib(41), HEAP, opens), None, "an empty heap would never go back");
            assert_eq!(borrow_fit::<()>(&[], STEP, HEAP, opens), None);
        }

        // No more than leaves the general heaps their room: taken until
        // nothing is given, they still ask for no heap of their own.
        let mut heaps = [card_heap(HEAP, &[(mib(16), HEAP - mib(16))]), card_heap(HEAP, &[(0, mib(60))])];
        let mut taken = 0;
        while let Some((i, at, n)) = borrow_fit(&heaps, FIXED_TILE_HEAP, HEAP, true) {
            heaps[i].as_mut().unwrap().cut(at, n, FIXED_TILE_HEAP);
            taken += FIXED_TILE_HEAP;
            assert!(!card_needs_room(Growth::Ready, &heaps, HEAP));
        }
        assert_eq!(taken, mib(44));
        assert_eq!(heaps.iter().flatten().map(|h| h.free_bytes).sum::<u64>(), HEAP);

        // Nor the last piece the largest buffer fits in.
        let scattered: Vec<(u64, u64)> = (0..4).map(|i| (i * MOST, MOST - STEP)).collect();
        let heaps = [card_heap(HEAP, &scattered), card_heap(HEAP, &scattered), card_heap(HEAP, &[(0, MOST)])];
        assert_eq!(borrow_fit(&heaps, STEP, HEAP, true), None);
        let mut roomier = heaps.into_iter().collect::<Vec<_>>();
        roomier.push(card_heap(HEAP, &[(0, 2 * MOST)]));
        assert_eq!(borrow_fit(&roomier, STEP, HEAP, true), Some((2, 0, MOST)));
    }

    #[test]
    fn structures_open_a_small_empty_heap_only_while_another_one_stays() {
        let mib = |n: u64| n << 20;
        let empty = || card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP)]);
        let mut heaps = [empty(), card_heap(SMALL_CARD_HEAP, &[(mib(4), mib(3))]), empty(), empty()];
        let fit = |heaps: &[_], len, opens| borrow_fit(heaps, len, SMALL_CARD_HEAP, opens);
        // What something lies in comes first, and is all there is on a card that is short.
        assert_eq!(fit(&heaps, mib(1), true), Some((1, mib(4), mib(3))));
        assert_eq!(fit(&heaps, FIXED_TILE_HEAP, false), None);
        assert_eq!(fit(&heaps, FIXED_TILE_HEAP, true), Some((0, 0, SMALL_CARD_HEAP)));

        // One is filled before the next is opened, and the last one stays whole.
        let mut order = Vec::new();
        while let Some((i, at, n)) = fit(&heaps, FIXED_TILE_HEAP, true) {
            heaps[i].as_mut().unwrap().cut(at, n, FIXED_TILE_HEAP);
            order.push(i);
            assert!(!card_needs_room(Growth::Ready, &heaps, SMALL_CARD_HEAP));
        }
        assert_eq!(order, [[0usize; 8], [2; 8]].concat());
        assert!(heaps[3].as_ref().unwrap().empty());
        // Nor is a large one opened, or the only small one.
        assert_eq!(fit(&[card_heap(HEAP, &[(0, HEAP)]), card_heap(HEAP, &[(0, HEAP)])], STEP, true), None);
        assert_eq!(fit(&[empty(), card_heap(HEAP, &[(0, mib(31)), (mib(40), mib(31))])], mib(32), true), None);
    }

    #[test]
    fn small_heaps_stay_while_a_large_card_has_room() {
        const MIB: u64 = 1 << 20;
        let f = |budget, left: u64| {
            let f = crate::cardmem::Figures { budget, system: budget, used: 0 };
            Some(crate::cardmem::Figures { used: f.target() - left, ..f })
        };
        let large = 15 << 30;
        assert!(ample_card(f(large, AMPLE_CARD_FROM), false, false));
        assert!(!ample_card(f(large, AMPLE_CARD_FROM - 1), false, false));
        // What it keeps does not end it.
        assert!(ample_card(f(large, AMPLE_CARD_FROM - 1), true, false));
        assert!(ample_card(f(large, AMPLE_CARD_UNTIL), true, false));
        assert!(!ample_card(f(large, AMPLE_CARD_UNTIL - 1), true, false));
        assert!(!ample_card(f(large, AMPLE_CARD_FROM), true, true), "a card that recovers keeps none");
        assert!(!ample_card(f(12 << 30, 8 << 30), true, false), "12 GB cards go by the usual rule");
        assert!(!ample_card(None, true, false));
        let kept = |kind| spares_kept_with(kind, WHOLE_STAY, true) as u64;
        assert_eq!((kept(Kind::Card), kept(Kind::Upload)), (1, 1));
        let bytes = kept(Kind::CardTilesFixed) * FIXED_TILE_HEAP
            + kept(Kind::CardGeometryTiles) * (32 * MIB)
            + kept(Kind::CardMapped) * MAPPED_HEAP
            + kept(Kind::CardObjects) * OBJECTS_HEAP;
        assert!(bytes <= 384 * MIB && AMPLE_CARD_FROM - AMPLE_CARD_UNTIL > bytes, "{bytes}");
    }

    #[test]
    fn prefill_capacity_matches_free_runs_after_mixed_returns() {
        let mut h = card_heap(HEAP, &[(0, HEAP)]).unwrap();
        let mut live = Vec::new();
        let check = |h: &Heap<()>| {
            assert_eq!(h.free_bytes, h.free.values().sum::<u64>());
            assert_eq!(h.large_slots, h.free.values().map(|&n| n / MOST).sum::<u64>());
            assert_eq!(h.first_fit(MOST).is_some(), h.large_slots != 0);
        };
        for len in [STEP, MOST, MOST - STEP, MOST / 2, STEP, MOST / 2 - STEP, MOST] {
            let (at, n) = h.first_fit(len).unwrap();
            h.cut(at, n, len);
            live.push((at, len));
            check(&h);
        }
        for i in [1, 3, 0, 2, 6, 4, 5] {
            let (at, len) = live[i];
            h.give_back(at, len);
            check(&h);
        }
        assert_eq!(h.first_fit(HEAP), Some((0, HEAP)));
    }

    #[test]
    fn card_prefill_switch_is_default_on() {
        assert!(parse_card_prefill(None));
        assert!(parse_card_prefill(Some("1")));
        for off in ["0", " 0 ", "off", "OFF", "false", "no"] {
            assert!(!parse_card_prefill(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn card_prefill_needs_two_gib_past_the_heap_under_the_target() {
        use crate::cardmem::Figures;
        const GIB: u64 = 1 << 30;
        let heap = HEAP;
        // A 16 GB card (RTX 4080) at 9 GiB used: plenty of room.
        let roomy = Figures { budget: 15 * GIB, system: 15 * GIB, used: 9 * GIB };
        assert!(card_prefill_room(Some(roomy), heap, false));
        // Exactly at the edge: the target less the heap leaves 2 GiB, not more.
        let edge = Figures { used: roomy.target() - CARD_PREFILL_HEADROOM - heap, ..roomy };
        assert!(!card_prefill_room(Some(edge), heap, false));
        assert!(card_prefill_room(Some(Figures { used: edge.used - 1, ..edge }), heap, false));
        // Near or past the target or budget: never.
        for used in [roomy.target() - GIB, roomy.target(), roomy.budget, roomy.budget + GIB] {
            assert!(!card_prefill_room(Some(Figures { used, ..roomy }), heap, false), "{used}");
        }
        // No figures, no budget, or a card that shares its alias pool: never.
        assert!(!card_prefill_room(None, heap, false));
        assert!(!card_prefill_room(Some(Figures { budget: 0, ..roomy }), heap, false));
        assert!(!card_prefill_room(Some(roomy), heap, true));
    }

    #[test]
    fn a_nearly_full_card_gets_a_small_heap_ahead_and_a_short_one_none() {
        use crate::cardmem::Figures;
        const GIB: u64 = 1 << 30;
        let roomy = Figures { budget: 15 * GIB, system: 15 * GIB, used: 9 * GIB };
        let size = |used| card_prefill_size(Some(Figures { used, ..roomy }), HEAP, false, false);
        assert_eq!(size(roomy.used), Some(HEAP));
        // What a session with neural rendering leaves: 400 to 800 MiB.
        for left in [400 << 20, 800 << 20, CARD_PREFILL_HEADROOM + HEAP] {
            assert_eq!(size(roomy.target() - left), Some(SMALL_CARD_HEAP), "{left}");
        }
        let least = CARD_PREFILL_SMALL_HEADROOM + SMALL_CARD_HEAP;
        assert_eq!(size(roomy.target() - least - 1), Some(SMALL_CARD_HEAP));
        for used in [roomy.target() - least, roomy.target(), roomy.budget + GIB] {
            assert_eq!(size(used), None, "{used}");
        }
        // Thinned textures or a spill being undone: made, it was released at once, every second.
        assert_eq!(card_prefill_size(Some(roomy), HEAP, false, true), None);
        // A card that shares its alias pool, and no figures: as without.
        let near = Figures { used: roomy.target() - GIB, ..roomy };
        assert_eq!(card_prefill_size(Some(near), HEAP, true, false), None);
        assert_eq!(card_prefill_size(Some(Figures { budget: 0, ..near }), HEAP, false, false), None);
        assert_eq!(card_prefill_size(None, HEAP, false, false), None);
        // It fits the largest buffer placed, and is enough until that is taken.
        let made = [card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP)])];
        assert!(fullest_fit(&made, MOST).is_some());
        assert!(!card_needs_room(Growth::Ready, &made, SMALL_CARD_HEAP));
    }

    #[test]
    fn card_prefill_only_when_the_pool_runs_low() {
        let heap = HEAP;
        // An empty spare: room enough.
        let spare = [card_heap(heap, &[(0, heap)])];
        assert!(!card_needs_room(Growth::Ready, &spare, heap));
        // Two heaps with half a heap free each, in pieces that fit MOST.
        let halves = [card_heap(heap, &[(0, heap / 2)]), card_heap(heap, &[(heap / 2, heap / 2)])];
        assert!(!card_needs_room(Growth::Ready, &halves, heap));
        // Under a heap free in all.
        let low = [card_heap(heap, &[(0, heap / 2)]), card_heap(heap, &[(0, MOST)]), None];
        assert!(card_needs_room(Growth::Ready, &low, heap));
        // A heap's worth free, but no piece fits the largest buffer.
        let pieces: Vec<(u64, u64)> = (0..heap / MOST * 2).map(|i| (i * MOST, MOST / 2)).collect();
        let scattered = [card_heap(heap, &pieces), card_heap(heap, &pieces)];
        assert!(card_needs_room(Growth::Ready, &scattered, heap));
        // No heaps at all, or a pool that cannot grow now.
        assert!(card_needs_room(Growth::Ready, &[] as &[Option<Heap<()>>], heap));
        assert!(!card_needs_room(Growth::RetryAfter(5), &low, heap));
        assert!(!card_needs_room(Growth::Unsupported, &low, heap));
    }

    #[test]
    fn deferred_release_charges_batches_through_destruction_and_never_exceeds_256_mib() {
        let pending = AtomicU64::new(0);
        let reserve = |bytes| reserve_release(&pending, bytes, false, None);
        let in_driver = reserve(HEAP).unwrap();
        let queued = reserve(4 * SMALL_CARD_HEAP).unwrap();
        assert_eq!(pending.load(Ordering::Relaxed), 256 << 20);
        assert!(reserve(FIXED_TILE_HEAP).is_none());
        assert!(reserve(u64::MAX).is_none());
        drop(in_driver);
        assert_eq!(pending.load(Ordering::Relaxed), HEAP);
        drop(queued);
        assert!(reserve(3 * HEAP).is_none());
        assert_eq!(pending.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn oversized_independent_backing_requires_an_idle_reaper() {
        let pending = AtomicU64::new(0);
        let small = reserve_bytes(&pending, 1, true).unwrap();
        assert!(reserve_bytes(&pending, MAX_DEFERRED_BYTES + 1, true).is_none());
        drop(small);
        let large = reserve_bytes(&pending, MAX_DEFERRED_BYTES + 1, true).unwrap();
        assert!(reserve_bytes(&pending, 1, true).is_none());
        drop(large);
        assert_eq!(pending.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn deferred_release_bypasses_video_memory_pressure_but_not_low_ram() {
        use crate::cardmem::Figures;
        let pending = AtomicU64::new(0);
        let f = Figures { budget: 8 << 30, system: 12 << 30, used: 0 };
        let reserve = |short, used| reserve_release(&pending, HEAP, short, Some(Figures { used, ..f }));
        assert!(reserve(false, f.target() - 1).is_some());
        for used in [f.target(), f.budget, f.budget + 1] {
            assert!(reserve(false, used).is_none());
        }
        assert!(reserve(true, 0).is_none());
        assert_eq!(pending.load(Ordering::Relaxed), 0);
        // The shared memory's figures decide, whatever the RAM says.
        assert!(shared_short(Some([0, 0, 100, 76])));
        assert!(!shared_short(Some([0, 0, 100, 75])));
        assert!(!shared_short(Some([0, 0, 0, 76])));
        assert!(!shared_short(None));
        assert!(defers(true, false));
        assert!(!defers(true, true) && !defers(false, false) && !defers(false, true));
    }

    #[test]
    fn heap_names_distinguish_kinds_and_reused_slots() {
        let mut generations = std::collections::HashSet::new();
        for (kind, label, size) in [
            (Kind::Card, "Card", HEAP),
            (Kind::Upload, "Upload", HEAP),
            (Kind::ReadBack, "ReadBack", HEAP),
            (Kind::Shared, "Shared", HEAP),
            (Kind::CardTilesFixed, "CardTilesFixed", FIXED_TILE_HEAP),
            (Kind::CardGeometryTiles, "CardGeometryTiles", geometry_heap_size(crate::pieces::CHUNK_TIGHT, true)),
            (Kind::CardMapped, "CardMapped", MAPPED_HEAP),
            (Kind::CardObjects, "CardObjects", OBJECTS_HEAP),
            (Kind::Card, "Card", HEAP), // A replacement in the same slot.
        ] {
            let name = heap_name(kind, size);
            let (prefix, rest) = name.split_once(" gen=").unwrap();
            assert_eq!(prefix, format!("placed buffer heap {label}"));
            let (generation, bytes) = rest.split_once(" bytes=").unwrap();
            assert_eq!(bytes.parse::<u64>().unwrap(), size);
            assert!(generations.insert(generation.parse::<u64>().unwrap()));
        }
    }

    #[test]
    fn upload_growth_does_not_gate_other_heap_kinds_or_uncoordinated_requests() {
        let result = take_or_grow(Kind::Upload, true, || None, || {
            // Simulate a driver callback while the upload heap is being created.
            assert_eq!(take_or_grow(Kind::Upload, true, || None, || Some(0)), None);
            assert_eq!(take_or_grow(Kind::Upload, false, || None, || Some(1)), Some(1));
            for kind in ALL_KINDS.into_iter().filter(|&kind| kind != Kind::Upload) {
                assert_eq!(take_or_grow(kind, true, || None, || Some(2)), Some(2));
            }
            Some(3)
        });
        assert_eq!(result, Some(3));
    }

    #[test]
    fn transient_memory_pressure_does_not_disable_a_pool_for_the_session() {
        let oom = Some(HRESULT(crate::object::E_OUTOFMEMORY));
        let cooling = Growth::Ready.failed(oom, 100);
        assert!(!cooling.allowed(1099));
        assert!(cooling.allowed(1100));
        let unsupported = cooling.failed(None, 1100);
        assert!(!unsupported.allowed(u64::MAX));
        assert_eq!(unsupported.failed(oom, 1200), Growth::Unsupported);
    }

    #[test]
    fn upload_bursts_hold_spares_only_while_useful() {
        assert_eq!(UPLOAD_LIMIT, 2);
        assert!(!trim_upload(2, Some(20), UPLOAD_IDLE_MS + 19, UPLOAD_LIMIT, false));
        assert!(trim_upload(2, Some(20), UPLOAD_IDLE_MS + 20, UPLOAD_LIMIT, false));
        assert!(!trim_upload(2, Some(20), UPLOAD_IDLE_MS + 20, UPLOAD_LIMIT, true));
        assert!(!trim_upload(1, Some(20), UPLOAD_IDLE_MS + 20, UPLOAD_LIMIT, true));
        assert!(trim_upload(1, Some(20), 20, 0, true));
        assert!(trim_upload(2, Some(20), 20, 1, false));
        assert!(!trim_upload(2, Some(20), 20, 1, true));
        assert!(trim_upload(1, Some(20), UPLOAD_IDLE_MS + 20, 1, true));
        assert_eq!(retire_on_return(1, 4, [2].into_iter()), Some(2));
        assert_eq!(retire_on_return(UPLOAD_LIMIT, 2, 0..2), Some(2));
        assert_eq!(retire_on_return(UPLOAD_LIMIT, 1, 0..1), None);
    }

    #[test]
    fn repeated_upload_bursts_reuse_one_spare_unless_ram_is_critical() {
        let gib = 1 << 30;
        let allocations = |sample| {
            let ram = ram_pressure(false, Some(sample));
            let limit = upload_spares(ram, Some(sample), None, UPLOAD_LIMIT);
            let mut made = 0;
            let mut spare = None;
            for burst in 0..20 {
                let now = burst * 1000;
                let heap = take_or_grow(Kind::Upload, false, || spare.map(Some), || {
                    made += 1;
                    Some(made)
                }).unwrap();
                // Each burst returns its last piece, then crosses a sweep
                // before the next allocation. No two bursts overlap.
                spare = retire_on_return(limit, heap, std::iter::empty()).is_none().then_some(heap);
                if spare.is_some() && trim_upload(1, Some(now), now + 999, limit, true) {
                    spare = None;
                }
            }
            made
        };
        const { assert!(UPLOAD_KEPT > UPLOAD_AMPLE && UPLOAD_EARLY <= UPLOAD_KEPT) };
        for (free, expected) in [(gib, 1), (gib - 1, 20)] {
            assert_eq!(allocations((free, 8 * gib)), expected);
            assert_eq!(allocations((8 * gib, free)), expected);
        }
    }

    #[test]
    fn ram_pressure_requires_both_headrooms_to_recover() {
        let gib = 1 << 30;
        for sample in [(gib, 8 * gib), (8 * gib, gib)] {
            assert!(ram_pressure(false, Some(sample)));
        }
        assert!(!ram_pressure(false, Some((2 * gib, 2 * gib))));
        assert!(ram_pressure(true, Some((3 * gib, 3 * gib - 1))));
        assert!(!ram_pressure(true, Some((3 * gib, 3 * gib))));
        for previous in [true, false] {
            assert_eq!(ram_pressure(previous, None), previous);
        }
        assert_eq!(upload_spares(true, None, None, 0), 0);
        assert_eq!(upload_spares(true, None, None, 1), 1);
        assert_eq!(upload_spares(false, None, Some([0, 0, 100, 76]), 1), 0);
        assert_eq!(upload_spares(false, None, Some([0, 0, 100, 75]), 1), UPLOAD_LIMIT);
        assert_eq!(upload_spares(false, None, Some([0, 0, 0, 76]), 1), UPLOAD_LIMIT);
    }

    #[test]
    fn physical_pressure_onset_retrims_the_driver_cache() {
        let gib = 1 << 30;
        assert!(retrims_on_pressure(false, true, Some((8 * gib, gib))));
        assert!(retrims_on_pressure(false, true, Some((gib, gib))));
        // Commit-only pressure, staying under pressure, or no sample: no pass.
        assert!(!retrims_on_pressure(false, true, Some((gib, 8 * gib))));
        assert!(!retrims_on_pressure(true, true, Some((8 * gib, gib))));
        assert!(!retrims_on_pressure(false, false, Some((8 * gib, gib))));
        assert!(!retrims_on_pressure(false, true, None));
    }

    #[test]
    fn ample_systems_keep_more_upload_spares_for_mip_bursts() {
        let gib = 1 << 30;
        let roomy = Some([16 * gib, 10 * gib, 32 * gib, 2 * gib]);
        assert_eq!(upload_spares(false, Some((16 * gib, 8 * gib)), roomy, UPLOAD_LIMIT), UPLOAD_AMPLE);
        assert!(UPLOAD_AMPLE > UPLOAD_LIMIT);
        // Short of RAM headroom, or a busy shared or card budget: the base reserve.
        assert_eq!(upload_spares(false, Some((16 * gib, 8 * gib - 1)), roomy, UPLOAD_LIMIT), UPLOAD_LIMIT);
        assert_eq!(upload_spares(false, None, roomy, UPLOAD_LIMIT), UPLOAD_LIMIT);
        let shared_busy = Some([16 * gib, 10 * gib, 32 * gib, 16 * gib + 1]);
        assert_eq!(upload_spares(false, Some((16 * gib, 16 * gib)), shared_busy, UPLOAD_LIMIT), UPLOAD_LIMIT);
        let card_full = Some([16 * gib, 15 * gib, 32 * gib, 2 * gib]);
        assert_eq!(upload_spares(false, Some((16 * gib, 8 * gib)), card_full, UPLOAD_LIMIT), UPLOAD_LIMIT);
        assert_eq!(upload_spares(false, Some((16 * gib, 16 * gib)), None, UPLOAD_LIMIT), UPLOAD_LIMIT);
        // More RAM to spare: the heaps made stay, however full the card is.
        let much = Some((12 * gib, 12 * gib));
        for video in [roomy, card_full] {
            assert_eq!(upload_spares(false, much, video, UPLOAD_LIMIT), UPLOAD_KEPT);
        }
        assert_eq!(upload_spares(false, much, shared_busy, UPLOAD_LIMIT), UPLOAD_LIMIT);
        assert_eq!(upload_spares(false, much, None, UPLOAD_LIMIT), UPLOAD_LIMIT);
        assert_eq!(upload_spares(true, much, roomy, UPLOAD_LIMIT), 1);
        assert!(!trim_upload(UPLOAD_KEPT, Some(0), u64::MAX, UPLOAD_KEPT, false));
        assert!(trim_upload(UPLOAD_KEPT, Some(0), u64::MAX, UPLOAD_AMPLE, false));
        assert_eq!(retire_on_return(UPLOAD_KEPT, 9, 0..UPLOAD_KEPT), Some(9));
        assert_eq!(retire_on_return(UPLOAD_KEPT, 9, 0..UPLOAD_KEPT - 1), None);
        // An ample reserve is not pressure, and keeps up to its count.
        assert_eq!(retire_on_return(UPLOAD_AMPLE, 9, 0..UPLOAD_AMPLE - 1), None);
        assert_eq!(retire_on_return(UPLOAD_AMPLE, 9, 0..UPLOAD_AMPLE), Some(9));
    }

    #[test]
    fn only_over_budget_cards_use_the_short_spare_timeout() {
        use crate::cardmem::Figures;
        for (budget, tight) in [(7_u64 << 30, true), (16 << 30, false)] {
            let f = Figures { budget, system: budget, used: 0 };
            let normal = Some(if tight { CardTrim::Pressure(SPARE_IDLE_MS) } else { CardTrim::Surplus });
            let policy = |used| card_trim(Figures { used, ..f }, tight, false, 0);
            assert_eq!(policy(f.target() - 1), (!tight).then_some(CardTrim::Surplus));
            assert_eq!(policy(f.target()), normal);
            assert_eq!(policy(budget), normal);
            assert_eq!(policy(budget + 1), Some(CardTrim::Pressure(OVER_BUDGET_IDLE_MS)));
            assert_eq!(card_trim(Figures { budget: 0, system: 0, used: 1 }, tight, false, 0), None);
        }
    }

    #[test]
    fn twelve_gib_or_pressure_trims_the_last_cold_card_spare() {
        use crate::cardmem::Figures;
        for budget in [12_u64 << 30, 16 << 30] {
            let f = Figures { budget, system: budget, used: 0 };
            let trim = |used, level| card_trim(Figures { used, ..f }, false, false, level);
            let cold = Some(CardTrim::Pressure(SPARE_IDLE_MS));
            assert_eq!(trim(0, 0), Some(CardTrim::Surplus));
            assert_eq!(trim(0, 1), cold);
            assert_eq!(trim(f.target(), 0), if budget == 12 << 30 { cold } else { Some(CardTrim::Surplus) });
        }
    }

    #[test]
    fn a_spill_recovery_returns_the_last_empty_spare_after_one_sweep() {
        use crate::cardmem::Figures;
        // Back out of the garage: under the target, but the card recovers.
        for (budget, tight) in [(7_u64 << 30, true), (16 << 30, false)] {
            let f = Figures { budget, system: budget, used: 0 };
            for used in [0, f.target() - 1, f.target(), budget] {
                let trim = card_trim(Figures { used, ..f }, tight, true, 0);
                assert_eq!(trim, Some(CardTrim::Pressure(OVER_BUDGET_IDLE_MS)), "{used}");
            }
            // No usable budget: nothing to recover toward.
            assert_eq!(card_trim(Figures { budget: 0, system: 0, used: 1 }, tight, true, 0), None);
        }
        // The pressure sweep keeps no spare (`keep` 0): the last empty heap
        // goes one sweep after it emptied; a heap with a live piece stays.
        let mut heaps = [card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP)]), card_heap(SMALL_CARD_HEAP, &[(0, MOST / 2)])];
        heaps[0].as_mut().unwrap().empty_since = Some(1_000);
        let at = 1_000 + OVER_BUDGET_IDLE_MS;
        assert!(take_cold_spare(&mut heaps, Growth::Ready, at - 1, OVER_BUDGET_IDLE_MS, 0).is_none());
        let back = take_cold_spare(&mut heaps, Growth::Ready, at, OVER_BUDGET_IDLE_MS, 0).expect("the spare goes");
        assert_eq!(back.size, SMALL_CARD_HEAP);
        assert!(heaps[0].is_none() && heaps[1].is_some());
        assert!(take_cold_spare(&mut heaps, Growth::Ready, at * 10, OVER_BUDGET_IDLE_MS, 0).is_none());
        // Small card heaps are what lets them empty (VODKA v0.7.7 `7132b81`).
        assert_eq!(SMALL_CARD_HEAP, 32 << 20);
        assert_eq!(geometry_heap_size(crate::pieces::CHUNK_TIGHT, true), 8 << 20);
    }

    #[test]
    fn surplus_card_sweep_preserves_one_warm_heap_and_live_pieces() {
        let mut heaps = [card_heap(HEAP, &[(0, HEAP)]), None, card_heap(HEAP, &[(0, HEAP)]), card_heap(HEAP, &[(0, MOST)])];
        heaps[0].as_mut().unwrap().empty_since = Some(200);
        heaps[2].as_mut().unwrap().empty_since = Some(100);
        assert!(take_cold_spare(&mut heaps, Growth::Ready, 12_099, SURPLUS_IDLE_MS, 1).is_none());
        assert!(take_cold_spare(&mut heaps, Growth::Ready, 12_100, SURPLUS_IDLE_MS, 1).is_some());
        assert!(heaps[2].is_none());
        assert!(take_cold_spare(&mut heaps, Growth::Ready, 30_000, SURPLUS_IDLE_MS, 1).is_none());
        assert!(heaps[0].is_some());
        assert!(take_cold_spare(&mut heaps, Growth::Ready, 30_000, OVER_BUDGET_IDLE_MS, 0).is_some());
        assert_eq!(heaps[3].as_ref().unwrap().free_bytes, MOST);
    }

    #[test]
    fn small_card_heaps_are_for_large_cards_and_give_way_to_the_size_asked_for() {
        for dedicated in [0, 6 << 30, SMALL_CARD, 12 << 30, (12 << 30) + 1, 16 << 30, 24 << 30] {
            let automatic = heap_size_for(dedicated);
            assert_eq!(card_fit_with(true, None, automatic), dedicated == 0 || dedicated > 12 << 30, "{dedicated}");
            assert!(!card_fit_with(false, None, automatic));
            assert!(!card_fit_with(true, Some(SMALL_CARD_HEAP), automatic));
        }
        // The largest buffer placed fits one, and four are as much as one was.
        const { assert!(SMALL_CARD_HEAP >= MOST && CARD_KEPT_MOST as u64 * SMALL_CARD_HEAP == HEAP) };
    }

    #[test]
    fn small_card_heaps_that_stay_are_as_many_as_would_be_made_ahead() {
        let empty = |n: usize| (0..n).map(|_| card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP)])).collect::<Vec<_>>();
        let short = |n, ready| card_needs_room(Growth::Ready, &empty(n), ready);
        // Making them ahead ends, and the sweep leaves nothing to be made again.
        assert!(short(CARD_KEPT_MOST - 1, HEAP) && !short(CARD_KEPT_MOST, HEAP));
        assert!(short(0, SMALL_CARD_HEAP) && !short(1, SMALL_CARD_HEAP));
        assert_eq!(card_kept(true), CARD_KEPT_MOST);
        assert!((1..=CARD_KEPT_MOST).contains(&card_kept(false)));
        // One emptied beside that many goes at once, swept or not.
        assert_eq!(spares_kept(Kind::Card), if card_fit() { CARD_KEPT_MOST } else { 1 });
        // One a sweep, behind a minute with nothing in it.
        let mut heaps = empty(4);
        heaps.push(card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP - STEP)]));
        for (i, h) in heaps[..4].iter_mut().flatten().enumerate() {
            h.empty_since = Some(1 + i as u64);
        }
        let mut sweep = |now| take_cold_spare(&mut heaps, Growth::Ready, now, CARD_IDLE_MS, 2).map(|h| h.empty_since);
        assert_eq!(sweep(CARD_IDLE_MS), None);
        assert_eq!(sweep(CARD_IDLE_MS + 9), Some(Some(1)));
        assert_eq!(sweep(CARD_IDLE_MS + 9), Some(Some(2)));
        assert_eq!(sweep(u64::MAX), None);
    }

    #[test]
    fn a_card_heap_made_again_leaves_one_more_to_stay_and_no_more_than_a_large_one() {
        assert_eq!(kept_after(2, 0, 5), 2, "none was let go of yet");
        assert_eq!(kept_after(2, 1_000, 1_000), 3);
        assert_eq!(kept_after(2, 1_000, 999 + CARD_AGAIN_MS), 3);
        assert_eq!(kept_after(2, 1_000, 1_000 + CARD_AGAIN_MS), 2, "long ago");
        assert_eq!(kept_after(CARD_KEPT_MOST, 1_000, 1_001), CARD_KEPT_MOST);
        // Buffers that come and go by three heaps every other minute: made
        // again until that many stay, and never after that.
        let (mut kept, mut held, mut let_go, mut made) = (2, 4_usize, 0, 0);
        for minute in 1..60_u64 {
            let wanted = if minute % 2 == 0 { 4 } else { 1 };
            while held < wanted {
                held += 1;
                made += 1;
                kept = kept_after(kept, std::mem::take(&mut let_go), minute * 60_000);
            }
            if held > wanted + kept {
                held = wanted + kept;
                let_go = minute * 60_000;
            }
        }
        assert_eq!((kept, made), (3, 1));
        // A load makes several in a row: one more stays, not one for each.
        CARD_KEPT.store(2, Ordering::Relaxed);
        CARD_LET_GO.store(crate::host::now_ms().max(1), Ordering::Relaxed);
        for _ in 0..3 {
            card_heap_made();
            assert_eq!(CARD_KEPT.load(Ordering::Relaxed), 3);
        }
        CARD_KEPT.store(2, Ordering::Relaxed);
    }

    #[test]
    fn trim_requires_a_continuously_empty_spare_and_a_pool_that_can_grow() {
        for kind in ALL_KINDS {
            assert_eq!(CARD_KINDS.contains(&kind), kind.on_card());
        }
        for idle in [SPARE_IDLE_MS, OVER_BUDGET_IDLE_MS] {
            let cold = 1_000 + idle;
            let trim = |growth, empty, since, now| trim_card_spare(growth, empty, since, now, idle);
            assert!(!trim(Growth::Ready, true, None, 20_000));
            assert!(!trim(Growth::Ready, true, Some(1_000), 999));
            assert!(!trim(Growth::Ready, true, Some(1_000), cold - 1));
            assert!(trim(Growth::Ready, true, Some(1_000), cold));
            assert!(!trim(Growth::Ready, false, Some(1_000), cold));
            assert!(!trim(Growth::Ready, true, Some(cold), cold));
            assert!(!trim(Growth::Unsupported, true, Some(1_000), cold));
            assert!(!trim(Growth::RetryAfter(cold + 1), true, Some(1_000), cold));
            assert!(trim(Growth::RetryAfter(cold), true, Some(1_000), cold));
        }
    }

    #[test]
    fn the_pcs_heaps_are_not_zeroed_and_an_unknown_flag_is_left_out() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        for kind in CARD_KINDS {
            assert_eq!(unzeroed(kind), D3D12_HEAP_FLAG_NONE);
        }
        for kind in [Kind::Upload, Kind::ReadBack, Kind::Shared] {
            assert_eq!(unzeroed(kind), D3D12_HEAP_FLAG_CREATE_NOT_ZEROED);
        }
        // SAFETY: plain DXGI and D3D12 calls on WARP, with pointers to live locals.
        let device = unsafe {
            let Ok(adapter) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) else {
                return eprintln!("no WARP adapter: skipped");
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                return eprintln!("no WARP device: skipped");
            }
            device.expect("device")
        };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: STEP,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let unknown = D3D12_HEAP_FLAGS(1 << 30);
        for extra in [D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, unknown] {
            let heap = create_heap(&device, desc, extra).expect("a heap");
            // SAFETY: a plain question to a live heap.
            let got = unsafe { heap.GetDesc() };
            assert_eq!((got.SizeInBytes, got.Flags & unknown), (STEP, D3D12_HEAP_FLAG_NONE));
            assert_eq!(got.Flags & desc.Flags, desc.Flags);
        }
        // What is wrong for another reason stays an error.
        let nothing = D3D12_HEAP_DESC { SizeInBytes: 0, ..desc };
        assert!(create_heap(&device, nothing, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED).is_err());
    }

    #[test]
    fn fixed_chunks_have_small_card_heaps_of_their_own() {
        assert!(Kind::CardTilesFixed.on_card() && Kind::Card.on_card());
        assert!(!Kind::Upload.on_card() && !Kind::ReadBack.on_card() && !Kind::Shared.on_card());
        assert!(matches!(Kind::CardTilesFixed.place(), crate::hostmem::Place::Card));
        assert_eq!(heap_size_of(Kind::CardTilesFixed), FIXED_TILE_HEAP);
        assert_eq!(selected_heap_size(Kind::Card, heap_size, None), heap_size());
        assert!(matches!(heap_size(), HEAP | MEDIUM_CARD_HEAP | SMALL_CARD_HEAP));
        // The fixed chunks (a structure's 64 KiB tile, the positions' pool's 1 MiB) fit,
        // several of the largest to a heap.
        assert!(FIXED_TILE_HEAP < HEAP && FIXED_TILE_HEAP.is_multiple_of(STEP));
        assert!(FIXED_TILE_HEAP >= 4 * (1 << 20));
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 1 << 20), Kind::CardTilesFixed);
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 64 << 10), Kind::CardTilesFixed);
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 8 << 20), Kind::Card);
        assert_eq!(fixed_kind(Kind::Upload, crate::hostmem::Pool::RayTracing, 1 << 20), Kind::Upload);
    }

    #[test]
    fn geometry_tiles_use_dedicated_fixed_heap_kind() {
        use crate::hostmem::Pool::Geometry;
        use crate::pieces::{CHUNK_NORMAL, CHUNK_TIGHT};

        assert_eq!(geometry_heap_size(CHUNK_TIGHT, true), 8 << 20);
        assert_eq!(geometry_heap_size(CHUNK_NORMAL, false), 32 << 20);
        for chunk in [1 << 20, CHUNK_TIGHT, CHUNK_NORMAL] {
            let kind = fixed_kind_with(Kind::Card, Geometry, chunk, || chunk);
            assert_eq!(kind, Kind::CardGeometryTiles);
            assert!(CARD_KINDS.contains(&kind));
            assert!(matches!(kind.place(), crate::hostmem::Place::Card));
            for (tight, count) in [(true, 4), (false, 8)] {
                // Neither the general card override nor adapter sizing should
                // replace the latched geometry budget and chunk size.
                let size = selected_heap_size_with(kind, || unreachable!(), Some(HEAP), || (chunk, tight));
                assert_eq!(size, count * chunk);
                assert!(size <= MOST && size.is_multiple_of(STEP));
            }
            assert_eq!(fixed_kind_with(Kind::Upload, Geometry, chunk, || chunk), Kind::Upload);
            for size in [chunk - STEP, chunk + STEP] {
                assert_eq!(fixed_kind_with(Kind::Card, Geometry, size, || chunk), Kind::Card);
            }
        }
    }

    #[test]
    fn heaps_the_cpu_maps_hold_a_burst_of_chunks_and_are_made_while_the_card_has_room() {
        use crate::cardmem::Figures;
        assert!(Kind::CardMapped.on_card());
        assert_eq!(selected_heap_size_with(Kind::CardMapped, || unreachable!(), Some(HEAP), || unreachable!()), MAPPED_HEAP);
        let (at, chunk, ahead) = tile_chunk(Kind::CardMapped).unwrap();
        assert!(at < TILES_ASKED.len());
        assert!(MAPPED_HEAP.is_multiple_of(chunk) && chunk.is_multiple_of(STEP));
        // Every recording thread's next chunk, in no more heaps than one
        // round makes.
        let heaps = chunk * ahead / MAPPED_HEAP;
        assert!((1..=ahead).contains(&heaps));
        let whole = |n: u64| (0..n).map(|_| card_heap(MAPPED_HEAP, &[(0, MAPPED_HEAP)])).collect::<Vec<_>>();
        assert!(!tiles_short(Growth::Ready, &whole(heaps), chunk, ahead));
        assert!(tiles_short(Growth::Ready, &whole(heaps - 1), chunk, ahead));
        let mut begun = whole(heaps - 1);
        begun.push(card_heap(MAPPED_HEAP, &[(STEP, MAPPED_HEAP - STEP)]));
        assert!(tiles_short(Growth::Ready, &begun, chunk, ahead));
        begun.extend(whole(1));
        assert!(!tiles_short(Growth::Ready, &begun, chunk, ahead));
        // The target is kept with the heap made, and a short card gets none.
        let f = Figures { budget: 15 << 30, system: 15 << 30, used: 0 };
        let room = |used, held| mapped_room(Some(Figures { used, ..f }), MAPPED_HEAP, held);
        assert!(room(f.target() - MAPPED_HEAP, false));
        assert!(!room(f.target() - MAPPED_HEAP, true));
        assert!(!room(f.target() - MAPPED_HEAP + 1, false));
        assert!(!room(f.budget, false));
        assert!(!mapped_room(Some(Figures { budget: 0, ..f }), MAPPED_HEAP, false));
        assert!(!mapped_room(None, MAPPED_HEAP, false));
    }

    #[test]
    fn copies_of_objects_lie_apart_from_the_chunks_of_lists() {
        let (chunks, _, _) = tile_chunk(Kind::CardMapped).unwrap();
        let (at, chunk, ahead) = tile_chunk(Kind::CardObjects).unwrap();
        assert!(at < TILES_ASKED.len() && at != chunks);
        assert_eq!(selected_heap_size_with(Kind::CardObjects, || unreachable!(), Some(HEAP), || unreachable!()), OBJECTS_HEAP);
        assert!(chunk.is_multiple_of(STEP) && OBJECTS_HEAP.is_multiple_of(chunk));
        // The heaps made ahead are room enough until a piece is taken.
        let left = |free| card_heap(OBJECTS_HEAP, &[(OBJECTS_HEAP - free, free)]);
        assert_eq!(chunk * ahead, 2 * OBJECTS_HEAP);
        assert!(!tiles_short(Growth::Ready, &[left(OBJECTS_HEAP), left(OBJECTS_HEAP)], chunk, ahead));
        assert!(tiles_short(Growth::Ready, &[left(OBJECTS_HEAP), left(OBJECTS_HEAP - STEP)], chunk, ahead));
        // These two and no other kind are never made by the thread that finds
        // no room, and take a piece back once no submission can read it.
        let mapped: Vec<_> = ALL_KINDS.into_iter().filter(|k| k.mapped()).collect();
        assert_eq!(mapped, [Kind::CardMapped, Kind::CardObjects]);
        assert!(mapped.iter().all(|k| k.on_card()));
    }

    #[test]
    #[ignore = "requires a D3D12 adapter with GPU_UPLOAD support and a fresh process for the global heap pool"]
    fn the_card_reads_what_the_cpu_wrote_in_a_mapped_piece() {
        let host = crate::host::host().expect("D3D12 host");
        assert!(host.card_mapped_supported() && card_mapped_on());
        let piece = || host.card_mapped_piece(crate::hostmem::Pool::Bind, MAPPED_CHUNK, false);
        // No heap stands yet: the taker goes its own way, and one is asked for.
        assert!(piece().is_none());
        let asked = std::time::Instant::now();
        let (buffer, data) = loop {
            if let Some(made) = piece() {
                break made;
            }
            assert!(asked.elapsed().as_secs() < 10, "no heap was made ahead");
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        let mut properties = D3D12_HEAP_PROPERTIES::default();
        // SAFETY: a live buffer.
        unsafe { buffer.GetHeapProperties(Some(&mut properties), None) }.expect("the heap's type");
        assert_eq!(properties.Type, D3D12_HEAP_TYPE_GPU_UPLOAD);
        // SAFETY: the buffer's own mapped bytes, which nothing reads yet.
        unsafe { data.write_bytes(0xa5, MAPPED_CHUNK as usize) };
        let out = host.read_back_buffer(crate::hostmem::Pool::ReadBack, MAPPED_CHUNK).expect("read-back buffer");
        let list = host.new_list().expect("open list");
        // SAFETY: an open list and live buffers.
        unsafe { list.list.CopyBufferRegion(&out, 0, &buffer, 0, MAPPED_CHUNK) };
        list.note_gpu_work();
        list.close();
        host.execute(&[&list]);
        let mut read = std::ptr::null_mut();
        // SAFETY: the read-back buffer holds the whole chunk after the submission.
        unsafe {
            out.Map(0, None, Some(&mut read)).expect("read-back mapping");
            assert!(std::slice::from_raw_parts(read.cast::<u8>(), MAPPED_CHUNK as usize).iter().all(|&b| b == 0xa5));
            out.Unmap(0, None);
        }
    }

    #[test]
    fn a_ray_tracing_slab_goes_to_a_fixed_heap() {
        for small in [false, true] {
            assert_eq!(slab_kind(4 << 20, false, true, small), Some(Kind::CardTilesFixed));
            assert_eq!(slab_kind(4 << 20, false, false, small), Some(Kind::Card));
        }
    }

    #[test]
    fn a_slab_of_its_own_is_committed_on_a_small_card_only() {
        for size in [(2 << 20) + 256, 4 << 20, 9 << 20] {
            assert_eq!(slab_kind(size, true, true, true), None);
            assert_eq!(slab_kind(size, true, true, false), Some(Kind::Card));
            assert_eq!(slab_kind(size, true, false, true), Some(Kind::Card));
        }
    }

    #[test]
    fn other_pools_and_sizes_are_unchanged() {
        for size in [1 << 20, FIXED_TILE_HEAP - 256, FIXED_TILE_HEAP + 256] {
            assert_eq!(slab_kind(size, false, true, false), Some(Kind::Card));
        }
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::Copies, FIXED_TILE_HEAP), Kind::Card);
    }

    #[test]
    fn buffer_heap_override_preserves_placement_and_other_pools() {
        for (dedicated, system) in [(0, HEAP), (8 << 30, 64 << 20), (12 << 30, HEAP)] {
            let automatic = heap_size_for(dedicated);
            for (raw, mb) in [(" 32 ", 32), ("64", 64), ("128", 128)] {
                let card = card_heap_override(raw);
                assert_eq!(card, Some(mb << 20));
                let size = selected_heap_size(Kind::Card, || panic!("no adapter query needed"), card);
                assert_eq!(size, mb << 20);
                assert!(size >= MOST && size.is_multiple_of(STEP));
                assert_eq!(selected_heap_size(Kind::CardTilesFixed, || unreachable!(), card), FIXED_TILE_HEAP);
                for kind in [Kind::Upload, Kind::ReadBack] {
                    assert_eq!(selected_heap_size(kind, || automatic, card), system);
                }
                assert_eq!(selected_heap_size(Kind::Shared, || automatic, card), SHARED_HEAP);
            }
        }
        assert_eq!(card_heap_override("32"), Some(MOST));
    }

    #[test]
    #[ignore = "requires a D3D12 device and a fresh process for the global heap pool"]
    fn card_heap_places_largest_buffer_and_reuses_its_space() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: create the default device with a live output slot.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12 device");
        let device = device.expect("device");
        let place = |bytes| {
            buffer(
                &device, Kind::Card, crate::hostmem::Pool::Geometry, bytes,
                D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE,
            )
        };
        let snapshot = || {
            let card = pool(Kind::Card);
            let mut heaps = card.heaps.iter().flatten();
            let h = heaps.next().expect("one card heap");
            assert!(heaps.next().is_none());
            (h.heap.clone(), h.size, h.free_bytes, h.free.clone())
        };
        let size = heap_size_of(Kind::Card);
        eprintln!("card heap {} MiB, placement {} MiB", size >> 20, MOST >> 20);
        assert!(place(MOST + 1).is_none());
        let first = place(MOST).expect("largest placed buffer");
        let occupied = snapshot();
        assert_eq!((occupied.1, occupied.2), (size, size - MOST));
        if size == MOST {
            assert!(occupied.3.is_empty());
        }
        drop(first);
        let free = snapshot();
        assert_eq!(free.2, size);
        assert_eq!(free.3, BTreeMap::from([(0, size)]));
        let second = place(MOST).expect("reuse");
        assert_eq!(snapshot(), occupied);
        drop(second);
        assert_eq!(snapshot(), free);
    }

    #[test]
    fn unsafe_or_invalid_buffer_heap_sizes_keep_automatic_sizing() {
        for raw in ["", "0", "16", "31", "33", "129", "-32", "32MB", "18446744073709551616"] {
            let card = card_heap_override(raw);
            assert_eq!(card, None);
            for dedicated in [0, 6 << 30, 12 << 30] {
                let auto = heap_size_for(dedicated);
                assert_eq!(selected_heap_size(Kind::Card, || auto, card), auto);
            }
        }
    }

    #[test]
    fn small_upload_allocations_still_trigger_proactive_refill_when_room_is_low() {
        let empty = Pool { heaps: Vec::new(), growth: Growth::Ready };
        assert!(should_prefill_upload(true, Kind::Upload, &empty));
        assert!(!should_prefill_upload(false, Kind::Upload, &empty));
        assert!(!should_prefill_upload(true, Kind::Card, &empty));
        let cooling = Pool { heaps: Vec::new(), growth: Growth::RetryAfter(100) };
        assert!(!should_prefill_upload(true, Kind::Upload, &cooling));
    }

    #[test]
    fn small_card_heap_is_32_mib_and_fits_most() {
        assert_eq!(heap_size_for(8 << 30), 32 << 20);
        assert_eq!(heap_size_for(SMALL_CARD - 1), SMALL_CARD_HEAP);
        assert_eq!(heap_size_for(SMALL_CARD), MEDIUM_CARD_HEAP);
        assert_eq!(heap_size_for(12 << 30), MEDIUM_CARD_HEAP);
        assert_eq!(heap_size_for((12 << 30) + 1), HEAP);
        assert_eq!(heap_size_for(0), HEAP);
        assert!(SMALL_CARD_HEAP >= MOST);
        assert_eq!(SMALL_CARD_HEAP % STEP, 0);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            let back = GiveBack { kind: piece.kind, heap: piece.heap, at: piece.at, len: piece.len };
            if piece.kind.mapped() {
                crate::host::retire(back);
            } else {
                drop(back);
            }
        }
        left
    }
}

/// A piece no buffer lies in any more, free for the next when dropped. One
/// that the CPU maps on the card waits for the submissions running as its
/// buffer went (`crate::host::retire`): the CPU writes the next buffer's bytes
/// there at once, and the title's objects go while the card may still read
/// them. An upload buffer's holder keeps it until its lists have landed, and
/// any other piece is next written by a later submission.
struct GiveBack {
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

impl Drop for GiveBack {
    fn drop(&mut self) {
        give(self.kind, self.heap, self.at, self.len);
    }
}

/// Only structure slabs opt into this route. A scratch buffer or title
/// block of exactly the same size still belongs to the general card heaps.
/// An own slab has a single long-lived occupant, even if exactly 4 MiB:
/// `None`, a committed buffer, on a card under [`SMALL_CARD`], where it would
/// keep a heap from going back. Elsewhere it lies in the general heaps, which
/// have the room: a commitment is a call into the graphics kernel, 20 to 56 ms
/// of a recording thread each while the city streams in.
pub(crate) fn rt_slab_kind(size: u64, own: bool) -> Option<Kind> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        !std::env::var("LARP_RT_SLAB_HEAPS").is_ok_and(|v| v.trim() == "0")
    });
    slab_kind(size, own, enabled, heap_size() <= SMALL_CARD_HEAP)
}

fn slab_kind(size: u64, own: bool, enabled: bool, small: bool) -> Option<Kind> {
    if !enabled {
        Some(Kind::Card)
    } else if own {
        (!small).then_some(Kind::Card)
    } else if size == FIXED_TILE_HEAP {
        Some(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, size))
    } else {
        Some(Kind::Card)
    }
}

fn buffer_desc(bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let _zone = larp_tracy::zone!("host buffer: made");
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST {
        return None;
    }
    let (kind, heap, number, at) = take(device, kind, len)?;
    let desc = buffer_desc(size.max(1), flags);
    let mut made: Option<ID3D12Resource> = None;
    let _driver = larp_tracy::zone!("driver: a buffer placed");
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        put_back(kind, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // Piece::release unconditionally reverses both charges, even if the
    // driver refuses the private data and we immediately undo the placement.
    crate::hostmem::piece(pool, kind.place(), len);
    PLACED.0.fetch_add(1, Ordering::Relaxed);
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // PR #219: destroy the unpublished buffer before releasing the
        // piece for reuse. The caller can now use its committed fallback.
        drop(buffer);
        drop(unknown);
        return None;
    }
    Some(buffer)
}

/// A heap range charged to its pool until dropped. A sparse resource keeps it until
/// its tiles are unmapped. A list's indirect budget instead owns it alongside a
/// placed buffer and drops the buffer first. In either case the range must outlive
/// every submission that can reach it.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (kind, heap, number, at) = take(device, fixed_kind(kind, pool, len), len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// The kind a chunk of `len` bytes for `pool` asked of `kind` is taken from: the card's
/// chunks of ray tracing (the structures' and positions' pool's, `crate::sparse`, which never
/// move) go to heaps of their own of [`FIXED_TILE_HEAP`] (LarpCity #5692, `15e0c686`).
/// Streamed geometry has a separate pool for its larger chunks.
fn fixed_kind(kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Kind {
    fixed_kind_with(kind, pool, len, crate::pieces::chunk_size)
}

fn fixed_kind_with(kind: Kind, pool: crate::hostmem::Pool, len: u64, geometry_chunk: impl FnOnce() -> u64) -> Kind {
    match kind {
        Kind::Card if matches!(pool, crate::hostmem::Pool::RayTracing) && len <= FIXED_TILE_HEAP => {
            Kind::CardTilesFixed
        }
        Kind::Card if matches!(pool, crate::hostmem::Pool::Geometry) && len == geometry_chunk() => {
            Kind::CardGeometryTiles
        }
        kind => kind,
    }
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = POOLS.iter().map(|CacheLine(p)| {
        p.lock().unwrap_or_else(|e| e.into_inner()).heaps.iter().flatten().count() as u64
    }).sum();
    [
        PLACED.0.load(Ordering::Relaxed),
        GIVEN.0.load(Ordering::Relaxed),
        0, // Legacy lost-piece count. Failed attachments now return the piece.
        heaps,
        RELEASED.0.load(Ordering::Relaxed),
    ]
}
