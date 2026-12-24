//! Small textures of the title's own objects, in heaps that stay.
//!
//! A committed texture is an allocation of the graphics kernel's: made and
//! freed by calls into it that take turns across the process's threads. The
//! title makes tables of 256 texels (`R32G32B32A32_FLOAT`, 4 KiB) all through
//! play, each at its first use on the thread that records the list, and one
//! that met another thread's allocations or frees there held that thread for
//! 5 to 59 ms with the frame waiting on it. One placed in a heap that is
//! there already asks the kernel for nothing.
//!
//! Pictures of 256x256 with their mips (88 KiB) are made in play too, and
//! held the frame for 28 to 47 ms each in the same way.
//!
//! Only what no shader, target or depth use writes is placed, up to
//! [`MOST`] pieces: a piece is 64 KiB, the least a committed texture takes
//! and the step it grows by, so no texture takes more of the card's memory
//! than it did, and such a texture needs no clear or discard before its
//! first use at a new place. What it shows is uploaded or copied into it
//! before it is read, as for the textures the title places
//! (`crate::texheap`).
//!
//! The next heap is made on another thread once no heap has room for the
//! largest such texture ([`Slabs::short`]).
//!
//! **Larger ones** are few in play and held their thread as long: a picture
//! of 2048x2048 with its mips (5.3 MiB) took 38 and 41 ms, once in each of two
//! sessions of 6 and 15 minutes, both times in the longest frame of its five
//! seconds (138 ms with a median of 54, and 65 with one of 34). While the
//! title draws its world, [`READY`] heaps stand ready, each for one such
//! texture. None is used twice: its memory was zeroed, holds nothing else and
//! goes back with the texture, as a committed one's does ([`Whole`]). What the
//! texture leaves of its heap is lost meanwhile, so it has to fill more than
//! half of it ([`takes_whole`]).
//!
//! A piece comes back once the host destroyed its texture (every slot and
//! list let go of it) and the submissions in flight then have finished
//! (`crate::host::retire`), as the ranges of `crate::ownedslab` do.

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{GUID, HRESULT, IUnknown, IUnknown_Vtbl, Interface};

/// What textures take whole ones of: a committed one's least, and the
/// placement alignment of any.
const PIECE: u64 = 64 << 10;
/// A heap: a piece for each bit of [`Slab::free`].
const HEAP: u64 = 64 * PIECE;
/// The most pieces a texture takes (1 MiB).
const MOST: u32 = 16;

/// A heap for one larger texture, and so the largest of those.
const WHOLE: u64 = 8 << 20;
/// How many of them stand ready.
const READY: usize = 2;
/// The most there are, with those a texture is in (128 MiB).
const WHOLES: u64 = 16;
/// The title has drawn its world for so long before the first is made. In nine
/// runs what was made of memory between 5 and 20 s took up to 33 ms, and after
/// that never 5.
const SETTLED: Duration = Duration::from_secs(20);

/// `count` pieces from `piece` on, as bits of [`Slab::free`].
fn bits(piece: u32, count: u32) -> u64 {
    debug_assert!((1..=MOST).contains(&count) && piece + count <= 64);
    ((1 << count) - 1) << piece
}

/// The first of `count` free pieces in a row.
fn run(free: u64, count: u32) -> Option<u32> {
    let starts = (1..count).fold(free, |starts, by| starts & (free >> by));
    (starts != 0).then(|| starts.trailing_zeros())
}

/// `LARP_TEXTURE_SLAB` (on by default, `0|off|false|no` turns it off).
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_TEXTURE_SLAB"))
}

struct Slab<H> {
    heap: H,
    /// A set bit: the piece holds no texture.
    free: AtomicU64,
}

/// Pieces in a row taken, given back when dropped. It holds the heap.
struct Lease<H> {
    slab: Arc<Slab<H>>,
    piece: u32,
    count: u32,
}

impl<H> Lease<H> {
    fn offset(&self) -> u64 {
        u64::from(self.piece) * PIECE
    }
}

impl<H> Drop for Lease<H> {
    fn drop(&mut self) {
        // Release: what the last user of the pieces did is before their next
        // taker's acquire. No lock: this runs where the host lets a texture go.
        let bits = bits(self.piece, self.count);
        let was = self.slab.free.fetch_or(bits, Ordering::Release);
        debug_assert!(was & bits == 0, "a piece given back twice");
    }
}

struct Slabs<H>(Vec<Arc<Slab<H>>>);

impl<H> Slabs<H> {
    /// `count` pieces in a row of the first heap that has them, so that the
    /// later ones empty. Callers hold the heaps' lock: only [`Lease::drop`]
    /// changes `free` beside this, and it only adds pieces.
    fn take(&self, count: u32) -> Option<Lease<H>> {
        self.0.iter().find_map(|slab| {
            let piece = run(slab.free.load(Ordering::Acquire), count)?;
            slab.free.fetch_and(!bits(piece, count), Ordering::Acquire);
            Some(Lease { slab: slab.clone(), piece, count })
        })
    }

    /// Whether no heap has room for the largest texture any more.
    fn short(&self) -> bool {
        !self.0.iter().any(|slab| run(slab.free.load(Relaxed), MOST).is_some())
    }

    /// The heaps no texture is in, but for one kept for the next: the
    /// caller drops them with the lock let go.
    fn spare(&mut self) -> Vec<Arc<Slab<H>>> {
        let mut kept = false;
        let (gone, stay) = self.0.drain(..).partition(|slab| {
            let empty = slab.free.load(Ordering::Acquire) == u64::MAX && Arc::strong_count(slab) == 1;
            empty && std::mem::replace(&mut kept, true)
        });
        self.0 = stay;
        gone
    }
}

static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs(Vec::new()));

/// Textures placed since the start, and heaps made for them; larger ones
/// placed, and those made in play that found no heap ready.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// For the card's memory summary: textures placed since the start, heaps
/// made since the start, heaps there now, textures in them now; then larger
/// ones placed since the start, those made in play that found no heap ready
/// (committed), and their heaps there now.
pub(crate) fn summary() -> [u64; 7] {
    let slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    let live = slabs.0.iter().map(|s| u64::from(s.free.load(Relaxed).count_zeros())).sum();
    let [placed, made, larger, missed] = COUNTS.each_ref().map(|c| c.load(Relaxed));
    [placed, made, slabs.0.len() as u64, live, larger, missed, ALIVE.load(Relaxed)]
}

/// One maker at a time: the others find its heap.
static GROWING: Mutex<()> = Mutex::new(());

fn slabs() -> std::sync::MutexGuard<'static, Slabs<ID3D12Heap>> {
    SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

/// `count` pieces in a row, of a heap that is there or a new one.
fn pieces(count: u32) -> Option<Lease<ID3D12Heap>> {
    let there = || {
        let slabs = slabs();
        let lease = slabs.take(count)?;
        Some((lease, slabs.short()))
    };
    let (lease, short) = match there() {
        Some(found) => found,
        None => {
            let _growing = GROWING.lock().unwrap_or_else(|e| e.into_inner());
            match there() {
                Some(found) => found,
                None => (grow(count)?, false),
            }
        }
    };
    if short && !AHEAD.swap(true, Relaxed) && !crate::heaps::ahead(grow_ahead) {
        AHEAD.store(false, Relaxed);
    }
    Some(lease)
}

/// A heap ahead was asked for and is not there yet.
static AHEAD: AtomicBool = AtomicBool::new(false);

/// On the heaps' thread: the next heap, before a texture finds no room.
fn grow_ahead() {
    {
        let _growing = GROWING.lock().unwrap_or_else(|e| e.into_inner());
        if slabs().short() {
            drop(grow(1));
        }
    }
    AHEAD.store(false, Relaxed);
}

/// A new heap, its first `count` pieces taken. Callers hold [`GROWING`].
fn grow(count: u32) -> Option<Lease<ID3D12Heap>> {
    let _zone = larp_tracy::zone!("small textures: a heap made");
    let heap = heap_of(&crate::host::host()?.device, HEAP)?;
    COUNTS[1].fetch_add(1, Relaxed);
    let slab = Arc::new(Slab { heap, free: AtomicU64::new(!bits(0, count)) });
    let mut slabs = slabs();
    let gone = slabs.spare();
    slabs.0.push(slab.clone());
    drop(slabs);
    drop(gone);
    Some(Lease { slab, piece: 0, count })
}

/// A new heap of `bytes` for textures nothing writes, zeroed.
fn heap_of(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let mut heap: Option<ID3D12Heap> = None;
    let _driver = larp_tracy::zone!("driver: a heap made");
    // SAFETY: a plain creation on a live device.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(error = ?made.err(), "small textures: no heap for them; committed instead (said once)"));
        return None;
    };
    crate::host::name(&heap, || "textures of the title's objects".into());
    crate::hostmem::heap(crate::hostmem::Pool::Textures, &heap);
    Some(heap)
}

/// `LARP_TEXTURE_READY` (on by default, `0` or `off` turns it off): whether
/// heaps stand ready for larger textures.
fn ready_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXTURE_READY", "a heap stands ready for a larger texture made in play")
}

/// A heap of [`WHOLE`] for one texture, never for a second: what the title
/// has not filled reads as in a committed one.
struct Whole(ManuallyDrop<ID3D12Heap>);

/// The heaps of [`WHOLE`] there are, and those of them that stand ready.
static ALIVE: AtomicU64 = AtomicU64::new(0);
static STANDING: Mutex<Vec<Whole>> = Mutex::new(Vec::new());

impl Whole {
    fn new(device: &ID3D12Device) -> Option<Self> {
        let _zone = larp_tracy::zone!("larger textures: a heap made");
        let heap = heap_of(device, WHOLE)?;
        ALIVE.fetch_add(1, Relaxed);
        Some(Self(ManuallyDrop::new(heap)))
    }

    /// One that stands ready, and the next is asked for. None is made or
    /// waited for here: without one the caller's texture is committed.
    fn take() -> Option<Self> {
        let heap = standing().pop();
        if heap.is_some() || settled(crate::draw::world_drawn_for()) {
            COUNTS[if heap.is_some() { 2 } else { 3 }].fetch_add(1, Relaxed);
        }
        keep_ready();
        heap
    }
}

impl Drop for Whole {
    /// Often on the thread that lands submissions, which the driver's release
    /// of the memory is not to hold: a committed texture's goes on a thread of
    /// its own too.
    fn drop(&mut self) {
        ALIVE.fetch_sub(1, Relaxed);
        // SAFETY: taken here alone, as the heap's owner goes.
        crate::heaps::release_later(unsafe { ManuallyDrop::take(&mut self.0) }, WHOLE);
    }
}

fn standing() -> std::sync::MutexGuard<'static, Vec<Whole>> {
    STANDING.lock().unwrap_or_else(|e| e.into_inner())
}

fn settled(drawn: Option<Duration>) -> bool {
    drawn.is_some_and(|drawn| drawn >= SETTLED)
}

/// Whether one more heap is to stand ready, with `ready` that do and `alive`
/// in all.
fn wanted(ready: usize, alive: u64, drawn: Option<Duration>) -> bool {
    ready < READY && alive < WHOLES && settled(drawn)
}

fn wanted_now() -> bool {
    let ready = standing().len();
    wanted(ready, ALIVE.load(Relaxed), crate::draw::world_drawn_for())
}

/// Whether a texture of `bytes` gets a heap of its own. One of 1 to 4 MiB does
/// not: it would lose up to 7 MiB of the card's memory and take the place of a
/// larger one ([`WHOLES`]), and none was ever logged as slow to make (94 runs
/// that logged slow ones).
fn takes_whole(bytes: u64) -> bool {
    bytes > WHOLE / 2 && bytes <= WHOLE
}

/// Heaps were asked for and are not there yet; and when to ask again after
/// the card had no room for one (`crate::host::now_ms`).
static ASKED: AtomicBool = AtomicBool::new(false);
static ASK_FROM: AtomicU64 = AtomicU64::new(0);

/// Asks the heaps' thread for one of the heaps missing of those that stand
/// ready. Called where a texture is placed, which is many times a second in
/// play.
fn keep_ready() {
    if ready_on()
        && wanted_now()
        && crate::host::now_ms() >= ASK_FROM.load(Relaxed)
        && !ASKED.swap(true, Relaxed)
        && !crate::heaps::ahead(make_ready)
    {
        ASKED.store(false, Relaxed);
    }
}

/// On the heaps' thread ([`keep_ready`]): one, so that the heaps others asked
/// it for wait for no more than that.
fn make_ready() {
    if wanted_now() {
        match room().then(crate::host::host).flatten().and_then(|host| Whole::new(&host.device)) {
            Some(heap) => standing().push(heap),
            None => ASK_FROM.store(crate::host::now_ms() + 1_000, Relaxed),
        }
    }
    ASKED.store(false, Relaxed);
}

/// Whether the card has room for heaps that wait: never a small one, nor one
/// that is giving memory back.
fn room() -> bool {
    !crate::cardmem::tight_budget()
        && crate::cardmem::pressure_level() == 0
        && !crate::cardmem::recovering()
        && crate::cardmem::fresh_figures().is_some_and(|f| f.budget != 0 && f.used.saturating_add(WHOLE) <= f.target())
}

/// What a placed texture lies in.
enum Held {
    Pieces(Lease<ID3D12Heap>),
    Whole(Whole),
}

impl Held {
    fn place(&self) -> (&ID3D12Heap, u64) {
        match self {
            Held::Pieces(lease) => (&lease.slab.heap, lease.offset()),
            Held::Whole(whole) => (&*whole.0, 0),
        }
    }
}

/// Whether a texture so described may be one of ours, without asking the
/// host how much it takes.
fn may_place(desc: &D3D12_RESOURCE_DESC1) -> bool {
    let texels = desc.Width.saturating_mul(u64::from(desc.Height)).saturating_mul(u64::from(desc.DepthOrArraySize));
    desc.Flags == D3D12_RESOURCE_FLAG_NONE
        && desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        && desc.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN
        && desc.SampleDesc.Count <= 1
        && desc.Alignment <= PIECE
        // Half a byte a texel is the least any format takes.
        && texels <= WHOLE * 2
}

/// The title's texture `desc`, made in `layout` and castable to `casts`, in
/// a heap that is there, or a piece of one. `None` where it is not one of ours
/// or cannot be made so: the caller makes it committed.
pub(crate) fn texture(
    device: &ID3D12Device10,
    desc: &D3D12_RESOURCE_DESC1,
    layout: D3D12_BARRIER_LAYOUT,
    casts: &[DXGI_FORMAT],
) -> Option<ID3D12Resource> {
    if !may_place(desc) || !on() {
        return None;
    }
    static DEVICE12: OnceLock<Option<ID3D12Device12>> = OnceLock::new();
    let device12 = DEVICE12.get_or_init(|| device.cast().ok()).as_ref()?;
    let (count, formats) = (casts.len() as u32, casts.as_ptr());
    let some = !casts.is_empty();
    // SAFETY: one description, with its count of formats and their array.
    let info = unsafe {
        device12.GetResourceAllocationInfo3(
            0,
            1,
            desc,
            some.then_some(&raw const count),
            some.then_some(&raw const formats),
            None,
        )
    };
    if info.SizeInBytes == 0 || info.Alignment > PIECE {
        return None;
    }
    let small = info.SizeInBytes <= PIECE * u64::from(MOST);
    let held = if small {
        Held::Pieces(pieces(info.SizeInBytes.div_ceil(PIECE) as u32)?)
    } else if takes_whole(info.SizeInBytes) && ready_on() {
        Held::Whole(Whole::take()?)
    } else {
        return None;
    };
    let (heap, at) = held.place();
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: a place no other texture is in, large enough and aligned for
    // this one, of a live heap for such textures; the pointers are ours.
    let made = unsafe {
        device.CreatePlacedResource2(
            heap,
            at,
            desc,
            layout,
            None,
            some.then_some(casts),
            &mut texture,
        )
    };
    let Some(texture) = made.as_ref().ok().and(texture) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(error = ?made.err(), "small textures: one could not be placed; committed instead (said once)"));
        return None;
    };
    if !give_back_with(&texture, held) {
        return None;
    }
    if small {
        COUNTS[0].fetch_add(1, Relaxed);
        keep_ready();
    }
    Some(texture)
}

/// {C2B1D7F4-3A86-4E0B-9D52-6F1E8A7B3C90}
const TRACKER_KEY: GUID = GUID::from_u128(0xc2b1d7f4_3a86_4e0b_9d52_6f1e8a7b3c90);

/// `held` goes back once the host destroyed `texture` and the submissions
/// running then have finished. `false` where the texture cannot carry it:
/// its place is then kept out for good (the caller lets the texture go, and
/// nothing says when the host has).
fn give_back_with(texture: &ID3D12Resource, held: Held) -> bool {
    let tracker = Box::into_raw(Box::new(Tracker { vtable: &TRACKER_VTABLE, refs: AtomicU32::new(1), held: Some(held) }));
    // SAFETY: a COM object with one reference, which `unknown` owns.
    let unknown = unsafe { IUnknown::from_raw(tracker.cast()) };
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own and releases it when it destroys the texture.
    match unsafe { texture.SetPrivateDataInterface(&TRACKER_KEY, &unknown) } {
        Ok(()) => true,
        Err(e) => {
            // SAFETY: the tracker is ours alone (one reference, `unknown`).
            std::mem::forget(unsafe { (*tracker).held.take() });
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "small textures: one could not carry its piece back: the piece is kept out (said once)"));
            false
        }
    }
}

/// The COM object a placed texture carries in its private data: its last
/// release, by the host as it destroys the texture, gives its place back.
#[repr(C)]
struct Tracker {
    vtable: &'static IUnknown_Vtbl,
    refs: AtomicU32,
    held: Option<Held>,
}

static TRACKER_VTABLE: IUnknown_Vtbl =
    IUnknown_Vtbl { QueryInterface: tracker_query, AddRef: tracker_add, Release: tracker_release };

unsafe extern "system" fn tracker_query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller passes an interface id (or null) and room for a
    // pointer; `this` is a live tracker.
    unsafe {
        if !iid.is_null() && *iid == IUnknown::IID {
            tracker_add(this);
            out.write(this);
            S_OK
        } else {
            out.write(std::ptr::null_mut());
            E_NOINTERFACE
        }
    }
}

unsafe extern "system" fn tracker_add(this: *mut c_void) -> u32 {
    // SAFETY: a live tracker.
    unsafe { &*this.cast::<Tracker>() }.refs.fetch_add(1, Relaxed) + 1
}

unsafe extern "system" fn tracker_release(this: *mut c_void) -> u32 {
    // SAFETY: a live tracker, of which the caller lets go of a reference.
    let left = unsafe { &*this.cast::<Tracker>() }.refs.fetch_sub(1, Ordering::Release) - 1;
    if left == 0 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: the last reference: made by `Box::into_raw`.
        let tracker = unsafe { Box::from_raw(this.cast::<Tracker>()) };
        if let Some(held) = tracker.held {
            crate::host::retire(held);
        }
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slab(heap: u32) -> Arc<Slab<u32>> {
        Arc::new(Slab { heap, free: AtomicU64::new(u64::MAX) })
    }

    #[test]
    fn pieces_are_apart_and_come_back() {
        let slabs = Slabs(vec![slab(0), slab(1)]);
        let taken: Vec<_> = (0..128).map(|_| slabs.take(1).expect("a piece")).collect();
        let places: std::collections::BTreeSet<_> = taken.iter().map(|l| (l.slab.heap, l.offset())).collect();
        assert_eq!(places.len(), 128);
        assert!(places.iter().all(|&(_, at)| at % PIECE == 0 && at + PIECE <= HEAP));
        assert!(slabs.take(1).is_none());
        let mut taken = taken;
        let back = taken.swap_remove(70);
        let place = (back.slab.heap, back.offset());
        drop(back);
        let again = slabs.take(1).expect("the piece given back");
        assert_eq!((again.slab.heap, again.offset()), place);
        assert!(slabs.take(1).is_none());
    }

    #[test]
    fn a_larger_texture_takes_pieces_in_a_row_and_gives_them_all_back() {
        assert_eq!(run(u64::MAX, MOST), Some(0));
        assert_eq!(run(0b1011_0110, 2), Some(1));
        assert_eq!(run(0b1011_0110, 3), None);
        assert_eq!(run(1 << 63, 1), Some(63));
        assert_eq!(run(1 << 63, 2), None);
        assert_eq!(run(0, 1), None);

        let slabs = Slabs(vec![slab(0)]);
        let one = slabs.take(1).expect("a piece");
        let two = slabs.take(2).expect("two in a row");
        assert_eq!((one.offset(), two.offset()), (0, PIECE));
        // The hole one leaves is too small for two, and goes to the next one.
        drop(one);
        let more = slabs.take(2).expect("two behind the first two");
        assert_eq!(more.offset(), 3 * PIECE);
        assert_eq!(slabs.take(1).expect("the hole").offset(), 0);
        drop((two, more));
        assert_eq!(slabs.0[0].free.load(Relaxed), u64::MAX);
    }

    #[test]
    fn the_next_heap_is_asked_for_while_the_largest_texture_still_fits_once() {
        let slabs = Slabs(vec![slab(0)]);
        let held: Vec<_> = (0..3).map(|_| slabs.take(MOST).expect("room")).collect();
        assert!(!slabs.short());
        let last = slabs.take(1).expect("room");
        assert!(slabs.short());
        assert!(slabs.take(MOST).is_none());
        drop(last);
        assert!(!slabs.short());
        drop(held);
        assert!(Slabs::<u32>(Vec::new()).short());
    }

    #[test]
    fn one_empty_heap_is_kept_and_none_in_use_goes() {
        let mut slabs = Slabs(vec![slab(0), slab(1), slab(2), slab(3)]);
        let held = slabs.take(1).expect("a piece");
        assert_eq!(held.slab.heap, 0);
        let gone = slabs.spare();
        assert_eq!(gone.iter().map(|s| s.heap).collect::<Vec<_>>(), [2, 3]);
        assert_eq!(slabs.0.iter().map(|s| s.heap).collect::<Vec<_>>(), [0, 1]);
        drop(held);
        assert_eq!(slabs.spare().len(), 1);
        assert_eq!(slabs.0.len(), 1);
    }

    fn table() -> D3D12_RESOURCE_DESC1 {
        D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(2),
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    #[test]
    fn heaps_stand_ready_only_once_the_world_is_drawn_and_never_too_many() {
        let long = Some(SETTLED);
        assert!(wanted(0, 0, long) && wanted(READY - 1, WHOLES - 1, long));
        assert!(!wanted(READY, READY as u64, long));
        assert!(!wanted(0, WHOLES, long));
        assert!(!wanted(0, 0, None));
        assert!(!wanted(0, 0, Some(SETTLED - Duration::from_millis(1))));
    }

    #[test]
    fn a_heap_of_its_own_goes_to_what_fills_more_than_half_of_it() {
        assert!(!takes_whole(PIECE * u64::from(MOST) + PIECE) && !takes_whole(WHOLE / 2));
        assert!(takes_whole(WHOLE / 2 + PIECE) && takes_whole(WHOLE));
        assert!(!takes_whole(WHOLE + PIECE));
    }

    /// On WARP, which every Windows has.
    #[test]
    fn a_larger_picture_takes_a_heap_that_stands_ready_or_none() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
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
        let Ok(device10) = device.cast::<ID3D12Device10>() else {
            return eprintln!("no barrier layouts here: skipped");
        };
        let picture =
            D3D12_RESOURCE_DESC1 { Width: 2048, Height: 2048, MipLevels: 12, Format: DXGI_FORMAT(78), ..table() };
        let make = || texture(&device10, &picture, D3D12_BARRIER_LAYOUT_COMMON, &[]);
        assert!(make().is_none(), "nothing stands ready before the world is drawn");
        drop(Whole::new(&device).expect("a heap"));
        assert_eq!(ALIVE.load(Relaxed), 0, "a heap goes with its texture");
        standing().push(Whole::new(&device).expect("a heap"));
        let made = make().expect("placed in the heap that stood ready");
        // SAFETY: a plain question to a live texture.
        let desc = unsafe { made.GetDesc() };
        assert_eq!((desc.Width, desc.Height, desc.MipLevels, desc.Format), (2048, 2048, 12, DXGI_FORMAT(78)));
        assert_eq!(ALIVE.load(Relaxed), 1);
        assert_eq!(COUNTS[2].load(Relaxed), 1);
        assert!(make().is_none(), "a heap is for one texture");
    }

    #[test]
    fn only_small_textures_nothing_writes_are_placed() {
        let table = table();
        assert!(may_place(&table));
        assert!(!may_place(&D3D12_RESOURCE_DESC1 { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..table }));
        assert!(!may_place(&D3D12_RESOURCE_DESC1 { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..table }));
        assert!(may_place(&D3D12_RESOURCE_DESC1 { Width: 256, Height: 256, MipLevels: 9, Format: DXGI_FORMAT(99), ..table }));
        assert!(may_place(&D3D12_RESOURCE_DESC1 { Width: 2048, Height: 2048, MipLevels: 12, Format: DXGI_FORMAT(78), ..table }));
        assert!(!may_place(&D3D12_RESOURCE_DESC1 { Width: 8192, Height: 4096, ..table }));
        assert!(!may_place(&D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, ..table }));
    }
}
