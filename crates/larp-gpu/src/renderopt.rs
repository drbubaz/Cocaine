use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, TryLockError};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, ID3D12Resource};

pub(crate) fn enabled(var: &str) -> bool {
    // Opt-in render options. They are independent of slot locking.
    std::env::var(var).is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"))
}

pub(crate) fn enabled_by_default(var: &str) -> bool {
    // Opt-out render options validated on Tequila v0.2.0.
    !std::env::var(var).is_ok_and(|v| opts_out(&v))
}

/// The values that turn an opt-out render option off.
fn opts_out(value: &str) -> bool {
    let value = value.trim();
    ["0", "off", "false", "no"].iter().any(|off| value.eq_ignore_ascii_case(off))
}

/// `LARP_OPT_RELEASE_HELD` (default on since Wave 5): queue releases that
/// do not wait for one another, and fence-settled host resources dropped
/// on the reaper instead of the submitting thread.
pub(crate) fn release_held() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| enabled_by_default("LARP_OPT_RELEASE_HELD"))
}

/// `LARP_HOST_BOUNDED_REAP` (default on): fence-settled COM drops go to the
/// reaper in bounded batches ([`Limits::BOUNDED`]), so a burst of retired
/// resources during fast cell streaming never stalls the submitting
/// thread. Adapted from larp-more-better (GPL-3.0-or-later),
/// `host/completion_reaper.rs`.
pub(crate) fn bounded_reap() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| enabled_by_default("LARP_HOST_BOUNDED_REAP"))
}

// Streaming bursts can touch several thousand descriptors in one drain.
// Allocate the padded locks directly on the heap (1 MiB at most).
/// The stripes of the original mapping (`LARP_DESCRIPTOR_STRIPES=0`):
/// `index % 4096`.
const STRIPES: usize = 4096;

/// How a heap's slots map to their stripe locks, fixed for the heap's life:
/// every reader, writer and try-lock of a slot picks the same stripe.
/// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later),
/// `descriptor/host/stripes.rs`.
///
/// `LARP_DESCRIPTOR_STRIPES` (read once): `2` (default) hashes a slot into
/// at most 16,384 cache-line locks with a Fibonacci multiply
/// (`index * 0x9e3779b1 >> (32 - bits)`), so the power-of-two strides
/// texture-view bursts write in (every 4096th slot under `index % 4096`)
/// spread over the locks instead of piling onto a few across the 5–8
/// subrender workers; `1` hashes into at most 1,024; `0` keeps the
/// original `index % 4096`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stripes {
    bits: u32,
    hash: bool,
}

/// The most hashed stripes (`LARP_DESCRIPTOR_STRIPES=2`, default): 2^14.
const HASHED_BITS: u32 = 14;

impl Stripes {
    /// The mapping for a heap of `count` slots in mode `mode`.
    pub(crate) fn new(count: usize, mode: u8) -> Self {
        let cap = match mode {
            0 => return Self { bits: STRIPES.trailing_zeros(), hash: false },
            1 => 10,
            _ => HASHED_BITS,
        };
        let bits = count.clamp(1, 1 << cap).next_power_of_two().trailing_zeros().clamp(6, cap);
        Self { bits, hash: true }
    }

    /// The mode `LARP_DESCRIPTOR_STRIPES` asks for (2 when unset or unknown).
    fn mode() -> u8 {
        static MODE: OnceLock<u8> = OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = parse_stripes_mode(std::env::var("LARP_DESCRIPTOR_STRIPES").ok().as_deref());
            tracing::info!(mode, "descriptor slot locks: stripe mapping (LARP_DESCRIPTOR_STRIPES; 2 hashed 16384, 1 hashed 1024, 0 index % 4096)");
            mode
        })
    }

    /// How many locks the mapping uses.
    pub(crate) fn len(&self) -> usize {
        1 << self.bits
    }

    /// The stripe of slot `index`.
    #[inline]
    pub(crate) fn at(&self, index: u32) -> usize {
        if self.hash {
            (index.wrapping_mul(0x9e37_79b1) >> (32 - self.bits)) as usize
        } else {
            index as usize % STRIPES
        }
    }
}

/// `LARP_DESCRIPTOR_STRIPES`'s value as a mode: `0`, `1` or `2` (the
/// default, also for an unset, empty or unknown value).
fn parse_stripes_mode(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    }
}

#[repr(align(64))]
struct Stripe(Mutex<()>);

pub(crate) struct Striped {
    locks: Box<[Stripe]>,
    keys: Box<[AtomicU64]>,
    map: Stripes,
}

/// The record keys of a host heap. All changes to a slot go through its
/// guard, which also protects the D3D12 descriptor and its registry state.
pub(crate) enum Made {
    Single(Mutex<Vec<u64>>),
    Striped(Box<Striped>),
}

pub(crate) enum MadeSlot<'a> {
    Single(MutexGuard<'a, Vec<u64>>, usize),
    Striped {
        _lock: MutexGuard<'a, ()>,
        key: &'a AtomicU64,
    },
}

impl Made {
    pub(crate) fn new(count: usize) -> Self {
        // Zooming rewrites thousands of texture views while the submission
        // thread drains earlier writes. Serialize by slot, so an unrelated
        // view cannot block the whole heap. Keep the old path for A/B tests.
        static STRIPED: OnceLock<bool> = OnceLock::new();
        let striped = *STRIPED.get_or_init(|| {
            !std::env::var("LARP_VIEW_STRIPES").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"))
        });
        Self::with_mapping(count, striped.then(|| Stripes::new(count, Stripes::mode())))
    }

    #[cfg(test)]
    fn with_stripes(count: usize, striped: bool) -> Self {
        Self::with_mapping(count, striped.then(|| Stripes::new(count, 0)))
    }

    fn with_mapping(count: usize, map: Option<Stripes>) -> Self {
        if let Some(map) = map {
            // The original mapping never made more locks than slots.
            let locks = if map.hash { map.len() } else { count.clamp(1, STRIPES) };
            Self::Striped(Box::new(Striped {
                locks: (0..locks).map(|_| Stripe(Mutex::new(()))).collect(),
                keys: (0..count).map(|_| AtomicU64::new(0)).collect(),
                map,
            }))
        } else {
            Self::Single(Mutex::new(vec![0; count]))
        }
    }

    pub(crate) fn lock(&self, index: u32) -> MadeSlot<'_> {
        let index = index as usize;
        match self {
            Self::Single(keys) => MadeSlot::Single(lock(keys), index),
            Self::Striped(table) => MadeSlot::Striped {
                _lock: lock(&table.locks[table.map.at(index as u32)].0),
                key: &table.keys[index],
            },
        }
    }

    pub(crate) fn try_lock(&self, index: u32) -> Option<MadeSlot<'_>> {
        let index = index as usize;
        match self {
            Self::Single(keys) => Some(MadeSlot::Single(try_lock(keys)?, index)),
            Self::Striped(table) => Some(MadeSlot::Striped {
                _lock: try_lock(&table.locks[table.map.at(index as u32)].0)?,
                key: &table.keys[index],
            }),
        }
    }
}

impl MadeSlot<'_> {
    pub(crate) fn get(&self) -> u64 {
        match self {
            Self::Single(keys, index) => keys[*index],
            Self::Striped { key, .. } => key.load(Relaxed),
        }
    }

    pub(crate) fn set(&mut self, value: u64) {
        match self {
            Self::Single(keys, index) => keys[*index] = value,
            Self::Striped { key, .. } => key.store(value, Relaxed),
        }
    }
}

#[cfg(test)]
mod made_tests {
    use super::{Made, STRIPES, Stripes, parse_stripes_mode};

    #[test]
    fn descriptor_stripes_are_bounded_and_spread_regular_strides() {
        for size in [0, 1, 63, 128, 4096, 1_000_000, u32::MAX as usize] {
            for mode in [0, 1, 2] {
                let map = Stripes::new(size, mode);
                assert!((64..=16_384).contains(&map.len()), "{size} {mode}");
                for i in 0..10_000 {
                    assert!(map.at(i) < map.len());
                }
            }
        }
        // A large view heap gets the full 16,384 hashed stripes by default.
        let m = Stripes::new(1 << 20, 2);
        assert_eq!(m.len(), 16_384);
        assert_eq!(m.at(0), 0);
        assert_eq!(m.at(1), (0x9e37_79b1u32 >> 18) as usize);
        // Strides that alias under `% 4096` spread over the hashed stripes.
        for stride in [64u32, 256, 1024, 4096] {
            let hit: std::collections::HashSet<_> = (0..256).map(|i| m.at(i * stride)).collect();
            assert!(hit.len() > 200, "stride {stride}: {} stripes", hit.len());
        }
        let legacy = Stripes::new(1 << 20, 0);
        assert_eq!((0..256).map(|i| legacy.at(i * 4096)).collect::<std::collections::HashSet<_>>().len(), 1);
        // A small heap needs no more locks than slots (at least 64).
        assert_eq!(Stripes::new(100, 2).len(), 128);
        assert_eq!(Stripes::new(1_000_000, 1).len(), 1024);
    }

    #[test]
    fn stripes_mode_defaults_to_hashed_16384() {
        assert_eq!(parse_stripes_mode(None), 2);
        assert_eq!(parse_stripes_mode(Some("")), 2);
        assert_eq!(parse_stripes_mode(Some("bogus")), 2);
        assert_eq!(parse_stripes_mode(Some(" 2 ")), 2);
        assert_eq!(parse_stripes_mode(Some("1")), 1);
        assert_eq!(parse_stripes_mode(Some(" 0")), 0);
        let legacy = Stripes::new(1_000_000, 0);
        assert_eq!(legacy.len(), STRIPES);
        for i in [0, 1, 4095, 4096, 999_999, u32::MAX] {
            assert_eq!(legacy.at(i), i as usize % STRIPES);
        }
    }

    #[test]
    fn hashed_stripes_keep_every_slot_on_one_lock() {
        let map = Stripes::new(1 << 16, 2);
        let made = Made::with_mapping(1 << 16, Some(map));
        // Neighbours never share a stripe (the hash spreads them); slots far
        // apart do.
        assert!((1..64).all(|b| map.at(b) != map.at(0)));
        let a = 0;
        let b = (1..1u32 << 16).find(|&b| map.at(b) == map.at(a)).expect("two slots sharing a stripe");
        let mut first = made.lock(a);
        first.set(7);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(made.try_lock(a).is_none());
                assert!(made.try_lock(b).is_none(), "slots on one stripe share its lock");
            });
        });
        drop(first);
        made.lock(b).set(9);
        assert_eq!(made.lock(a).get(), 7);
        assert_eq!(made.lock(b).get(), 9);
    }

    #[test]
    fn unrelated_slots_can_progress_without_exposing_a_write_in_flight() {
        let made = Made::with_stripes(STRIPES + 1, true);
        let mut first = made.lock(0);
        first.set(0x1234_5678_9abc_def0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(made.try_lock(0).is_none());
                assert!(made.try_lock(STRIPES as u32).is_none());
                made.try_lock(1).expect("independent slot").set(123);
            });
        });
        drop(first);
        made.lock(STRIPES as u32).set(456);
        assert_eq!(made.lock(0).get(), 0x1234_5678_9abc_def0);
        assert_eq!(made.lock(1).get(), 123);
        assert_eq!(made.lock(STRIPES as u32).get(), 456);
    }

    #[test]
    fn single_lock_still_serializes_slots_and_preserves_keys() {
        let made = Made::with_stripes(2, false);
        let mut first = made.lock(0);
        first.set(42);
        std::thread::scope(|scope| {
            scope.spawn(|| assert!(made.try_lock(1).is_none()));
        });
        drop(first);
        assert_eq!(made.lock(0).get(), 42);
        assert_eq!(made.lock(1).get(), 0);
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn try_lock<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match mutex.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// State shared by the slot locks. A buffer word can contain bits from
/// several stripes, so membership changes are atomic.
pub(crate) struct Mirror {
    strides: Box<[AtomicU32]>,
    buffers: Box<[AtomicU64]>,
}

impl Mirror {
    pub(crate) fn new(words: usize, slots: usize) -> Option<Box<Self>> {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        ENABLED
            .get_or_init(|| enabled_by_default("LARP_OPT_VIEW_MIRROR"))
            .then(|| Box::new(Self::allocate(words, slots)))
    }

    pub(crate) fn allocate(words: usize, slots: usize) -> Self {
        Self {
            strides: (0..words).map(|_| AtomicU32::new(0)).collect(),
            buffers: (0..slots.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// Only the slot's holder writes its word, both here and in the WC mapping.
    pub(crate) fn stride_changes(&self, index: u32, value: u32) -> bool {
        let cached = &self.strides[index as usize];
        if cached.load(Relaxed) == value {
            return false;
        }
        cached.store(value, Relaxed);
        true
    }

    pub(crate) fn is_buffer(&self, index: u32) -> bool {
        self.buffers[index as usize / 64].load(Relaxed) & (1 << (index % 64)) != 0
    }

    pub(crate) fn set_buffer(&self, index: u32, on: bool) {
        let word = &self.buffers[index as usize / 64];
        let bit = 1 << (index % 64);
        if on {
            word.fetch_or(bit, Relaxed);
        } else {
            word.fetch_and(!bit, Relaxed);
        }
    }
}

/// How much the reaper takes at once and how much may wait for it before
/// [`reap`] drops the rest on the caller's thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Limits {
    /// Objects dropped per pass of the worker, outside the backlog lock.
    slice: usize,
    /// Objects waiting at most.
    objects: usize,
    /// Estimated bytes waiting at most.
    bytes: u64,
}

impl Limits {
    /// Before `LARP_HOST_BOUNDED_REAP`.
    const WIDE: Self = Self { slice: 256, objects: 16_384, bytes: 64 << 20 };
    /// 64-object passes, 12288 objects or 64 MiB waiting (larp-more-better's
    /// completion reaper watermarks, the object count tripled for Tequila
    /// 0.3.0: an ADS zoom or a Vice City fly-in retires thousands of small
    /// mip textures at once, and past 4096 the rest went to WDDM `Release`
    /// inline on the render thread).
    const BOUNDED: Self = Self { slice: 64, objects: 12_288, bytes: 64 << 20 };
    /// For what recording and landing threads let go ([`hand_over`]). A
    /// burst of buffer copies past 64 MiB is where a drop inline costs the
    /// most (one held a frame's recording for 40 ms), and the worker frees
    /// it as soon as the caller would have.
    const HANDED: Self = Self { slice: 64, objects: 12_288, bytes: 512 << 20 };

    fn current() -> Self {
        if bounded_reap() { Self::BOUNDED } else { Self::WIDE }
    }

    /// Whether one more object of `bytes` fits behind a backlog of
    /// `objects` holding `held` bytes.
    fn admits(self, objects: usize, held: u64, bytes: u64) -> bool {
        objects < self.objects && bytes <= self.bytes.saturating_sub(held)
    }
}

/// What the worker drops: one resource, or a whole object with all it holds.
enum Dropped {
    Resource(ID3D12Resource),
    Whole(Box<dyn Any + Send>, &'static str),
}

pub(crate) struct Reaped {
    what: Dropped,
    bytes: u64,
}
// SAFETY: D3D12 resources are free-threaded. The worker drops these references.
unsafe impl Send for Reaped {}

struct Backlog {
    pending: VecDeque<Reaped>,
    /// Objects and bytes waiting: of resources ([`reap`]), and of what was
    /// handed over whole ([`hand_over`]). Apart, so that a burst of one
    /// never sends the other back to its caller.
    waiting: [(usize, u64); 2],
}

static BACKLOG: Mutex<Backlog> = Mutex::new(Backlog {
    pending: VecDeque::new(),
    waiting: [(0, 0); 2],
});
static WAKE: Condvar = Condvar::new();

impl Reaped {
    pub(crate) fn new(resource: ID3D12Resource, desc: &D3D12_RESOURCE_DESC) -> Self {
        let bytes = if crate::host::references(&resource) != 1 {
            0
        } else if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            desc.Width
        } else {
            let texels = desc.Width * u64::from(desc.Height) * u64::from(desc.DepthOrArraySize);
            texels * 4 * if desc.MipLevels > 1 { 4 } else { 3 } / 3
        };
        Self { what: Dropped::Resource(resource), bytes }
    }

    /// Its place in [`Backlog::waiting`].
    fn kind(&self) -> usize {
        usize::from(matches!(self.what, Dropped::Whole(..)))
    }

    /// Diagnostics: what it is.
    fn told(&self) -> String {
        match &self.what {
            Dropped::Resource(r) => {
                // SAFETY: a live resource.
                let d = unsafe { r.GetDesc() };
                format!(
                    "resource {}x{}x{} mips {} format {} flags {:#x}, {} references",
                    d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0, crate::host::references(r)
                )
            }
            Dropped::Whole(_, what) => format!("a whole {what}"),
        }
    }

    fn let_go(self) {
        match self.what {
            Dropped::Resource(resource) => drop(resource),
            Dropped::Whole(object, _) => drop(object),
        }
    }
}

fn reaper() {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL};
    // Normal priority: below normal, the reaper starves under heavy
    // subrender load, its backlog fills and the drops spill inline onto
    // the submitting and recording threads. (larp-more-better, GPL-3.0.)
    // SAFETY: sets the priority of this worker only.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
    }
    let limits = Limits::current();
    let mut slice = Vec::with_capacity(limits.slice);
    loop {
        {
            let mut backlog = lock(&BACKLOG);
            while backlog.pending.is_empty() {
                backlog = WAKE.wait(backlog).unwrap_or_else(|e| e.into_inner());
            }
            let count = backlog.pending.len().min(limits.slice);
            slice.extend(backlog.pending.drain(..count));
        }
        let _zone = larp_tracy::zone!("reaper: a slice dropped");
        let mut gone = [(0, 0); 2];
        for item in slice.drain(..) {
            let item: Reaped = item;
            let (objects, bytes) = &mut gone[item.kind()];
            *objects += 1;
            *bytes += item.bytes;
            // Diagnostics (`LARP_SLOW_ZONES`): what took long to let go.
            let looked = larp_tracy::recording().then(|| (std::time::Instant::now(), item.told(), item.bytes));
            item.let_go();
            if let Some((started, what, bytes)) = looked
                && started.elapsed().as_micros() >= 3_000
            {
                let ms = started.elapsed().as_secs_f64() * 1e3;
                tracing::info!(ms = format_args!("{ms:.1}"), %what, kb = bytes >> 10, "reaper: slow to let go");
            }
        }
        {
            let mut backlog = lock(&BACKLOG);
            for ((objects, bytes), (n, freed)) in backlog.waiting.iter_mut().zip(gone) {
                *objects -= n;
                *bytes -= freed;
            }
        }
        std::thread::yield_now();
    }
}

/// Drop fence-complete resources on the worker whenever its backlog has
/// room. A full backlog or unavailable worker falls back to dropping here.
pub(crate) fn reap(items: Vec<Reaped>) {
    reap_within(items, Limits::current());
}

/// Whether the worker has dropped every resource given to [`reap`] so far.
pub(crate) fn reaped() -> bool {
    lock(&BACKLOG).waiting[0].0 == 0
}

/// `objects` (about `bytes` each of host memory) are done with: dropped, in
/// order, on the reaper. The driver takes tens of microseconds to free one
/// buffer, and a burst of them held the recording thread that reset a list,
/// or the thread that lands submissions, for 30 to 90 ms with the whole
/// frame waiting on it. With `LARP_OPT_RELEASE_HELD` off they drop here.
pub(crate) fn hand_over<T: Send + 'static>(objects: Vec<(T, u64)>) {
    if objects.is_empty() || !release_held() {
        return;
    }
    let items = objects.into_iter().map(|(object, bytes)| Reaped {
        what: Dropped::Whole(Box::new(object), std::any::type_name::<T>()),
        bytes,
    });
    reap_within(items.collect(), Limits::HANDED);
}

fn reap_within(items: Vec<Reaped>, limits: Limits) {
    static STARTED: OnceLock<bool> = OnceLock::new();
    if !*STARTED.get_or_init(|| {
        std::thread::Builder::new()
            .name("larp-reaper".into())
            .spawn(reaper)
            .inspect_err(
                |e| tracing::warn!(error = %e, "could not start the D3D12 resource reaper"),
            )
            .is_ok()
    }) {
        return;
    }
    let mut overflow = Vec::new();
    let mut backlog = lock(&BACKLOG);
    for item in items {
        // Past the watermark: dropped here, as without the worker.
        let (objects, bytes) = &mut backlog.waiting[item.kind()];
        if !limits.admits(*objects, *bytes, item.bytes) {
            overflow.push(item);
            continue;
        }
        *objects += 1;
        *bytes += item.bytes;
        backlog.pending.push_back(item);
    }
    let wake = !backlog.pending.is_empty();
    drop(backlog);
    if wake {
        WAKE.notify_one();
    }
    drop(overflow);
}

#[cfg(test)]
mod reap_tests {
    use super::{Limits, opts_out};

    #[test]
    fn opt_out_values_turn_default_on_options_off() {
        for off in ["0", "off", "OFF", "false", "False", "no", "NO", " 0 ", "off\t"] {
            assert!(opts_out(off), "{off:?}");
        }
        for on in ["1", "on", "true", "yes", "", "2"] {
            assert!(!opts_out(on), "{on:?}");
        }
    }

    #[test]
    fn handed_over_objects_drop_whole_in_order_off_the_caller() {
        struct Probe(usize, std::sync::mpsc::Sender<(usize, std::thread::ThreadId)>);
        impl Drop for Probe {
            fn drop(&mut self) {
                let _ = self.1.send((self.0, std::thread::current().id()));
            }
        }
        let (tx, rx) = std::sync::mpsc::channel();
        super::hand_over((0..200).map(|i| (Probe(i, tx.clone()), 1)).collect());
        for i in 0..200 {
            let (n, thread) = rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
            assert_eq!(n, i);
            assert_ne!(thread, std::thread::current().id());
        }
    }

    #[test]
    fn bounded_reap_takes_64_and_spills_past_12288_objects_or_64_mib() {
        let b = Limits::BOUNDED;
        assert_eq!((b.slice, b.objects, b.bytes), (64, 12_288, 64 << 20));
        assert!(b.admits(0, 0, 0));
        assert!(b.admits(4096, 0, 1), "an ADS burst past the old watermark still waits");
        assert!(b.admits(12_287, 0, 1));
        assert!(!b.admits(12_288, 0, 0), "the object watermark spills inline");
        assert!(b.admits(10, (64 << 20) - 16, 16));
        assert!(!b.admits(10, (64 << 20) - 16, 17), "the byte watermark spills inline");
        assert!(!b.admits(0, 64 << 20, 1));
        // An object larger than the whole budget never waits for the worker.
        assert!(!b.admits(0, 0, (64 << 20) + 1));
        // What recording and landing threads let go has more room.
        let h = Limits::HANDED;
        assert!(h.admits(12_287, 64 << 20, 64 << 20) && !h.admits(12_288, 0, 0));
        assert!(!h.admits(0, 512 << 20, 1));
        // The earlier limits are kept for the opt-out.
        let w = Limits::WIDE;
        assert!(w.admits(12_288, 0, 0) && !w.admits(16_384, 0, 0));
        assert!(w.slice > b.slice);
    }
}
