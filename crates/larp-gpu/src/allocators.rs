//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! Under Wine, vkd3d-proton retains command buffers across resets. RADV
//! can keep each buffer's peak allocation in VRAM. Over a long session,
//! heavy lists eventually grow every allocator in the pool. Release an
//! idle allocator after 600 resets on Wine or 512 on native Windows,
//! at most once per frame, to bound that high-water mark on both drivers.
//! On native Windows only where memory is short ([`spares_none`]): an
//! allocator made anew has no memory, and the driver asks the graphics
//! kernel for it piece by piece in the middle of recordings, under a lock
//! every other recording waits at. With a nearly full card those requests
//! took 20-50 ms each, several times a minute (2026-12-21).
//! ([`prewarm`] has the driver ask for most of it before the title starts.)
//! `LARP_ALLOCATOR_RETIRE` (formerly `LARP_ALLOCATOR_RESETS`) overrides either default, with zero disabling
//! age and spike retirement. A separate per-kind limit bounds the idle
//! stacks across workers. Each worker keeps one idle allocator per kind
//! locally. Surplus returns are available to any worker of that kind.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is kept for the next
//! thread that needs one. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::{RefCell, UnsafeCell};
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, OnceLock, Weak};

use smallvec::SmallVec;
use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: direct lists, copy queue lists, and compute queue lists.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 3] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
];

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    /// Only the owning Taken starts recordings. Any thread can close one.
    recording: AtomicBool,
    pins: Pins,
    /// Single writer (the recording thread), read by the last pin.
    lists: AtomicU32,
    /// Its resets since it was made ([`retire_after`]).
    resets: AtomicU32,
    state: UnsafeCell<Checkout>,
}

// SAFETY: one thread owns the checkout and starts recordings. Release
// on close pairs with Acquire on reuse. The final pin alone can recycle
// the allocator, after both the owner and every list have let go.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

/// One pin for the owning Taken (if any), plus one per live list.
/// Only the owner adds pins, while still holding its own. This keeps the
/// checkout metadata off both the per-list claim and ordinary landing paths.
#[derive(Default)]
struct Pins(AtomicUsize);

impl Pins {
    fn start(&self, taken: bool) {
        debug_assert_eq!(self.0.load(Relaxed), 0);
        self.0.store(1 + usize::from(taken), Relaxed);
    }

    fn add_list(&self) {
        let prev = self.0.fetch_add(1, Relaxed);
        debug_assert!(prev > 0);
    }

    fn release(&self) -> bool {
        if self.0.fetch_sub(1, Release) != 1 {
            return false;
        }
        std::sync::atomic::fence(Acquire);
        true
    }
}

#[derive(Default)]
struct Checkout {
    home: Option<Weak<Pool>>,
    frame: Option<u64>,
}

impl Pooled {
    fn begin_list(&self) -> bool {
        // No competing opener: the allocator is in exactly one TLS stack.
        if self.recording.load(Acquire) {
            return false;
        }
        self.recording.store(true, Relaxed);
        self.pins.add_list();
        self.lists.store(self.lists.load(Relaxed).saturating_add(1), Relaxed);
        holds_one_more();
        true
    }

    fn recycle(self: Arc<Self>) {
        // SAFETY: the last pin acquired every prior release, including
        // the owner's. The next checkout cannot start until free publishes.
        let home = unsafe { (*self.state.get()).home.take() };
        let lists = self.lists.load(Relaxed);
        free(self, home, lists);
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        HELD[0].fetch_sub(u64::from(*self.lists.get_mut()), Relaxed);
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    // Always present until Drop moves the lease's reference into the pool.
    pooled: Option<Arc<Pooled>>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            self.pooled.as_ref().unwrap().recording.store(false, Release);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let pooled = self.pooled.take().unwrap();
        if *self.recording.get_mut() {
            pooled.recording.store(false, Release);
        }
        if pooled.pins.release() {
            pooled.recycle();
        }
    }
}

// GPL-3.0-or-later adaptation from larp-more-better v0.6.1, allocators.rs.
// Keep affine LIFO reuse and the per-kind limits across all workers, with
// Tequila's three queues, lazy reset, recording claim and retirement pacing.
fn affine() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_ALLOCATOR_AFFINE"))
}

#[derive(Clone, Copy)]
struct PoolLimits {
    spike_lists: u32,
    idle: usize,
}

fn pool_limits() -> PoolLimits {
    static LIMITS: OnceLock<PoolLimits> = OnceLock::new();
    *LIMITS.get_or_init(|| {
        if crate::optimization("LARP_ALLOCATOR_POOL_OPT") {
            PoolLimits { spike_lists: 512, idle: 96 }
        } else {
            PoolLimits { spike_lists: 64, idle: 24 }
        }
    })
}

struct Idle<T> {
    item: T,
    needs_reset: bool,
}

const EMPTY: u8 = 0;
const BUSY: u8 = 1;
const FULL: u8 = 2;

/// A claim never spans driver work, a drop, or a second claim. On contention
/// producers spill to another slot and consumers keep looking.
struct Slot<T> {
    state: AtomicU8,
    value: UnsafeCell<Option<Idle<T>>>,
}

// SAFETY: only a successful transition to BUSY accesses value. Release
// publishes the result to the next Acquire claim. Items move across threads.
unsafe impl<T: Send> Sync for Slot<T> {}

impl<T> Slot<T> {
    fn new() -> Self {
        Self { state: AtomicU8::new(EMPTY), value: UnsafeCell::new(None) }
    }

    fn offer(&self, entry: Idle<T>, affine: bool) -> Option<Idle<T>> {
        let state = self.state.load(Relaxed);
        if state == BUSY || (!affine && state == FULL)
            || self.state.compare_exchange(state, BUSY, Acquire, Relaxed).is_err()
        {
            return Some(entry);
        }
        // SAFETY: exclusive BUSY claim. Keep a ready local over a lazy
        // return, otherwise prefer the latest and pass on the old entry.
        let slot = unsafe { &mut *self.value.get() };
        let surplus = if entry.needs_reset && slot.as_ref().is_some_and(|old| !old.needs_reset) {
            Some(entry)
        } else {
            slot.replace(entry)
        };
        self.state.store(FULL, Release);
        surplus
    }

    fn take(&self) -> Option<Idle<T>> {
        if self.state.load(Relaxed) != FULL || self.state.compare_exchange(FULL, BUSY, Acquire, Relaxed).is_err() {
            return None;
        }
        // SAFETY: exclusive BUSY claim on a published value.
        let entry = unsafe { (*self.value.get()).take() };
        self.state.store(EMPTY, Release);
        entry
    }
}

struct FreeList<'a, T> {
    slots: SmallVec<[Slot<T>; 1]>,
    // A hint only. Racing publishers and consumers may change the order,
    // but each slot independently transfers exactly one reservation.
    newest: AtomicUsize,
    idle: &'a AtomicUsize,
}

impl<'a, T> FreeList<'a, T> {
    fn new(idle: &'a AtomicUsize) -> Self {
        Self::ring(idle, 1)
    }

    fn ring(idle: &'a AtomicUsize, capacity: usize) -> Self {
        let slots = (0..capacity).map(|_| Slot::new()).collect();
        Self { slots, newest: AtomicUsize::new(0), idle }
    }

    fn publish(&self, mut entry: Idle<T>, cap: usize) {
        // The shared ring covers the entire kind's cap. Our reservation
        // guarantees a vacancy, even counting in-progress claims. A miss
        // means another worker moved the vacancy behind our scan.
        debug_assert!(self.slots.len() >= cap);
        loop {
            let start = self.newest.load(Relaxed) + 1;
            for i in (start..self.slots.len()).chain(0..start) {
                match self.slots[i].offer(entry, false) {
                    None => {
                        self.newest.store(i, Relaxed);
                        return;
                    }
                    Some(rest) => entry = rest,
                }
            }
        }
    }

    fn put(&self, item: T, cap: usize, lazy: bool, reset: impl FnOnce(&T)) {
        self.put_with_overflow(item, cap, lazy, reset, None);
    }

    fn put_with_overflow(&self, item: T, cap: usize, lazy: bool, reset: impl FnOnce(&T), overflow: Option<&Self>) {
        // Reserve before driver work and publication. Independent workers
        // cannot overshoot this kind's shared cap, even on simultaneous returns.
        if self.idle.fetch_update(Relaxed, Relaxed, |n| (n < cap).then_some(n + 1)).is_err() {
            return;
        }
        if !lazy {
            reset(&item);
        }
        let entry = Idle { item, needs_reset: lazy };
        if let Some(shared) = overflow {
            debug_assert!(std::ptr::eq(self.idle, shared.idle));
            if let Some(surplus) = self.slots[0].offer(entry, true) {
                shared.publish(surplus, cap);
            }
        } else {
            self.publish(entry, cap);
        }
    }

    fn take_affine(&self, shared: &Self, mut reset: impl FnMut(&T)) -> Option<T> {
        self.take(&mut reset).or_else(|| shared.take(reset))
    }

    fn take(&self, reset: impl FnOnce(&T)) -> Option<T> {
        let entry = if self.slots.len() == 1 {
            self.slots[0].take()
        } else {
            // Reservations cover local and shared slots. Zero lets us skip
            // the whole ring. A concurrent return can serve the next take.
            if self.idle.load(Relaxed) == 0 {
                return None;
            }
            let end = self.newest.load(Relaxed) + 1;
            (0..end).rev().chain((end..self.slots.len()).rev()).find_map(|i| {
                let entry = self.slots[i].take()?;
                self.newest.store(if i == 0 { self.slots.len() - 1 } else { i - 1 }, Relaxed);
                Some(entry)
            })
        };
        let Idle { item, needs_reset } = entry?;
        self.idle.fetch_sub(1, Relaxed);
        if needs_reset {
            reset(&item);
        }
        Some(item)
    }
}

impl<T> Drop for FreeList<'_, T> {
    fn drop(&mut self) {
        // Last strong reference, including any landing that upgraded a
        // weak home just before thread exit. Nothing can publish after this.
        let held = self.slots.iter().filter(|s| s.state.load(Relaxed) == FULL).count();
        self.idle.fetch_sub(held, Relaxed);
    }
}

type Pool = FreeList<'static, Arc<Pooled>>;
static IDLE: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static FREE: std::sync::LazyLock<[Pool; 3]> = std::sync::LazyLock::new(|| {
    IDLE.each_ref().map(|idle| Pool::ring(idle, pool_limits().idle))
});

/// Defer driver work on callers that may be recording. The threads that land
/// submissions and reap what they held record nothing (`crate::host`'s lander,
/// host/submit_workers.rs, host/completion_reaper.rs): they reset at once, for
/// an allocator that waits for its reset keeps the driver's command memory of
/// every list it had, and what the pool then lacks a recording thread asks the
/// graphics kernel for. A caller fallback still defers reset.
fn lazy_reset() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_ALLOCATOR_LAZY_RESET")) && !REAPS.get()
}

thread_local! {
    /// This thread is a reaper: it records nothing.
    static REAPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// This thread only lands submissions or lets go of what they held.
pub(crate) fn on_a_reaper() {
    REAPS.set(true);
}

/// Lists opened on allocators not reset since, and the most of them at once:
/// what NVIDIA's driver holds command memory for ([`prewarm`]).
static HELD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn holds_one_more() {
    HELD[1].fetch_max(HELD[0].fetch_add(1, Relaxed) + 1, Relaxed);
}

/// The lists whose command memory is held, the most at once since the last
/// call, and the allocators alive.
pub(crate) fn held() -> [u64; 3] {
    let now = HELD[0].load(Relaxed);
    [now, HELD[1].swap(now, Relaxed), COUNTS[ALIVE].load(Relaxed)]
}

/// About fifteen seconds for an allocator reset every frame at 40 FPS.
const RETIRE_AFTER_WINE: u32 = 600;
const RETIRE_AFTER_NATIVE: u32 = 512;

fn retirement_limit(asked: Option<&str>, wine: bool) -> u32 {
    asked.and_then(|s| s.trim().parse().ok()).unwrap_or(if wine { RETIRE_AFTER_WINE } else { RETIRE_AFTER_NATIVE })
}

/// The resets after which an allocator is due, and whether it goes then
/// however much memory there is. A zero limit disables retirement.
fn retire_after() -> (u32, bool) {
    static AFTER: OnceLock<(u32, bool)> = OnceLock::new();
    *AFTER.get_or_init(|| {
        let asked = std::env::var("LARP_ALLOCATOR_RETIRE").or_else(|_| std::env::var("LARP_ALLOCATOR_RESETS")).ok();
        let wine = crate::host::on_wine();
        let after = retirement_limit(asked.as_deref(), wine);
        let always = wine || asked.is_some_and(|s| s.trim().parse::<u32>().is_ok());
        if after != 0 {
            tracing::info!(
                always,
                "command allocators: each is released after {after} resets, one a frame at most, so the host driver \
                 gives back the command buffers it keeps for it; unless `always`, only where RAM or the card's memory is \
                 short (LARP_ALLOCATOR_RETIRE; 0 keeps them for good)"
            );
        }
        (after, always)
    })
}

/// Whether a due allocator is released: `always`, or where RAM is short or
/// the card's budget is a small one.
fn spares_none(always: bool, low_ram: bool, tight: impl FnOnce() -> bool) -> bool {
    always || low_ram || tight()
}

/// The frame an allocator was last retired in: one a frame at most, so the
/// release of its command buffers is no hitch.
static RETIRED_AT: AtomicU64 = AtomicU64::new(u64::MAX);

fn claim_retirement(last: &AtomicU64, frame: u64) -> bool {
    // A delayed thread with an older frame must not reopen the current one.
    last.fetch_update(Relaxed, Relaxed, |prev| (prev == u64::MAX || prev < frame).then_some(frame)).is_ok()
}

/// Whether `pooled`, with no lease and no thread, is to be released now
/// rather than reset and kept.
fn retires(pooled: &Pooled, spiked: bool) -> bool {
    let (after, always) = retire_after();
    if after == 0 {
        return false;
    }
    // Only free() can reach this allocator here. A due allocator that
    // misses this frame's slot stays due without growing the counter.
    let resets = pooled.resets.load(Relaxed);
    if resets < after {
        pooled.resets.store(resets + 1, Relaxed);
        if !spiked {
            return false;
        }
    }
    spares_none(always, crate::heaps::low_ram(), crate::cardmem::tight_budget)
        && claim_retirement(&RETIRED_AT, crate::queue::presented())
}

/// Pools an allocator no lease and no thread holds,
/// or lets it go where it is due ([`retires`]).
/// (Nothing else can reach it: no thread takes it, no list is on it.)
fn free(pooled: Arc<Pooled>, home: Option<Weak<Pool>>, lists: u32) {
    let limits = pool_limits();
    if retires(&pooled, lists > limits.spike_lists) {
        // Every list recorded from it has landed (no lease is out), which is
        // all D3D12 asks before an allocator's release. The last reference
        // goes with `pooled` here or with the lease that called.
        COUNTS[RETIRED].fetch_add(1, Relaxed);
        return;
    }
    let shared = &FREE[pooled.kind];
    if let Some(home) = home {
        if let Some(pool) = home.upgrade() {
            pool.put_with_overflow(pooled, limits.idle, lazy_reset(), reset, Some(shared));
        }
    } else if !affine() {
        // A list opened during TLS teardown has no home and dies with it in affine mode.
        shared.put(pooled, limits.idle, lazy_reset(), reset);
    }
}

fn reset(pooled: &Arc<Pooled>) {
    debug_assert!(!pooled.recording.load(Relaxed));
    let _driver = larp_tracy::zone!("driver: a command allocator reset");
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    HELD[0].fetch_sub(u64::from(pooled.lists.swap(0, Relaxed)), Relaxed);
    COUNTS[RESET].fetch_add(1, Relaxed);
}

/// A thread's allocators for the frame, by kind.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 3],
    homes: [Option<Arc<Pool>>; 3],
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_pin_recycles_once_across_frame_and_landing_races() {
        let pins = Pins::default();
        pins.start(false);
        assert!(pins.release());
        pins.start(true);
        let winners = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..260 {
                pins.add_list();
            }
            for _ in 0..3 {
                scope.spawn(|| {
                    for _ in 0..87 {
                        if pins.release() {
                            winners.fetch_add(1, Relaxed);
                        }
                    }
                });
            }
            if pins.release() {
                winners.fetch_add(1, Relaxed);
            }
        });
        assert_eq!(winners.load(Relaxed), 1);
        pins.start(true);
        assert!(!pins.release());
        assert!(pins.release());
    }

    #[test]
    fn affine_slot_recycles_inline() {
        let idle = AtomicUsize::new(0);
        let pool = FreeList::new(&idle);
        for i in 0..260 {
            pool.put(i, 1, true, |_| unreachable!());
            assert!(!pool.slots.spilled());
            assert_eq!(pool.take(|_| {}), Some(i));
        }
    }

    #[test]
    fn reset_once_outside_the_claim_and_only_on_demand_when_lazy() {
        for lazy in [false, true] {
            let idle = AtomicUsize::new(0);
            let pool = FreeList::ring(&idle, 96);
            let mut reset = Vec::new();
            let mut driver = |item: &usize| {
                assert!(pool.slots.iter().all(|s| s.state.load(Relaxed) != BUSY));
                reset.push(*item);
            };
            for i in 0..50 {
                pool.put(i, 96, lazy, &mut driver);
            }
            assert_eq!(reset.len(), if lazy { 0 } else { 50 });
            for i in (0..50).rev() {
                let item = pool.take(|item| {
                    assert!(pool.slots.iter().all(|s| s.state.load(Relaxed) != BUSY));
                    reset.push(*item);
                });
                assert_eq!(item, Some(i));
                assert!(reset.contains(&i));
            }
            assert_eq!(reset.len(), 50);
            assert_eq!(pool.take(|_| panic!("empty pool")), None);
        }
    }

    #[test]
    fn affine_stacks_share_capacity_and_release_it_after_the_last_landing() {
        let idle = AtomicUsize::new(0);
        let home = Arc::new(FreeList::ring(&idle, 2));
        let other = FreeList::ring(&idle, 2);
        let weak = Arc::downgrade(&home);
        home.put(1, 2, true, |_| unreachable!());
        other.put(2, 2, true, |_| unreachable!());
        home.put(3, 2, false, |_| panic!("no reset on overflow"));
        assert_eq!(idle.load(Relaxed), 2);
        assert_eq!(other.take(|_| {}), Some(2));
        assert_eq!(other.take(|_| {}), None);
        let landing = weak.upgrade().unwrap();
        drop(home);
        landing.put(4, 2, true, |_| unreachable!());
        assert_eq!(idle.load(Relaxed), 2);
        drop(landing);
        assert!(weak.upgrade().is_none());
        assert_eq!(idle.load(Relaxed), 0);
    }

    #[test]
    fn affine_burst_prefers_ready_local_and_shares_surplus_without_double_reset() {
        let idle = AtomicUsize::new(0);
        let local = FreeList::new(&idle);
        let shared = FreeList::ring(&idle, 3);
        let other = FreeList::new(&idle);
        let mut resets = Vec::new();
        for (item, lazy) in [(1, false), (2, false), (3, true)] {
            local.put_with_overflow(
                item,
                3,
                lazy,
                |item| {
                    assert!(local.slots.iter().all(|s| s.state.load(Relaxed) != BUSY));
                    assert!(shared.slots.iter().all(|s| s.state.load(Relaxed) != BUSY));
                    resets.push(*item);
                },
                Some(&shared),
            );
        }
        assert_eq!(idle.load(Relaxed), 3);
        assert_eq!(resets, [1, 2]);
        let mut driver = |item: &usize| resets.push(*item);
        assert_eq!(local.take_affine(&shared, &mut driver), Some(2));
        assert_eq!(local.take(&mut driver), None);
        assert_eq!(other.take_affine(&shared, &mut driver), Some(3));
        assert_eq!(other.take_affine(&shared, &mut driver), Some(1));
        assert_eq!(resets, [1, 2, 3]);
        assert_eq!(idle.load(Relaxed), 0);
    }

    #[test]
    fn concurrent_affine_spills_share_one_reservation_per_idle_allocator() {
        for cap in [24, 96] {
            let idle = AtomicUsize::new(0);
            let shared = FreeList::ring(&idle, cap);
            let stacks: [_; 8] = std::array::from_fn(|_| FreeList::new(&idle));
            std::thread::scope(|scope| {
                for stack in &stacks {
                    let shared = &shared;
                    scope.spawn(move || {
                        for i in 0..28 {
                            stack.put_with_overflow(i, cap, true, |_| unreachable!(), Some(shared));
                        }
                    });
                }
            });
            assert_eq!(idle.load(Relaxed), cap);
            let surplus = shared.slots.iter().filter(|s| s.state.load(Relaxed) == FULL).count();
            assert!(surplus >= cap - stacks.len());
            drop(stacks);
            assert_eq!(idle.load(Relaxed), surplus);
            drop(shared);
            assert_eq!(idle.load(Relaxed), 0);
        }
    }

    #[test]
    fn ring_wraps_and_hands_off_each_reset_once_between_workers() {
        let idle = AtomicUsize::new(0);
        let ring = FreeList::ring(&idle, 24);
        let resets = AtomicUsize::new(0);
        let takes = AtomicUsize::new(0);
        let reset = |_: &usize| {
            resets.fetch_add(1, Relaxed);
        };
        ring.newest.store(21, Relaxed);
        for id in 0..12 {
            ring.put(id, 24, true, reset);
        }
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for i in 0..267 {
                        if let Some(id) = ring.take(reset) {
                            takes.fetch_add(1, Relaxed);
                            ring.put(id, 24, i % 2 == 0, reset);
                        }
                    }
                });
            }
        });
        let mut remaining = std::iter::from_fn(|| ring.take(reset)).collect::<Vec<_>>();
        remaining.sort_unstable();
        assert_eq!(remaining, (0..12).collect::<Vec<_>>());
        assert_eq!(resets.load(Relaxed), takes.load(Relaxed) + 12);
        assert_eq!(idle.load(Relaxed), 0);
    }

    #[test]
    fn simultaneous_retirement_candidates_share_one_slot_each_frame() {
        let last = AtomicU64::new(u64::MAX);
        for frame in 1..=3 {
            let winners = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..8 {
                    scope.spawn(|| {
                        if claim_retirement(&last, frame) {
                            winners.fetch_add(1, Relaxed);
                        }
                    });
                }
            });
            assert_eq!(winners.load(Relaxed), 1);
            assert!(!claim_retirement(&last, frame - 1));
        }
    }

    #[test]
    fn concurrent_returns_do_not_exceed_the_shared_idle_limit() {
        let idle = AtomicUsize::new(0);
        let stacks: [_; 8] = std::array::from_fn(|_| FreeList::ring(&idle, 96));
        std::thread::scope(|scope| {
            for stack in &stacks {
                scope.spawn(move || {
                    for i in 0..32 {
                        stack.put(i, 96, true, |_| unreachable!());
                    }
                });
            }
        });
        assert_eq!(idle.load(Relaxed), 96);
        drop(stacks);
        assert_eq!(idle.load(Relaxed), 0);
    }

    #[test]
    fn retirement_is_bounded_on_both_platforms_and_respects_explicit_limits() {
        assert_eq!(retirement_limit(None, false), 512);
        assert_eq!(retirement_limit(Some("invalid"), false), 512);
        assert_eq!(retirement_limit(Some(" 0 "), false), 0);
        assert_eq!(retirement_limit(None, true), 600);
        assert_eq!(retirement_limit(Some(" 0 "), true), 0);
        assert_eq!(retirement_limit(Some("12"), false), 12);
        assert_eq!(retirement_limit(Some("invalid"), true), 600);
    }

    #[test]
    fn command_memory_ahead_is_for_pcs_with_ram_to_spare() {
        let of = |gib: u64| lists_ahead(Some(gib << 30));
        assert_eq!((lists_ahead(None), of(4), of(11)), (0, 0, 0));
        assert_eq!((of(12), of(23), of(24), of(100)), (800, 800, 3_000, 3_000));
        assert!([800, 3_000].iter().all(|n: &u32| n.is_multiple_of(AHEAD_EACH)));
    }

    #[test]
    fn a_due_allocator_stays_where_there_is_memory_unless_asked_otherwise() {
        assert!(!spares_none(false, false, || false));
        assert!(spares_none(false, true, || false));
        assert!(spares_none(false, false, || true));
        assert!(spares_none(true, false, || unreachable!("asked for: no look at the card")));
    }

    #[test]
    fn retirement_allows_one_release_per_frame_even_with_late_callers() {
        let last = AtomicU64::new(u64::MAX);
        assert!(claim_retirement(&last, 0));
        assert!(!claim_retirement(&last, 0));
        assert!(claim_retirement(&last, 2));
        assert!(!claim_retirement(&last, 1));
        assert!(!claim_retirement(&last, 2));
        assert!(claim_retirement(&last, 3));
    }

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out can be pooled.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                if pooled.pins.release() {
                    pooled.recycle();
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        // Avoid resetting idle allocators just to destroy them on exit.
        self.homes = [None, None, None];
        self.let_go();
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const {
        RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new(), Vec::new()], homes: [None, None, None] })
    };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let found = taken.by_kind[kind].iter().rev().find(|p| p.begin_list()).cloned();
            match found {
                Some(p) => Ok(p),
                None => {
                    if affine() {
                        taken.homes[kind].get_or_insert_with(|| Arc::new(Pool::new(&IDLE[kind])));
                    }
                    let p = take(kind, frame, true, taken.homes[kind].as_ref())?;
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            take(kind, frame, false, None)
        })?;
    let lease = Lease { pooled: Some(pooled), recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.as_ref().unwrap().allocator)?;
    Ok((lease, made))
}

/// A reset allocator of `kind`, kept or made, taken by a thread (`taken`)
/// or by one list alone.
fn take(kind: usize, frame: u64, taken: bool, home: Option<&Arc<Pool>>) -> windows::core::Result<Arc<Pooled>> {
    let kept = match home {
        Some(pool) => pool.take_affine(&FREE[kind], reset),
        None if !affine() => FREE[kind].take(reset),
        None => None,
    };
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
            let _driver = larp_tracy::zone!("driver: a command allocator made");
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                recording: AtomicBool::new(false),
                pins: Pins::default(),
                lists: AtomicU32::new(0),
                resets: AtomicU32::new(0),
                state: UnsafeCell::default(),
            })
        }
    };
    debug_assert!(!pooled.recording.load(Relaxed));
    pooled.recording.store(true, Relaxed);
    pooled.pins.start(taken);
    pooled.lists.store(1, Relaxed);
    holds_one_more();
    // SAFETY: new or exclusively removed from an idle slot with Acquire.
    // No other thread can receive a lease until this checkout returns.
    let state = unsafe { &mut *pooled.state.get() };
    state.home = home.map(Arc::downgrade);
    if state.frame != Some(frame) {
        state.frame = Some(frame);
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    Ok(pooled)
}

/// Lists whose command memory NVIDIA's driver takes before the title starts, by
/// the RAM that is free then, 0.2 MiB each: those of every frame on its way
/// hold theirs, 1,870 at the most on a quiet street, and a fight has more.
fn lists_ahead(free_ram: Option<u64>) -> u32 {
    match free_ram.map_or(0, |free| free >> 30) {
        0..12 => 0,
        12..24 => 800,
        _ => 3_000,
    }
}

/// The lists [`prewarm`] opens on each of its allocators.
const AHEAD_EACH: u32 = 5;

/// NVIDIA's driver has one pool of command memory for all allocators, in the
/// PC's memory: it asks the graphics kernel for 1 MiB more, enough for five
/// lists, whenever a list is opened and nothing is free in it, gets an
/// allocator's share back at its reset, whatever the kind of the next one, and
/// gives none of it up (621.14; measured). So
/// each time a scene had more lists on their way than any before, a thread that
/// recorded one waited for the kernel, up to 60 ms while playing. Here, on a
/// thread of its own before the title starts, as many lists are open at once as
/// a heavy scene has, and the driver has their memory from then on.
/// `LARP_COMMAND_MEMORY_AHEAD=0` leaves it to the scenes.
pub(crate) fn prewarm() {
    if !crate::optimization("LARP_COMMAND_MEMORY_AHEAD") || crate::host::on_wine() {
        return;
    }
    let work = || {
        let lists = lists_ahead(crate::host::available_physical_ram());
        let Some(host) = crate::host::host().filter(|h| lists != 0 && h.nr_adapter().is_some_and(|a| a.VendorId == 0x10de)) else { return };
        let start = std::time::Instant::now();
        // SAFETY: objects of this thread's own. No list is ever sent, and each
        // is closed before its allocator takes the next one or is reset.
        let made = unsafe {
            (|| -> windows::core::Result<u32> {
                let kind = KINDS[DIRECT];
                let first: ID3D12CommandAllocator = host.device.CreateCommandAllocator(kind)?;
                let list: ID3D12GraphicsCommandList = host.device.CreateCommandList(0, kind, &first, None)?;
                list.Close()?;
                let mut held = vec![first];
                let mut opened = 0;
                while opened < lists {
                    let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(kind)?;
                    for _ in 0..AHEAD_EACH {
                        list.Reset(&allocator, None)?;
                        list.Close()?;
                    }
                    opened += AHEAD_EACH;
                    held.push(allocator);
                }
                held.iter().try_for_each(|a| a.Reset())?;
                Ok(opened)
            })()
        };
        match made {
            Ok(lists) => tracing::info!(
                lists,
                ms = start.elapsed().as_millis() as u64,
                "command memory: the driver has it for this many lists ahead (LARP_COMMAND_MEMORY_AHEAD=0 leaves it to the scenes)"
            ),
            Err(error) => tracing::debug!(%error, "command memory: none ahead"),
        }
    };
    let _ = std::thread::Builder::new().name("larp-command-memory".into()).spawn(work);
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    let _zone = larp_tracy::zone!("command allocator: opened");
    open_with(kind, |allocator| {
        // The driver takes the card memory its commands go to here.
        let _driver = larp_tracy::zone!("driver: a command list reset");
        // SAFETY: a closed list of ours, onto an allocator of its type no
        // other list is recording on.
        unsafe { list.Reset(allocator, None) }
    })
    .map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    open_with(kind, |allocator| {
        let _driver = larp_tracy::zone!("driver: a command list made");
        // SAFETY: plain object creation, on an allocator of its type no other
        // list is recording on.
        unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) }
    })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    let _driver = larp_tracy::zone!("driver: a command list made");
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
const RETIRED: usize = 5;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); allocators alive; and, since the start, allocators
/// retired for age or peak usage ([`retires`]).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): host lists sent that hold no work
/// by `crate::host::HostList::untouched` (no draw, dispatch, copy, clear,
/// texture state or bottom-of-pipe write; barriers on no texture and state
/// alone do not count).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// A host list with no work by that measure was sent (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn sent_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = IDLE.iter().map(|count| count.load(Relaxed)).sum::<usize>();
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists sent that hold no work (no draw, dispatch, copy, clear, texture state or bottom-of-pipe write) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them idle, {} retired for age or peak usage since the start; host lists not sent as \
         they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        COUNTS[RETIRED].load(Relaxed),
        skipped as f64 / frames,
    );
}
