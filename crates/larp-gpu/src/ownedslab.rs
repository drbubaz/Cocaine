//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! **Where a copy goes.** A copy is placed in the first range that holds it
//! of a heap's free ranges, else at the heap's bump cursor (bytes never
//! placed before), trying the heap placed in last, then the older heaps
//! still alive, before a new heap is made. Every range handed out holds
//! zeroed bytes, as a committed buffer did: a heap is zeroed when it is
//! made, and a range given back is zeroed again before it is placed again
//! (the card's heaps by a copy from a buffer of zeros on a queue of our
//! own, [`Zeroer`]; the shared heaps, which the CPU maps, by the CPU at the
//! placing, [`shadow_buffer`]). A copy larger than [`LARGEST`] is committed
//! as before, and so is one whose heap or placement the host refuses.
//!
//! **When a range comes back.** Not when the copy is let go: a descriptor
//! slot keeps the buffer it views (`HostHeap::kept`) and a recorded list
//! keeps what it uses, past the copy. A placed buffer carries a small COM
//! object in its private data ([`Placed::attach`]) that the host releases
//! when it destroys the buffer, after every holder let go of it; that
//! release gives the range back to its heap's free list, where it is
//! coalesced with its neighbours. A buffer that could not carry one keeps
//! its range for good. Reuse is on by default (`LARP_COPY_SLAB_REUSE`, or
//! the older `LARP_SLAB_REUSE`: `on`; `auto` only zeroes and reuses card
//! ranges under pressure, VODKA v0.7.7 `41441a0` A1 removed that gate;
//! `off` disables tracking and reuse). A range comes back only once the
//! submissions in flight at its buffer's final release have finished
//! (`crate::host::retire`, VODKA `41441a0` F1), before it is zeroed.
//! Before reuse, one surviving 64 KiB copy
//! kept a whole 16 MiB heap and every range of it ("Copies" at 760 to 841
//! MB on long drives).
//!
//! **Card heaps by producer.** GPU-owned copies ([`place`]) and uploaded
//! ones ([`shadow_buffer`]) live in heaps of their own, of [`CARD_HEAP`]
//! bytes: their lifetimes differ, and one long-lived kind no longer pins the
//! other's heaps (VODKA v0.7.7 `f6426ea`, -448 MB of "Copies" at peak).
//!
//! **What heaps keep.** Each placed copy holds its heap (through its
//! buffer, `crate::poolheap::hold`, and its place here), and the heap made
//! last is held until another replaces it, so a heap goes with the last
//! copy in it. The bytes of the copies alive (`Counts::live`) and of the
//! heaps they keep (`Counts::kept`) are counted, and a heap is made only
//! while the heaps kept, with it, stay within twice the copies alive and
//! [`SLACK`] ([`may_grow`]). Past that a copy is committed on its own
//! until copies are let go.
//!
//! **8 GB cards** (VODKA v0.7.7 `f6426ea`, GPL-3.0-or-later). On a tight
//! card over its budget (`tight_over_budget`), the heap placed in last is not
//! kept past its last copy: it goes with it, as the older ones do. With
//! `LARP_COPY_SLAB_BUDGET=1` a new card heap is made only where the card's
//! memory allows its growth (`crate::cardmem::may_grow`); refusing one sends
//! each copy to a committed buffer of its own, which can cost more, so it is
//! opt-in. With `LARP_COPY_SLAB_BINS=1` card copies are placed by producer and
//! size class, each class in heaps of a few copies of its size (at most
//! 2 MiB, fewer the more the heaps kept hold unplaced, [`bin_capacity`]), so a
//! range given back fits the next copy of its class exactly. [`flush_zeros`]
//! moves the zeroing of ranges given back along without a placement.
//!
//! **Best fit and the sweep** (VODKA v0.8.0 `ownedslab.rs`, larp-more-better
//! v0.7.0 PR #219, GPL-3.0-or-later). A copy goes to the heap alive with the
//! fewest free bytes that holds it, so the emptier heaps drain and go with
//! their last copy instead of being kept by one survivor each ("Copies" at
//! 1.2 GB on a 12 GB card). [`sweep`] lets
//! empty spares go immediately during spill recovery, after a short idle
//! period under pressure, and after a longer one on smaller cards.
//! The heaps reserved (made or being made) are
//! counted for `crate::cardmem` ([`reserved`]), which prices their growth
//! since its last look at the card.
//!
//! **4 MiB card heaps on every card** (Tequila v0.4.4 Wave C; VODKA v0.7.7
//! `f6426ea`'s producer-segregated 4 MiB copy slabs, GPL-3.0-or-later). The
//! 8 MiB heaps VODKA v0.8.0 `reuse_capacity` made on cards over 12 GiB at
//! level 0 let one surviving copy keep twice the bytes ("Copies" at about
//! 1,500 MB on 16 GB cards against 759 MB in Tequila v0.4.0, whose card heaps
//! were 4 MiB). Placing in a heap made already costs microseconds whatever
//! its size, and the smaller heaps empty and go back sooner.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
    ID3D12Resource,
};

/// The bytes of a heap of the shared (system memory) copies.
const HEAP: u64 = 16 << 20;
/// The bytes of a card heap: four of the largest copies. Small heaps go
/// back with their last copy sooner (VODKA v0.7.7 `f6426ea`).
const CARD_HEAP: u64 = 4 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;
/// The most bytes one batch of [`Zeroer`] zeroes.
const ZERO_BATCH: u64 = 64 << 20;

/// The bytes of copies placed and alive, of the heaps that hold them (with
/// the one placed in now), of ranges given back and not zeroed yet, and of
/// the heaps reserved (`kept` and those being made).
// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (PR #219):
// the card's and the shared heaps' budgets on cache lines of their own.
#[derive(Default)]
#[repr(align(64))]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
    dirty: AtomicU64,
    reserved: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
    dirty: AtomicU64::new(0),
    reserved: AtomicU64::new(0),
};

/// A value on a cache line of its own, so the producers' locks do not
/// share one (larp-more-better v0.7.0 PR #219, GPL-3.0-or-later).
#[repr(align(64))]
struct CacheLine<T>(T);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The free ranges of a heap, `(offset, bytes)`, in order of offset, none
/// touching another (touching ones are merged).
#[derive(Default, Debug, Clone, PartialEq, Eq)]
struct FreeList {
    ranges: Vec<(u64, u64)>,
    bytes: u64,
}

impl FreeList {
    /// Gives `[at, at + len)` back, merged with the free ranges it touches.
    /// `false` (nothing changed) for a range that overlaps one free
    /// already: it would be handed out twice.
    fn give(&mut self, at: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = at.checked_add(len) else { return false };
        // Adjacent retirements in placement order extend the last range
        // directly while the lease holds the slab lock.
        if let Some((start, bytes)) = self.ranges.last_mut()
            && *start + *bytes == at
        {
            *bytes += len;
            self.bytes += len;
            return true;
        }
        let i = self.ranges.partition_point(|&(a, _)| a < at);
        let before = i.checked_sub(1).map(|p| self.ranges[p]);
        if before.is_some_and(|(a, l)| a + l > at) || self.ranges.get(i).is_some_and(|&(a, _)| a < end) {
            return false;
        }
        let with_before = before.is_some_and(|(a, l)| a + l == at);
        let with_after = self.ranges.get(i).is_some_and(|&(a, _)| a == end);
        match (with_before, with_after) {
            (true, true) => {
                let (_, after) = self.ranges.remove(i);
                self.ranges[i - 1].1 += len + after;
            }
            (true, false) => self.ranges[i - 1].1 += len,
            (false, true) => self.ranges[i] = (at, self.ranges[i].1 + len),
            (false, false) => self.ranges.insert(i, (at, len)),
        }
        self.bytes += len;
        true
    }

    /// The first free range that holds `len` bytes from a multiple of
    /// `align` (a power of two): those bytes, taken out of it.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        if len == 0 || len > self.bytes {
            return None;
        }
        for i in 0..self.ranges.len() {
            let (a, l) = self.ranges[i];
            let end = a + l;
            let Some(start) = a.checked_next_multiple_of(align) else { continue };
            let Some(stop) = start.checked_add(len).filter(|&s| s <= end) else { continue };
            match (start > a, stop < end) {
                (false, false) => {
                    self.ranges.remove(i);
                }
                (true, false) => self.ranges[i] = (a, start - a),
                (false, true) => self.ranges[i] = (stop, end - stop),
                (true, true) => {
                    self.ranges[i] = (a, start - a);
                    self.ranges.insert(i + 1, (stop, end - stop));
                }
            }
            self.bytes -= len;
            return Some(start);
        }
        None
    }

    /// Whether [`Self::take`] would find `len` bytes from a multiple of
    /// `align`, taking nothing.
    fn holds(&self, len: u64, align: u64) -> bool {
        len != 0
            && len <= self.bytes
            && self.ranges.iter().any(|&(a, l)| {
                a.checked_next_multiple_of(align)
                    .and_then(|start| start.checked_add(len))
                    .is_some_and(|stop| stop <= a + l)
            })
    }

    /// Whole free ranges from the first, about `most` bytes of them (one at
    /// least, if any), taken out.
    fn take_front(&mut self, most: u64) -> smallvec::SmallVec<[(u64, u64); 4]> {
        if self.bytes <= most {
            self.bytes = 0;
            return self.ranges.drain(..).collect();
        }
        let mut sum = 0;
        let n = self
            .ranges
            .iter()
            .take_while(|&&(_, l)| {
                if sum != 0 && sum + l > most {
                    return false;
                }
                sum += l;
                true
            })
            .count();
        self.bytes -= sum;
        self.ranges.drain(..n).collect()
    }

    /// The last free range if it ends at `end`: taken out, its start.
    fn take_ending_at(&mut self, end: u64) -> Option<u64> {
        let &(a, l) = self.ranges.last().filter(|&&(a, l)| a + l == end)?;
        self.ranges.pop();
        self.bytes -= l;
        Some(a)
    }
}

/// What a placement may be given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Want {
    /// Only bytes never placed before, even if a previous batch finished.
    Fresh,
    /// Zeroed bytes only: the card's heaps, which no CPU maps.
    Zeroed,
    /// Also a range given back and not zeroed (`dirty`): the caller zeroes
    /// it (the shared heaps, which the CPU maps, [`shadow_buffer`]).
    Any,
}

/// The ranges of a heap of `capacity` bytes: never placed (from `next`
/// on), given back and zeroed since (`clean`), given back with a gone
/// copy's bytes (`dirty`), and being zeroed (`zeroing` bytes, [`Zeroer`]).
#[derive(Debug)]
struct Free {
    next: u64,
    clean: FreeList,
    dirty: FreeList,
    zeroing: u64,
    capacity: u64,
}

impl Default for Free {
    fn default() -> Self {
        Free { next: 0, clean: FreeList::default(), dirty: FreeList::default(), zeroing: 0, capacity: HEAP }
    }
}

impl Free {
    /// A range of `bytes` (a multiple of [`ALIGN`]): its offset, and whether
    /// it holds a gone copy's bytes.
    fn take(&mut self, bytes: u64, want: Want) -> Option<(u64, bool)> {
        if want != Want::Fresh {
            if let Some(at) = self.clean.take(bytes, ALIGN) {
                return Some((at, false));
            }
            // A smaller clean tail can extend into unused space. Only
            // fold it into the cursor when we can consume all of it.
            if let Some(&(at, len)) = self.clean.ranges.last()
                && at + len == self.next
                && let Some((start, end)) = fit_in(at, bytes, self.capacity)
            {
                self.clean.take_ending_at(self.next);
                self.next = end;
                return Some((start, false));
            }
        }
        if let Some((at, end)) = fit_in(self.next, bytes, self.capacity) {
            self.next = end;
            return Some((at, false));
        }
        if want == Want::Any
            && let Some(at) = self.dirty.take(bytes, ALIGN)
        {
            return Some((at, true));
        }
        None
    }

    /// Whether [`Self::take`] would give `bytes`, taking nothing.
    fn holds(&self, bytes: u64, want: Want) -> bool {
        if want != Want::Fresh {
            if self.clean.holds(bytes, ALIGN) {
                return true;
            }
            if let Some(&(at, len)) = self.clean.ranges.last()
                && at + len == self.next
                && fit_in(at, bytes, self.capacity).is_some()
            {
                return true;
            }
        }
        fit_in(self.next, bytes, self.capacity).is_some() || (want == Want::Any && self.dirty.holds(bytes, ALIGN))
    }

    /// Rank by occupancy after checking eligibility with `holds`. A nearly
    /// empty slab awaiting zeroing can otherwise look exactly full and
    /// get pinned by one more small copy. Only `take` grants a range.
    fn slack(&self) -> u64 {
        self.capacity.saturating_sub(self.next) + self.clean.bytes + self.dirty.bytes + self.zeroing
    }

    /// Keep zeroed ranges separate from never-placed bytes when pressure falls.
    fn zeroed(&mut self, at: u64, len: u64) {
        self.zeroing = self.zeroing.saturating_sub(len);
        self.clean.give(at, len);
    }
}

/// A heap copies are placed in, of `H` (a host heap; a stand-in in the
/// tests), and its ranges. It holds `capacity` bytes of `Counts::kept`
/// until it goes.
struct Slab<H> {
    heap: H,
    counts: &'static Counts,
    capacity: u64,
    free: Mutex<Free>,
    /// Upper bound on placeable bytes, including dirty and zeroing space.
    /// Shared with the weak index so full heaps need no upgrade or lock.
    /// Only allocation and a successful lease return change total slack.
    slack: Arc<AtomicU64>,
    /// When a copy was last placed in it (`crate::host::moment`), for [`sweep`].
    last_used: AtomicU64,
}

impl<H> Slab<H> {
    /// Publish the hint under the same lock as the free list. A concurrent
    /// return can only add space. Every grant still checks the actual ranges.
    fn take(&self, free: &mut Free, bytes: u64, want: Want) -> Option<(u64, bool)> {
        let range = free.take(bytes, want)?;
        self.slack.store(free.slack(), Relaxed);
        Some(range)
    }
}

impl<H> Drop for Slab<H> {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(self.capacity, Relaxed);
        self.counts.reserved.fetch_sub(self.capacity, Relaxed);
        let dirty = self.free.get_mut().unwrap_or_else(|e| e.into_inner()).dirty.bytes;
        if dirty != 0 {
            self.counts.dirty.fetch_sub(dirty, Relaxed);
        }
    }
}

/// A placed copy's range: given back to its heap's free list when dropped,
/// once its buffer is gone (`back`, [`Placed::attach`]); kept out for good
/// otherwise.
pub(crate) struct Lease<H> {
    slab: Arc<Slab<H>>,
    at: u64,
    bytes: u64,
    back: bool,
}

impl<H> Drop for Lease<H> {
    fn drop(&mut self) {
        if !self.back {
            return;
        }
        // Only this heap's own lock: this runs where the host destroys a
        // buffer, under whatever its caller holds.
        let mut free = lock(&self.slab.free);
        if free.dirty.give(self.at, self.bytes) {
            self.slab.counts.dirty.fetch_add(self.bytes, Relaxed);
            self.slab.slack.store(free.slack(), Relaxed);
        } else {
            drop(free);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::error!(at = self.at, bytes = self.bytes, "host copies: a range given back twice is kept out (said once)")
            });
        }
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and holds its heap until the copy is let go. Its range comes back once
/// the buffer placed there is destroyed ([`Placed::attach`]).
pub(crate) struct Placed<H = ID3D12Heap> {
    slab: Arc<Slab<H>>,
    bytes: u64,
    lease: Option<Lease<H>>,
    /// The range holds a gone copy's bytes: the caller zeroes it.
    dirty: bool,
}

impl<H> Drop for Placed<H> {
    fn drop(&mut self) {
        self.slab.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

impl<H> Placed<H> {
    /// The range's lease, to be dropped when the buffer placed there is
    /// destroyed (once).
    fn take_lease(&mut self) -> Option<Lease<H>> {
        let mut lease = self.lease.take()?;
        lease.back = true;
        Some(lease)
    }
}

/// Where in a heap of `capacity` bytes whose next free offset is `next` a
/// buffer of `size` bytes goes (the offset, and the next free one after
/// it); `None` if it does not fit.
fn fit_in(next: u64, size: u64, capacity: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= capacity).then_some((at, end))
}

/// [`fit_in`] a heap of [`HEAP`] bytes.
#[cfg(test)]
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    fit_in(next, size, HEAP)
}

/// Whether one more heap of `capacity` bytes may be made for a copy of
/// `size` bytes, with `live` bytes of copies alive and `kept` bytes of
/// heaps kept.
fn may_grow(live: u64, kept: u64, size: u64, capacity: u64) -> bool {
    kept.saturating_add(capacity)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// The size classes of copies ([`ALIGN`] steps up to [`LARGEST`]), for
/// `LARP_COPY_SLAB_BINS` (VODKA v0.7.7 `f6426ea`).
const CLASSES: usize = (LARGEST / ALIGN) as usize;

/// The bytes of a heap of one size class, for copies of `bytes` (a multiple of
/// [`ALIGN`], at most [`LARGEST`]) with `slack` bytes of the heaps kept not
/// placed: eight copies, four past 64 MiB of slack and two past 128 MiB, at
/// most 2 MiB (VODKA v0.7.7 `f6426ea`, adapted from likecrank-dotcom #2008).
fn bin_capacity(bytes: u64, slack: u64) -> u64 {
    let slots = if slack >= 128 << 20 {
        2
    } else if slack >= 64 << 20 {
        4
    } else {
        8
    };
    bytes * slots.min((2 << 20) / bytes).max(1)
}

/// How many bytes a heap [`Slabs`] makes holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sizing {
    /// Always these.
    Fixed(u64),
    /// By the copy's size class ([`bin_capacity`]).
    Bin,
}

impl Sizing {
    fn capacity(self, bytes: u64, slack: u64) -> u64 {
        match self {
            Self::Fixed(capacity) => capacity,
            Self::Bin => bin_capacity(bytes, slack),
        }
    }
}

/// The heaps copies are placed in: the one made last, held, and the older
/// ones while copies hold them.
struct Slabs<H> {
    counts: &'static Counts,
    /// The bytes of each heap made.
    sizing: Sizing,
    now: Option<Arc<Slab<H>>>,
    older: Vec<(Weak<Slab<H>>, Arc<AtomicU64>)>,
}

// A scan usually skips every full heap and retains only a few candidates.
type Deferred<H> = smallvec::SmallVec<[Arc<Slab<H>>; 4]>;

/// Adapted from VODKA #1644 (larpcity/larp #6276, VictoryX-dev/Revive #110).
/// A heap may call into the driver on final release, even if growth failed:
/// what the placement held of heaps is let go after the lock (`gone`). And
/// the heaps with ranges to zero, for [`Zeroer`] (`dirty`).
struct Placing<H> {
    placed: Option<(H, u64, Placed<H>)>,
    gone: Deferred<H>,
    dirty: Vec<Arc<Slab<H>>>,
}

impl<H: Clone> Slabs<H> {
    const fn new(counts: &'static Counts) -> Self {
        Self::with_capacity(counts, HEAP)
    }

    const fn with_capacity(counts: &'static Counts, capacity: u64) -> Self {
        Slabs { counts, sizing: Sizing::Fixed(capacity), now: None, older: Vec::new() }
    }

    /// The card's heaps, of [`CARD_HEAP`] bytes on every card.
    const fn card(counts: &'static Counts) -> Self {
        Self::with_capacity(counts, CARD_HEAP)
    }

    /// The heap placed in last if it holds no copy and `idle` says so of
    /// when one was last placed in it: held no longer, to let go of after
    /// the lock ([`sweep`]).
    fn take_idle(&mut self, idle: impl Fn(u64) -> bool) -> Option<Arc<Slab<H>>> {
        self.now.take_if(|n| Arc::strong_count(n) == 1 && idle(n.last_used.load(Relaxed)))
    }

    /// The heaps of one size class ([`bin_capacity`], `LARP_COPY_SLAB_BINS`).
    const fn binned(counts: &'static Counts) -> Self {
        Slabs { counts, sizing: Sizing::Bin, now: None, older: Vec::new() }
    }

    #[cfg(test)]
    fn place(&mut self, size: u64, make: impl FnOnce() -> Option<H>) -> Option<(H, u64, Placed<H>)> {
        self.place_with_gone(size, Want::Zeroed, false, make).placed
    }

    /// The heap placed in last is held no longer: it goes with its last copy,
    /// as the older ones do (a tight card over its budget, VODKA v0.7.7
    /// `f6426ea` `tight_over_budget`). What it was held by, to let go of
    /// after the lock: the heap's last hold if no copy is in it.
    fn let_go_spare(&mut self) -> Option<Arc<Slab<H>>> {
        let now = self.now.take()?;
        self.older.push((Arc::downgrade(&now), now.slack.clone()));
        Some(now)
    }

    /// The heaps alive with ranges to zero (`dirty`), and the others, held to
    /// let go of after the lock (`gone`).
    fn collect_dirty(&self, dirty: &mut Vec<Arc<Slab<H>>>, gone: &mut Deferred<H>) {
        let older = self.older.iter().filter(|(_, slack)| slack.load(Relaxed) != 0).filter_map(|(w, _)| w.upgrade());
        for slab in self.now.iter().cloned().chain(older) {
            // Zeroing is opportunistic. A busy free list stays charged
            // and will be revisited by the next placement or submission.
            let dirty_now = slab.free.try_lock().is_ok_and(|free| free.dirty.bytes > 0);
            if dirty_now {
                dirty.push(slab);
            } else {
                gone.push(slab);
            }
        }
    }

    fn hand(&self, slab: Arc<Slab<H>>, at: u64, bytes: u64, dirty: bool) -> (H, u64, Placed<H>) {
        self.counts.live.fetch_add(bytes, Relaxed);
        crate::host::note_used(&slab.last_used);
        if dirty {
            self.counts.dirty.fetch_sub(bytes, Relaxed);
        }
        let lease = Lease { slab: slab.clone(), at, bytes, back: false };
        (slab.heap.clone(), at, Placed { slab, bytes, lease: Some(lease), dirty })
    }

    /// A heap and a range in it for a buffer of `size` bytes, made by
    /// `make` if no heap alive holds it; `None` for a copy to commit on its
    /// own. With `collect`, the heaps with ranges to zero too.
    fn place_with_gone(&mut self, size: u64, want: Want, collect: bool, make: impl FnOnce() -> Option<H>) -> Placing<H> {
        self.place_sized(size, want, collect, |_| make())
    }

    /// [`Self::place_with_gone`], `make` given the bytes of the heap to make.
    fn place_sized(&mut self, size: u64, want: Want, collect: bool, make: impl FnOnce(u64) -> Option<H>) -> Placing<H> {
        let mut out = Placing { placed: None, gone: Deferred::new(), dirty: Vec::new() };
        if size == 0 || size > LARGEST {
            return out;
        }
        let bytes = size.next_multiple_of(ALIGN);
        out.placed = self.find(bytes, want, &mut out.gone, make);
        if collect {
            self.collect_dirty(&mut out.dirty, &mut out.gone);
        }
        out
    }

    fn find(&mut self, bytes: u64, want: Want, gone: &mut Deferred<H>, make: impl FnOnce(u64) -> Option<H>) -> Option<(H, u64, Placed<H>)> {
        // Best fit among the heap placed in last and the older ones while
        // copies hold them (their free ranges and what is left past their
        // bump cursors): the one with the fewest bytes left that holds the
        // copy, so the emptier heaps drain (VODKA v0.8.0 `ReuseSlabs`,
        // GPL-3.0-or-later). The first that fits exactly, or that has at
        // most a quarter of its bytes left, ends the search: a load placing
        // thousands of copies a frame does not lock every heap for each.
        let mut best: Option<(u64, Arc<Slab<H>>)> = None;
        // Prune on rotation, not on every grant. Peek before upgrading:
        // if every older slab is full, take from the current one under
        // one lock. No temporary strong reference can die under this lock.
        let mut candidates = self.older.iter().filter(|(_, slack)| slack.load(Relaxed) >= bytes).peekable();
        let only_current = candidates.peek().is_none();
        let older = candidates.filter_map(|(w, _)| w.upgrade());
        let current = self.now.iter().filter(|slab| slab.slack.load(Relaxed) >= bytes).cloned();
        for slab in current.chain(older) {
            let left = {
                let mut free = lock(&slab.free);
                let left = free.slack();
                if left < bytes || best.as_ref().is_some_and(|&(most, _)| left >= most) {
                    drop(free);
                    gone.push(slab);
                    continue;
                }
                if only_current || left == bytes || left <= slab.capacity / 4 {
                    let got = slab.take(&mut free, bytes, want);
                    drop(free);
                    let Some((at, dirty)) = got else {
                        gone.push(slab);
                        continue;
                    };
                    if let Some((_, old)) = best {
                        gone.push(old);
                    }
                    return Some(self.hand(slab, at, bytes, dirty));
                }
                if !free.holds(bytes, want) {
                    drop(free);
                    gone.push(slab);
                    continue;
                }
                left
            };
            // Keep every displaced candidate until after the producer lock.
            if let Some((_, old)) = best.replace((left, slab)) {
                gone.push(old);
            }
        }
        if let Some((_, slab)) = best {
            // Only placements take, under this lock: what held it still does.
            let got = slab.take(&mut lock(&slab.free), bytes, want);
            if let Some((at, dirty)) = got {
                return Some(self.hand(slab, at, bytes, dirty));
            }
            gone.push(slab);
        }
        // A new heap. The one placed in now stays where copies hold it.
        self.older.retain(|(w, _)| w.strong_count() > 0);
        if let Some(old) = self.now.take() {
            self.older.push((Arc::downgrade(&old), old.slack.clone()));
            gone.push(old);
        }
        let counts = self.counts;
        let (live, kept) = (counts.live.load(Relaxed), counts.kept.load(Relaxed));
        let capacity = self.sizing.capacity(bytes, kept.saturating_sub(live));
        if !may_grow(live, kept, bytes, capacity) {
            return None;
        }
        let (at, end) = fit_in(0, bytes, capacity)?;
        // Reserved before the heap is made, so `crate::cardmem` prices it
        // while CreateHeap runs (VODKA v0.8.0, GPL-3.0-or-later).
        counts.reserved.fetch_add(capacity, Relaxed);
        let Some(heap) = make(capacity) else {
            counts.reserved.fetch_sub(capacity, Relaxed);
            return None;
        };
        counts.kept.fetch_add(capacity, Relaxed);
        let free = Free { next: end, capacity, ..Free::default() };
        let last_used = AtomicU64::new(crate::host::moment());
        let slack = Arc::new(AtomicU64::new(free.slack()));
        let slab = Arc::new(Slab { heap, counts, capacity, free: Mutex::new(free), slack, last_used });
        self.now = Some(slab.clone());
        Some(self.hand(slab, at, bytes, false))
    }
}

// The two heap types have different budgets and mapping requirements.
// Do not let system memory occupancy prevent a VRAM allocation or vice
// versa.
static SHARED_COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
    dirty: AtomicU64::new(0),
    reserved: AtomicU64::new(0),
};
/// The card's heaps of GPU-owned copies ([`place`]) and of uploaded ones
/// ([`shadow_buffer`]), apart (VODKA v0.7.7 `f6426ea`), under one budget.
static SLABS: CacheLine<Mutex<Slabs<ID3D12Heap>>> = CacheLine(Mutex::new(Slabs::card(&COUNTS)));
static UPLOADED: CacheLine<Mutex<Slabs<ID3D12Heap>>> = CacheLine(Mutex::new(Slabs::card(&COUNTS)));
static SHARED: CacheLine<Mutex<Slabs<ID3D12Heap>>> = CacheLine(Mutex::new(Slabs::new(&SHARED_COUNTS)));
/// `LARP_COPY_SLAB_BINS`: the card's heaps by producer and size class, under
/// the same budget (VODKA v0.7.7 `f6426ea`).
static OWNED_BINS: [Mutex<Slabs<ID3D12Heap>>; CLASSES] = [const { Mutex::new(Slabs::binned(&COUNTS)) }; CLASSES];
static UPLOADED_BINS: [Mutex<Slabs<ID3D12Heap>>; CLASSES] = [const { Mutex::new(Slabs::binned(&COUNTS)) }; CLASSES];

/// The size class of a copy of `size` bytes (1 to [`LARGEST`]).
fn class(size: u64) -> usize {
    (size.clamp(1, LARGEST).next_multiple_of(ALIGN) / ALIGN - 1) as usize
}

/// The card heaps a copy of `size` bytes goes to: GPU-owned or `uploaded`,
/// with `bins` by its size class ([`class`]).
fn card_slabs(uploaded: bool, size: u64, bins: bool) -> &'static Mutex<Slabs<ID3D12Heap>> {
    match (uploaded, bins && size != 0 && size <= LARGEST) {
        (false, false) => &SLABS.0,
        (true, false) => &UPLOADED.0,
        (false, true) => &OWNED_BINS[class(size)],
        (true, true) => &UPLOADED_BINS[class(size)],
    }
}

/// `LARP_COPY_SLAB_BINS=1`: card copies by producer and size class
/// (VODKA v0.7.7 `f6426ea`; off by default there too).
fn bins_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_COPY_SLAB_BINS").is_ok_and(|v| v.trim() == "1");
        tracing::info!(on, "perf: bin copy slabs by producer and size (LARP_COPY_SLAB_BINS)");
        on
    })
}

fn active_card_slabs(bins: bool) -> impl Iterator<Item = &'static Mutex<Slabs<ID3D12Heap>>> {
    let count = if bins { CLASSES } else { 0 };
    [&SLABS.0, &UPLOADED.0].into_iter().chain(&OWNED_BINS[..count]).chain(&UPLOADED_BINS[..count])
}

/// `LARP_COPY_SLAB_BUDGET=1`: a new card heap only where the card's memory
/// allows its growth (VODKA v0.7.7 `f6426ea`).
fn budget_gate_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_COPY_SLAB_BUDGET").is_ok_and(|v| v.trim() == "1");
        tracing::info!(on, "perf: gate copy slab growth on card budget (LARP_COPY_SLAB_BUDGET)");
        on
    })
}

/// Refusing a heap sends each copy to a committed buffer of its own, which can
/// cost more memory than growing even on a tight budget: only an `explicit`
/// gate asks `may_grow` (VODKA v0.7.7 `f6426ea`).
fn growth_allowed(explicit: bool, capacity: u64, may_grow: impl FnOnce(u64) -> bool) -> bool {
    !explicit || may_grow(capacity)
}

/// A card under [`crate::cardmem::tight_budget`] (8 GB) using more than its
/// budget: no empty heap is kept for the next copies (VODKA v0.7.7 `f6426ea`).
/// Asked outside the heaps' locks, so the card's figures are never taken under
/// them.
fn tight_over_budget() -> bool {
    crate::cardmem::tight_budget() && crate::cardmem::figures().is_some_and(|f| f.over_budget())
}

/// The bytes of the copies alive in the card's heaps and of those heaps
/// (published), for the card's figures (`crate::cardmem`).
pub(crate) fn stats() -> (u64, u64) {
    (COUNTS.live.load(Relaxed), COUNTS.kept.load(Relaxed))
}

/// The bytes of the card's heaps made or being made: `crate::cardmem`
/// prices what this grew since its last look at the card.
pub(crate) fn reserved() -> u64 {
    COUNTS.reserved.load(Relaxed)
}

/// Require both elapsed time and frames, except when clearing a spill.
/// Only the last strong reference is eligible, even at zero idle time.
fn spare_idle(f: crate::cardmem::Figures, tight: bool, level: u32, recovering: bool) -> Option<(u64, u64)> {
    if f.budget == 0 {
        None
    } else if f.over_budget() || recovering {
        Some((0, 0))
    } else if level >= 1 || f.used >= f.target() {
        Some((1_000, 30))
    } else if tight || crate::texheap::compact_budget(f.budget) || f.trim_cold() {
        Some((3_000, 90))
    } else {
        None
    }
}

/// Sweep idle, unreferenced card heaps about once a second on the trim worker.
pub(crate) fn sweep(current: Option<crate::cardmem::Figures>) {
    if !enabled() {
        return;
    }
    let Some(f) = current.or_else(crate::cardmem::sweep_figures) else { return };
    let Some((ms, frames)) = spare_idle(
        f, crate::cardmem::tight_budget_with(|| Some(f)), crate::cardmem::pressure_level(), crate::cardmem::recovering(),
    ) else { return };
    let idle = |stamp| crate::host::long_ago(stamp, ms, frames);
    let mut gone = Deferred::new();
    for slabs in active_card_slabs(bins_enabled()) {
        if let Ok(mut locked) = slabs.try_lock() {
            let spare = locked.take_idle(idle);
            drop(locked);
            gone.extend(spare);
        }
        // Pace the additional preventive sweep even with all size bins
        // enabled. The existing small-card and pressure sweeps stay full.
        if ms == 3_000 && f.budget > 12 << 30 && gone.len() == 2 {
            break;
        }
    }
    // Only detached, empty heaps cross threads. Keep their capacity
    // charged and leave lease returns and zeroing synchronous.
    for slab in gone {
        let bytes = slab.capacity;
        crate::heaps::release_later(slab, bytes);
    }
}

/// Owned-copy slab placement defaults on (VGLALALA, vodka#1634).
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_COPY_SLAB", "owned-copy slab heaps")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reuse {
    Auto,
    On,
    Off,
}

impl Reuse {
    /// Unset or not understood: on (VODKA v0.7.7 `41441a0` A1: the auto
    /// gate left the card's ranges unused below three quarters of the
    /// budget, so each gone copy's range stayed out until its heap went).
    fn parse(value: Option<&str>) -> Self {
        match value.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => Self::Off,
            "auto" => Self::Auto,
            _ => Self::On,
        }
    }

    fn want(self, shared: bool, pressure: impl FnOnce() -> bool) -> Want {
        match self {
            Self::Off => Want::Fresh,
            _ if shared => Want::Any,
            Self::Auto if !pressure() => Want::Fresh,
            _ => Want::Zeroed,
        }
    }
}

fn reuse() -> Reuse {
    static MODE: std::sync::OnceLock<Reuse> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = std::env::var("LARP_COPY_SLAB_REUSE").or_else(|_| std::env::var("LARP_SLAB_REUSE")).ok();
        let mode = Reuse::parse(asked.as_deref());
        tracing::info!(?mode, "perf: slab heap range reuse (LARP_COPY_SLAB_REUSE, LARP_SLAB_REUSE)");
        mode
    })
}

fn card_pressure(f: crate::cardmem::Figures) -> bool {
    crate::texheap::tight_texture_budget(f.budget)
        || (f.budget != 0 && u128::from(f.used) * 4 >= u128::from(f.budget) * 3)
}

fn want(shared: bool) -> Want {
    reuse().want(shared, || crate::cardmem::tight_budget() || crate::cardmem::figures().is_some_and(card_pressure))
}

/// A zeroed range for an owned copy, or None to commit on its own. The
/// caller attaches the buffer it places there ([`Placed::attach`]).
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    place_in(card_slabs(false, size, bins_enabled()), size)
}

/// [`place`] in the heaps of `slabs`: GPU-owned or uploaded copies.
fn place_in(slabs: &Mutex<Slabs<ID3D12Heap>>, size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    if !enabled() {
        return None;
    }
    let want = want(false);
    let idle = ZEROER_IDLE.load(Relaxed);
    let collect = want == Want::Zeroed && idle && COUNTS.dirty.load(Relaxed) > 0;
    let (gate, spare_gone) = (budget_gate_enabled(), tight_over_budget());
    // The heap's bytes are reserved before `make` (`reserved`), which
    // `crate::cardmem::may_grow` prices already: ask it for nothing more.
    let make_card =
        |capacity| growth_allowed(gate, capacity, |_| crate::cardmem::may_grow(0)).then(|| make(false, capacity)).flatten();
    let (out, spare) = place_card(slabs, size, want, collect, spare_gone, make_card);
    drop(out.gone);
    drop(spare);
    // Retire a flight even if pressure fell. Only a new collection can
    // start a batch, and finish() only polls the fence.
    if collect || !idle {
        Zeroer::pump(out.dirty);
    }
    out.placed
}

/// A card placement in `slabs` ([`Slabs::place_sized`]); with `spare_gone`
/// ([`tight_over_budget`]) the heap placed in last is then held no longer
/// ([`Slabs::let_go_spare`]). What the placement and that let go of is the
/// caller's to drop, after the lock.
fn place_card<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    want: Want,
    collect: bool,
    spare_gone: bool,
    make: impl FnOnce(u64) -> Option<H>,
) -> (Placing<H>, Option<Arc<Slab<H>>>) {
    let mut locked = lock(slabs);
    let out = locked.place_sized(size, want, collect, make);
    let spare = if spare_gone { locked.let_go_spare() } else { None };
    drop(locked);
    (out, spare)
}

/// VODKA v0.7.7 `f6426ea`'s `flush_slab_zeros`, for the host to call as it
/// submits: the zeroing of the card heaps' ranges given back moves along
/// without waiting for the next placement (a batch done is ended, which lets
/// go of its buffers and heaps, and one is started for what is left to
/// zero). Only what no other thread holds now.
pub(crate) fn flush_zeros() {
    let idle = ZEROER_IDLE.load(Relaxed);
    if !enabled() || idle && COUNTS.dirty.load(Relaxed) == 0 || want(false) != Want::Zeroed {
        return;
    }
    let (mut dirty, mut gone) = (Vec::new(), Deferred::new());
    if idle {
        for slabs in active_card_slabs(bins_enabled()) {
            if let Ok(locked) = slabs.try_lock() {
                locked.collect_dirty(&mut dirty, &mut gone);
            }
        }
    }
    drop(gone);
    Zeroer::pump(dirty);
}

#[cfg(test)]
fn place_owned<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    enabled: bool,
    make: impl FnOnce() -> Option<H>,
) -> Option<(H, u64, Placed<H>)> {
    place_wanting(slabs, size, enabled, Want::Zeroed, make)
}

fn place_wanting<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    enabled: bool,
    want: Want,
    make: impl FnOnce() -> Option<H>,
) -> Option<(H, u64, Placed<H>)> {
    if !enabled {
        return None;
    }
    let out = lock(slabs).place_with_gone(size, want, false, make);
    drop(out.gone);
    drop(out.dirty);
    out.placed
}

/// Adapted from larpcity/larp#5400. Retain the heap on the resource
/// itself before publishing it, including when it is a staging buffer
/// whose lifetime can extend past the shadow's.
pub(crate) fn shadow_buffer(size: u64, shared: bool) -> Option<(ID3D12Resource, Placed)> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if size == 0 || size > LARGEST || !crate::perf_flags::env_bool(&ON, "LARP_SHADOW_SLABS", "pool small shadow buffers") {
        return None;
    }
    let (heap, offset, mut placed) = if shared {
        // The CPU maps these: a range given back is zeroed here.
        place_wanting(&SHARED.0, size, true, want(true), || make(true, HEAP))?
    } else {
        place_in(card_slabs(true, size, bins_enabled()), size)?
    };
    let buffer = crate::host::host()?.uav_buffer_from(&heap, offset, size)?;
    if !crate::poolheap::hold(&buffer, &heap) {
        return None;
    }
    if placed.dirty && !zero_mapped(&buffer, size) {
        // Its range is neither zeroed nor given to anything else: the
        // buffer goes, the range is kept out, and the copy is committed.
        return None;
    }
    placed.attach(&buffer);
    crate::host::note_buffer(if shared { "shared" } else { "unordered access" }, &buffer, size);
    Some((buffer, placed))
}

/// Zeroes the first `size` bytes of `buffer`, of a heap the CPU maps.
fn zero_mapped(buffer: &ID3D12Resource, size: u64) -> bool {
    let mut data = std::ptr::null_mut();
    // SAFETY: a fresh buffer of a CPU-visible heap, `size` bytes at least,
    // that nothing else uses yet.
    unsafe {
        if buffer.Map(0, Some(&windows::Win32::Graphics::Direct3D12::D3D12_RANGE::default()), Some(&mut data)).is_err() || data.is_null() {
            return false;
        }
        std::ptr::write_bytes(data.cast::<u8>(), 0, size as usize);
        buffer.Unmap(0, None);
    }
    true
}

impl Placed<ID3D12Heap> {
    /// `buffer`, placed at this range, gives the range back to its heap
    /// when the host destroys it: after every list and descriptor slot let
    /// go of it, so no command reaches the range through it any more.
    /// Without this the range is never placed again. `false` where it was
    /// not done (reuse off, done before, or the host refused the data).
    pub(crate) fn attach(&mut self, buffer: &ID3D12Resource) -> bool {
        // Track returns in auto mode so a later rise in pressure can
        // reclaim ranges from buffers created while memory was plentiful.
        if reuse() == Reuse::Off {
            return false;
        }
        use windows::core::Interface;
        let Some(lease) = self.take_lease() else { return false };
        let tracker = Box::into_raw(Box::new(Tracker {
            vtable: &TRACKER_VTABLE,
            refs: AtomicU32::new(1),
            lease,
        }));
        // SAFETY: a COM object with one reference, which `unknown` owns.
        let unknown = unsafe { windows::core::IUnknown::from_raw(tracker.cast()) };
        // SAFETY: a plain call on a live object; the host takes a reference
        // of its own and releases it when it destroys the buffer.
        match unsafe { buffer.SetPrivateDataInterface(&TRACKER_KEY, &unknown) } {
            Ok(()) => true,
            Err(e) => {
                // SAFETY: the tracker is ours alone (one reference, `unknown`).
                unsafe { (*tracker).lease.back = false };
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(error = %e, "host copies: a placed buffer could not carry its range back: the range is kept (said once)"));
                false
            }
        }
    }
}

/// {5B0C7E21-9D44-4B6A-8E31-2F7A0C6D9B14}
const TRACKER_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5b0c7e21_9d44_4b6a_8e31_2f7a0c6d9b14);

/// The COM object a placed buffer carries in its private data: the host
/// releases it when it destroys the buffer, and its last release drops the
/// lease, which gives the range back.
#[repr(C)]
struct Tracker {
    vtable: &'static windows::core::IUnknown_Vtbl,
    refs: AtomicU32,
    lease: Lease<ID3D12Heap>,
}

static TRACKER_VTABLE: windows::core::IUnknown_Vtbl = windows::core::IUnknown_Vtbl {
    QueryInterface: tracker_query,
    AddRef: tracker_add,
    Release: tracker_release,
};

unsafe extern "system" fn tracker_query(
    this: *mut std::ffi::c_void,
    iid: *const windows::core::GUID,
    out: *mut *mut std::ffi::c_void,
) -> windows::core::HRESULT {
    const E_NOINTERFACE: windows::core::HRESULT = windows::core::HRESULT(0x8000_4002_u32 as i32);
    const E_POINTER: windows::core::HRESULT = windows::core::HRESULT(0x8000_4003_u32 as i32);
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller passes an interface id (or null) and room for a
    // pointer; `this` is a live tracker.
    unsafe {
        if !iid.is_null() && *iid == <windows::core::IUnknown as windows::core::Interface>::IID {
            tracker_add(this);
            out.write(this);
            windows::core::HRESULT(0)
        } else {
            out.write(std::ptr::null_mut());
            E_NOINTERFACE
        }
    }
}

unsafe extern "system" fn tracker_add(this: *mut std::ffi::c_void) -> u32 {
    // SAFETY: a live tracker.
    unsafe { &*this.cast::<Tracker>() }.refs.fetch_add(1, Relaxed) + 1
}

unsafe extern "system" fn tracker_release(this: *mut std::ffi::c_void) -> u32 {
    // SAFETY: a live tracker, of which the caller lets go of a reference.
    let left = unsafe { &*this.cast::<Tracker>() }.refs.fetch_sub(1, Ordering::Release) - 1;
    if left == 0 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: the last reference: made by `Box::into_raw` in `attach`.
        let tracker = unsafe { Box::from_raw(this.cast::<Tracker>()) };
        // VODKA v0.7.7 `41441a0` (F1): the lease holds the range and its
        // heap. The range is zeroed (on our own queue) and placed again
        // only once every submission that could still use these bytes has
        // finished. `retire` never drops under its own lock.
        crate::host::retire(tracker.lease);
    }
    left
}

/// No zeroing batch is in flight: heaps with ranges to zero are worth
/// collecting at a placement.
static ZEROER_IDLE: AtomicBool = AtomicBool::new(true);

/// Bytes the zeroer gave back clean since the start, and its batches.
static ZEROED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

enum ZeroerState {
    Unmade,
    Made(Box<Zeroer>),
    Failed,
}

static ZEROER: Mutex<ZeroerState> = Mutex::new(ZeroerState::Unmade);

/// Zeroes the ranges of the card's slab heaps given back, so that they are
/// placed again with zeroed bytes as fresh ones are: a copy queue of ours
/// copies from a buffer of zeros into a buffer placed over each such range
/// (nothing else is placed there while it is being zeroed), and the ranges
/// are free again once its fence passed. Without it (not made), such ranges
/// are never placed again, as before.
struct Zeroer {
    queue: windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
    allocator: windows::Win32::Graphics::Direct3D12::ID3D12CommandAllocator,
    list: windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    fence: windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    zeros: ID3D12Resource,
    value: u64,
    flight: Option<Flight>,
}

type ZeroRanges = smallvec::SmallVec<[(Arc<Slab<ID3D12Heap>>, u64, u64); 4]>;
type ZeroBuffers = smallvec::SmallVec<[ID3D12Resource; 4]>;

/// A batch on the queue: its fence value, its ranges, and the buffers
/// placed over them, let go when it is done.
struct Flight {
    value: u64,
    ranges: ZeroRanges,
    buffers: ZeroBuffers,
}

/// `[at, at + len)` of `slab` goes back to its ranges to zero.
fn redirty<H>(slab: &Slab<H>, at: u64, len: u64) {
    let mut f = lock(&slab.free);
    f.zeroing = f.zeroing.saturating_sub(len);
    if f.dirty.give(at, len) {
        slab.counts.dirty.fetch_add(len, Relaxed);
    }
}

impl Zeroer {
    /// Ends a batch that is done and starts one for `dirty`'s ranges; only
    /// where no other thread does it now.
    fn pump(dirty: Vec<Arc<Slab<ID3D12Heap>>>) {
        let Ok(mut state) = ZEROER.try_lock() else { return };
        if matches!(*state, ZeroerState::Unmade) {
            if dirty.is_empty() {
                return;
            }
            *state = match Zeroer::make() {
                Some(z) => ZeroerState::Made(Box::new(z)),
                None => {
                    tracing::warn!("host copies: no queue to zero ranges given back: they are not placed again");
                    ZeroerState::Failed
                }
            };
        }
        let ZeroerState::Made(z) = &mut *state else {
            ZEROER_IDLE.store(false, Relaxed);
            return;
        };
        let ok = z.finish() && (z.flight.is_some() || dirty.is_empty() || z.start(dirty));
        if ok {
            ZEROER_IDLE.store(z.flight.is_none(), Relaxed);
        } else {
            tracing::warn!("host copies: zeroing ranges given back failed: they are not placed again");
            *state = ZeroerState::Failed;
            ZEROER_IDLE.store(false, Relaxed);
        }
    }

    fn make() -> Option<Zeroer> {
        use windows::Win32::Graphics::Direct3D12::*;
        let host = crate::host::host()?;
        let device = &host.device;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut desc = crate::poolheap::buffer_desc(LARGEST);
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;
        let mut zeros: Option<ID3D12Resource> = None;
        // SAFETY: plain creations; a committed buffer starts zeroed, and
        // nothing ever writes this one.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut zeros)
                .ok()?;
            let zeros = zeros?;
            crate::hostmem::committed(crate::hostmem::Pool::Copies, &heap, &zeros);
            crate::host::name(&zeros, || "zeros for slab ranges given back".to_owned());
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                .ok()?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
            list.Close().ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            Some(Zeroer { queue, allocator, list, fence, zeros, value: 0, flight: None })
        }
    }

    /// Ends the batch in flight if it is done: its ranges are free and
    /// zeroed. `false` if the device is lost (its ranges stay to zero).
    fn finish(&mut self) -> bool {
        let Some(flight) = &self.flight else { return true };
        // SAFETY: a plain query.
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX {
            let flight = self.flight.take().expect("a batch in flight");
            drop(flight.buffers);
            for (slab, at, len) in flight.ranges {
                redirty(&slab, at, len);
            }
            return false;
        }
        if done < flight.value {
            return true;
        }
        let flight = self.flight.take().expect("a batch in flight");
        // Nothing is placed over a range while its zeroing buffer is alive.
        drop(flight.buffers);
        let mut bytes = 0;
        for (slab, at, len) in flight.ranges {
            lock(&slab.free).zeroed(at, len);
            bytes += len;
        }
        ZEROED[0].fetch_add(bytes, Relaxed);
        ZEROED[1].fetch_add(1, Relaxed);
        tracing::trace!(kib = bytes >> 10, "host copies: slab ranges given back are zeroed");
        true
    }

    /// Starts a batch zeroing the ranges to zero of `dirty`'s heaps, up to
    /// [`ZERO_BATCH`] bytes. `false` if the queue failed.
    fn start(&mut self, dirty: Vec<Arc<Slab<ID3D12Heap>>>) -> bool {
        let Some(host) = crate::host::host() else { return true };
        let mut ranges = ZeroRanges::new();
        let mut buffers = ZeroBuffers::new();
        let mut left = ZERO_BATCH;
        for slab in dirty {
            if left == 0 {
                break;
            }
            let taken = {
                let Ok(mut f) = slab.free.try_lock() else { continue };
                let before = f.dirty.bytes;
                let taken = f.dirty.take_front(left);
                let bytes = before - f.dirty.bytes;
                f.zeroing += bytes;
                slab.counts.dirty.fetch_sub(bytes, Relaxed);
                left = left.saturating_sub(bytes);
                taken
            };
            for (at, len) in taken {
                match host.uav_buffer_from(&slab.heap, at, len) {
                    Some(buffer) => {
                        buffers.push(buffer);
                        ranges.push((slab.clone(), at, len));
                    }
                    None => redirty(&slab, at, len),
                }
            }
        }
        if ranges.is_empty() {
            return true;
        }
        let value = self.value + 1;
        // SAFETY: the allocator's last list ran (no batch in flight); the
        // buffers are placed over ranges nothing else uses, and the zeros
        // are only read.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                use windows::core::Interface;
                self.allocator.Reset()?;
                self.list.Reset(&self.allocator, None)?;
                for (buffer, &(_, _, len)) in buffers.iter().zip(&ranges) {
                    let mut at = 0;
                    while at < len {
                        let n = (len - at).min(LARGEST);
                        self.list.CopyBufferRegion(buffer, at, &self.zeros, 0, n);
                        at += n;
                    }
                }
                self.list.Close()?;
                self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
                self.queue.Signal(&self.fence, value)
            })()
        };
        match sent {
            Ok(()) => {
                self.value = value;
                self.flight = Some(Flight { value, ranges, buffers });
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "host copies: a batch zeroing slab ranges was not sent");
                drop(buffers);
                for (slab, at, len) in ranges {
                    redirty(&slab, at, len);
                }
                false
            }
        }
    }
}

fn properties(shared: bool) -> D3D12_HEAP_PROPERTIES {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
    };
    if shared {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    } else {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
    }
}

fn make(shared: bool, capacity: u64) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let counts = if shared { &SHARED_COUNTS } else { &COUNTS };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: capacity,
        Properties: properties(shared),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    let _driver = larp_tracy::zone!("driver: a heap made");
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        SAID[usize::from(shared)].call_once(|| {
            tracing::warn!(error = ?made.err(), shared, "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::host::name(&heap, || if shared { "shared buffer copies".to_owned() } else { "GPU buffer copies".to_owned() });
    tracing::debug!(
        shared,
        live_mb = counts.live.load(Relaxed) >> 20,
        kept_mb = (counts.kept.load(Relaxed) + capacity) >> 20,
        dirty_mb = counts.dirty.load(Relaxed) >> 20,
        zeroed_mb = ZEROED[0].load(Relaxed) >> 20,
        "host copies: a heap made for buffer copies"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_reuses_shared_ranges_and_gates_card_ranges_at_three_quarters() {
        for value in [Some(" auto "), Some("AUTO")] {
            let mode = Reuse::parse(value);
            assert_eq!(mode.want(true, || unreachable!()), Want::Any);
            let card = |budget, used| mode.want(false, || {
                card_pressure(crate::cardmem::Figures { budget, used, system: budget })
            });
            assert_eq!(card(0, 0), Want::Fresh);
            assert_eq!(card(8 << 30, 0), Want::Zeroed);
            assert_eq!(card(10 << 30, 0), Want::Zeroed);
            assert_eq!(card(15280 << 20, 10172 << 20), Want::Fresh);
            assert_eq!(card(16 << 30, (12 << 30) - 1), Want::Fresh);
            assert_eq!(card(16 << 30, 12 << 30), Want::Zeroed);
            assert_eq!(card(16 << 30, 17 << 30), Want::Zeroed);
        }
        // Unset or not understood: on (VODKA v0.7.7 A1).
        assert_eq!(Reuse::parse(None), Reuse::On);
        assert_eq!(Reuse::parse(Some("unknown")), Reuse::On);
        for v in ["1", " On ", "TRUE", "yes", ""] {
            let mode = Reuse::parse(Some(v));
            assert_eq!(mode.want(false, || unreachable!()), Want::Zeroed);
            assert_eq!(mode.want(true, || unreachable!()), Want::Any);
        }
        for v in ["0", "OFF", " false ", "no"] {
            let mode = Reuse::parse(Some(v));
            assert_eq!(mode.want(false, || unreachable!()), Want::Fresh);
            assert_eq!(mode.want(true, || unreachable!()), Want::Fresh);
        }
    }

    #[test]
    fn pressure_drop_skips_returned_ranges_until_reuse_resumes() {
        let mut free = Free { next: HEAP - ALIGN, ..Free::default() };
        free.zeroed(HEAP - 2 * ALIGN, ALIGN);
        assert!(free.dirty.give(0, ALIGN));
        assert_eq!(free.take(ALIGN, Want::Fresh), Some((HEAP - ALIGN, false)));
        assert_eq!(free.take(ALIGN, Want::Fresh), None);
        assert_eq!(free.take(ALIGN, Want::Zeroed), Some((HEAP - 2 * ALIGN, false)));
        assert_eq!(free.take(ALIGN, Want::Any), Some((0, true)));
    }

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn card_heaps_are_small_and_hold_the_largest_copy_four_times() {
        let c = counts();
        let mut slabs = Slabs::<u32>::with_capacity(c, CARD_HEAP);
        let mut made = 0;
        let placed: Vec<_> = (0..5)
            .map(|_| slabs.place_with_gone(LARGEST, Want::Zeroed, false, || { made += 1; Some(made) }).placed.unwrap())
            .collect();
        // Four in the first heap, the fifth in a second.
        assert_eq!(placed.iter().map(|p| (p.0, p.1)).collect::<Vec<_>>(), [(1, 0), (1, LARGEST), (1, 2 * LARGEST), (1, 3 * LARGEST), (2, 0)]);
        assert_eq!(c.kept.load(Relaxed), 2 * CARD_HEAP);
        assert_eq!(fit_in(CARD_HEAP - ALIGN, ALIGN, CARD_HEAP), Some((CARD_HEAP - ALIGN, CARD_HEAP)));
        assert_eq!(fit_in(CARD_HEAP - ALIGN, 2 * ALIGN, CARD_HEAP), None);
        drop(placed);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, CARD_HEAP));
    }

    #[test]
    fn owned_and_uploaded_copies_never_share_a_heap() {
        let c = counts();
        let owned = Mutex::new(Slabs::<u32>::with_capacity(c, CARD_HEAP));
        let uploaded = Mutex::new(Slabs::<u32>::with_capacity(c, CARD_HEAP));
        let a = place_owned(&owned, ALIGN, true, || Some(1)).unwrap();
        let b = place_owned(&uploaded, ALIGN, true, || Some(2)).unwrap();
        let a2 = place_owned(&owned, ALIGN, true, || unreachable!()).unwrap();
        assert_eq!((a.0, b.0, a2.0), (1, 2, 1));
        // One budget for both.
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (3 * ALIGN, 2 * CARD_HEAP));
        drop((a, b, a2));
    }

    fn set_next<H>(slabs: &Mutex<Slabs<H>>, next: u64) {
        lock(&lock(slabs).now.as_ref().unwrap().free).next = next;
    }

    #[test]
    fn replaced_heap_releases_after_unlock_even_when_growth_fails() {
        struct Probe(Weak<Mutex<Slabs<Arc<Probe>>>>, Arc<AtomicU64>);
        impl Drop for Probe {
            fn drop(&mut self) {
                if let Some(slabs) = self.0.upgrade() {
                    assert!(slabs.try_lock().is_ok(), "heap released under the placement lock");
                    self.1.fetch_add(1, Relaxed);
                }
            }
        }

        for grow in [true, false] {
            let c = counts();
            let slabs = Arc::new(Mutex::new(Slabs::new(c)));
            let released = Arc::new(AtomicU64::new(0));
            let make = || Arc::new(Probe(Arc::downgrade(&slabs), released.clone()));
            drop(place_owned(&slabs, ALIGN, true, || Some(make())).unwrap());
            set_next(&slabs, HEAP);
            let next = place_owned(&slabs, ALIGN, true, || grow.then(make));
            assert_eq!(released.load(Relaxed), 1);
            assert_eq!(next.is_some(), grow);
            assert_eq!(slabs.lock().unwrap().now.is_some(), grow);
            assert_eq!(c.kept.load(Relaxed), if grow { HEAP } else { 0 });
            assert_eq!(c.live.load(Relaxed), if grow { ALIGN } else { 0 });
        }
    }

    #[test]
    fn failed_growth_preserves_outstanding_placements_and_allows_retry() {
        let c = counts();
        let slabs = Mutex::new(Slabs::new(c));
        let old = place_owned(&slabs, ALIGN, true, || Some(1)).unwrap();
        set_next(&slabs, HEAP);
        assert!(place_owned(&slabs, ALIGN, true, || None).is_none());
        assert_eq!((c.kept.load(Relaxed), c.live.load(Relaxed)), (HEAP, ALIGN));
        let new = place_owned(&slabs, ALIGN, true, || Some(2)).unwrap();
        assert_eq!((new.0, new.1), (2, 0));
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP);
        drop(old);
        assert_eq!((c.kept.load(Relaxed), c.live.load(Relaxed)), (HEAP, ALIGN));
    }

    #[test]
    fn disabled_copy_slabs_fall_back_without_allocating_or_consuming_a_range() {
        let c = counts();
        let slabs = Mutex::new(Slabs::new(c));
        assert!(place_owned(&slabs, ALIGN, false, || unreachable!()).is_none());
        assert!(place_owned(&slabs, ALIGN, true, || None).is_none());
        let a = place_owned(&slabs, ALIGN, true, || Some(1u32)).unwrap();
        assert!(place_owned(&slabs, ALIGN, false, || unreachable!()).is_none());
        let b = place_owned(&slabs, ALIGN, true, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (2 * ALIGN, HEAP));
    }

    #[test]
    fn shared_placements_match_the_committed_buffer_mapping_and_have_their_own_budget() {
        use windows::Win32::Graphics::Direct3D12::*;
        let shared = properties(true);
        assert_eq!(shared.Type, D3D12_HEAP_TYPE_CUSTOM);
        assert_eq!(shared.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
        assert_eq!(shared.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);
        assert_eq!(properties(false).Type, D3D12_HEAP_TYPE_DEFAULT);
        assert!(!std::ptr::eq(&COUNTS, &SHARED_COUNTS));
        assert!(shadow_buffer(0, true).is_none());
        assert!(shadow_buffer(LARGEST + 1, false).is_none());
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32>::new(c);
        let a = slabs.place(1, || Some(1)).unwrap();
        let b = slabs.place(ALIGN + 1, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, || unreachable!()).is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    // ----- Free lists -----

    #[test]
    fn adjacent_returns_extend_only_the_tail_and_reject_overflow() {
        let mut f = FreeList::default();
        for at in [0, 3, 4, 5] {
            assert!(f.give(at * ALIGN, ALIGN));
        }
        assert_eq!(f.ranges, [(0, ALIGN), (3 * ALIGN, 3 * ALIGN)]);
        assert!(!f.give(6 * ALIGN, u64::MAX));
        assert!(!f.give(5 * ALIGN, ALIGN));
        assert_eq!(f.bytes, 4 * ALIGN);
    }

    #[test]
    fn free_ranges_coalesce_with_both_neighbours() {
        let mut f = FreeList::default();
        assert!(f.give(4 * ALIGN, ALIGN));
        assert!(f.give(0, ALIGN));
        assert!(f.give(2 * ALIGN, ALIGN));
        assert_eq!(f.ranges, [(0, ALIGN), (2 * ALIGN, ALIGN), (4 * ALIGN, ALIGN)]);
        // Touching the one before.
        assert!(f.give(ALIGN, ALIGN / 2));
        assert_eq!(f.ranges[0], (0, ALIGN + ALIGN / 2));
        // Touching the one after.
        assert!(f.give(3 * ALIGN + ALIGN / 2, ALIGN / 2));
        assert_eq!(f.ranges[2], (3 * ALIGN + ALIGN / 2, ALIGN + ALIGN / 2));
        // Touching both: one range.
        assert!(f.give(ALIGN + ALIGN / 2, ALIGN / 2));
        assert!(f.give(3 * ALIGN, ALIGN / 2));
        assert_eq!(f.ranges, [(0, 5 * ALIGN)]);
        assert_eq!(f.bytes, 5 * ALIGN);
    }

    #[test]
    fn a_range_free_already_is_not_given_twice() {
        let mut f = FreeList::default();
        assert!(f.give(ALIGN, 2 * ALIGN));
        for (at, len) in [(ALIGN, ALIGN), (0, 2 * ALIGN), (2 * ALIGN, 2 * ALIGN), (0, 8 * ALIGN), (u64::MAX, 2)] {
            assert!(!f.give(at, len), "{at:#x}+{len:#x}");
        }
        assert_eq!((f.ranges.clone(), f.bytes), (vec![(ALIGN, 2 * ALIGN)], 2 * ALIGN));
        assert!(f.give(0, 0));
        assert_eq!(f.bytes, 2 * ALIGN);
    }

    #[test]
    fn first_fit_splits_a_range_and_keeps_alignment() {
        let mut f = FreeList::default();
        f.give(0, ALIGN);
        f.give(2 * ALIGN + 4096, 5 * ALIGN);
        // Too big for the first; the second's first aligned offset.
        assert_eq!(f.take(2 * ALIGN, ALIGN), Some(3 * ALIGN));
        assert_eq!(f.ranges, [(0, ALIGN), (2 * ALIGN + 4096, ALIGN - 4096), (5 * ALIGN, 2 * ALIGN + 4096)]);
        // Fits the first exactly: removed.
        assert_eq!(f.take(ALIGN, ALIGN), Some(0));
        assert_eq!(f.ranges, [(2 * ALIGN + 4096, ALIGN - 4096), (5 * ALIGN, 2 * ALIGN + 4096)]);
        assert_eq!(f.take(3 * ALIGN, ALIGN), None);
        assert_eq!(f.take(2 * ALIGN, ALIGN), Some(5 * ALIGN));
        assert_eq!(f.bytes, ALIGN - 4096 + 4096);
        assert_eq!(f.take(0, ALIGN), None);
    }

    #[test]
    fn take_front_and_take_ending_at() {
        let mut f = FreeList::default();
        for at in [0, 2, 4, 6] {
            f.give(at * ALIGN, ALIGN);
        }
        assert_eq!(f.take_front(2 * ALIGN).as_slice(), [(0, ALIGN), (2 * ALIGN, ALIGN)]);
        // One range at least, even past the most.
        assert_eq!(f.take_front(1).as_slice(), [(4 * ALIGN, ALIGN)]);
        assert_eq!(f.take_ending_at(6 * ALIGN), None);
        assert_eq!(f.take_ending_at(7 * ALIGN), Some(6 * ALIGN));
        assert_eq!((f.ranges.len(), f.bytes), (0, 0));
        assert!(f.take_front(ALIGN).is_empty());
    }

    // ----- Reuse -----

    /// Places `n` copies of `size` bytes in `slabs`, made heaps numbered
    /// from 1.
    fn fill(slabs: &mut Slabs<u32>, n: usize, size: u64, want: Want, made: &mut u32) -> Vec<(u32, u64, Placed<u32>)> {
        (0..n)
            .map(|_| {
                slabs
                    .place_with_gone(size, want, false, || {
                        *made += 1;
                        Some(*made)
                    })
                    .placed
                    .unwrap()
            })
            .collect()
    }

    #[test]
    fn a_range_comes_back_only_when_its_buffer_goes() {
        let c = counts();
        let mut slabs = Slabs::<u32>::new(c);
        let mut made = 0;
        let mut all = fill(&mut slabs, 16, ALIGN, Want::Zeroed, &mut made);
        let (_, at, mut placed) = all.remove(3);
        let lease = placed.take_lease().unwrap();
        // The copy is let go; a slot still keeps its buffer.
        drop(placed);
        assert_eq!(c.live.load(Relaxed), 15 * ALIGN);
        assert_eq!(c.dirty.load(Relaxed), 0);
        let next = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
        assert_eq!((next.0, next.1), (1, 16 * ALIGN), "a range not given back yet");
        // The buffer goes: its range is free, holding its bytes.
        drop(lease);
        assert_eq!(c.dirty.load(Relaxed), ALIGN);
        // (Fresh bytes past the cursor go first.)
        set_next_of(&slabs, HEAP);
        let again = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
        assert_eq!((again.0, again.1, again.2.dirty), (1, at, true));
        assert_eq!(c.dirty.load(Relaxed), 0);
        assert_eq!(made, 1);
    }

    #[test]
    fn a_copy_never_attached_keeps_its_range_for_good() {
        let c = counts();
        let mut slabs = Slabs::<u32>::new(c);
        let mut made = 0;
        let first = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
        drop(first);
        assert_eq!(c.dirty.load(Relaxed), 0);
        set_next_of(&slabs, HEAP);
        // Nothing free in the first heap: a second is made.
        let next = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
        assert_eq!((next.0, next.1, made), (2, 0, 2));
    }

    #[test]
    fn zeroed_placements_wait_for_zeroing_and_can_extend_into_fresh_space() {
        let c = counts();
        let mut slabs = Slabs::<u32>::new(c);
        let mut made = 0;
        let mut all = fill(&mut slabs, 4, ALIGN, Want::Zeroed, &mut made);
        let leases: Vec<_> = all.iter_mut().skip(2).map(|p| p.2.take_lease().unwrap()).collect();
        all.truncate(2);
        drop(leases);
        let slab = slabs.now.clone().unwrap();
        assert_eq!(lock(&slab.free).dirty.ranges, [(2 * ALIGN, 2 * ALIGN)]);
        // Fresh bytes past the cursor, not the dirty ones.
        let fresh = fill(&mut slabs, 1, ALIGN, Want::Zeroed, &mut made).pop().unwrap();
        assert_eq!((fresh.1, fresh.2.dirty), (4 * ALIGN, false));
        drop(fresh);
        // Collected for zeroing, taken, zeroed.
        let placing = slabs.place_with_gone(ALIGN, Want::Zeroed, true, || unreachable!());
        assert_eq!(placing.placed.as_ref().map(|p| p.1), Some(5 * ALIGN));
        assert_eq!(placing.dirty.len(), 1);
        let taken = {
            let mut f = lock(&slab.free);
            let t = f.dirty.take_front(ZERO_BATCH);
            f.zeroing += 2 * ALIGN;
            t
        };
        c.dirty.fetch_sub(2 * ALIGN, Relaxed);
        assert_eq!(taken.as_slice(), [(2 * ALIGN, 2 * ALIGN)]);
        // Being zeroed: not handed out.
        let during = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
        assert_eq!(during.1, 6 * ALIGN);
        lock(&slab.free).zeroed(2 * ALIGN, 2 * ALIGN);
        let after = fill(&mut slabs, 2, ALIGN, Want::Zeroed, &mut made);
        assert_eq!(after.iter().map(|p| (p.1, p.2.dirty)).collect::<Vec<_>>(), [(2 * ALIGN, false), (3 * ALIGN, false)]);
        // A clean tail stays distinct until reuse is allowed.
        let mut f = Free { next: 6 * ALIGN, zeroing: 2 * ALIGN, ..Free::default() };
        f.zeroed(4 * ALIGN, 2 * ALIGN);
        assert_eq!((f.next, f.clean.bytes, f.zeroing), (6 * ALIGN, 2 * ALIGN, 0));
        assert_eq!(f.take(3 * ALIGN, Want::Zeroed), Some((4 * ALIGN, false)));
        assert_eq!((f.next, f.clean.bytes), (7 * ALIGN, 0));
        drop((all, placing, during, after));
    }

    #[test]
    fn older_heaps_are_filled_before_a_new_one_is_made() {
        let c = counts();
        let mut slabs = Slabs::<u32>::new(c);
        let mut made = 0;
        let mut first = fill(&mut slabs, 16, ALIGN, Want::Any, &mut made);
        set_next_of(&slabs, HEAP);
        let second = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made);
        assert_eq!((made, second[0].0, second[0].1), (2, 2, 0));
        // One copy of the first heap goes, buffer and all.
        let (_, at, mut gone) = first.remove(7);
        let lease = gone.take_lease().unwrap();
        drop((gone, lease));
        // The second heap is full: the first's range is used again.
        set_next_of(&slabs, HEAP);
        let again = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
        assert_eq!((again.0, again.1, made), (1, at, 2));
        drop((first, second, again));
    }

    fn set_next_of(slabs: &Slabs<u32>, next: u64) {
        lock(&slabs.now.as_ref().unwrap().free).next = next;
    }

    #[test]
    fn a_heap_whose_copies_and_buffers_all_went_is_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32>::new(c);
        let mut made = 0;
        let mut first = fill(&mut slabs, 16, ALIGN, Want::Any, &mut made);
        set_next_of(&slabs, HEAP);
        let second = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made);
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP);
        let leases: Vec<_> = first.iter_mut().map(|p| p.2.take_lease().unwrap()).collect();
        // The copies go, their buffers not yet: the heap stays.
        drop(first);
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP);
        assert_eq!(c.dirty.load(Relaxed), 0);
        // The buffers go; the last takes the heap with it, and its ranges
        // to zero leave the count.
        drop(leases);
        assert_eq!(c.kept.load(Relaxed), HEAP);
        assert_eq!(c.dirty.load(Relaxed), 0);
        assert_eq!(c.live.load(Relaxed), ALIGN);
        let next = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
        assert_eq!((next.0, next.1), (2, ALIGN));
        assert!(slabs.older.iter().all(|(w, _)| w.strong_count() == 0));
        drop((second, next));
    }

    #[test]
    fn mixed_sizes_reuse_coalesced_ranges() {
        let c = counts();
        let mut slabs = Slabs::<u32>::new(c);
        let mut made = 0;
        let mut small = fill(&mut slabs, 16, ALIGN, Want::Any, &mut made);
        // Four neighbours go: one range of 256 KiB.
        let leases: Vec<_> = small.drain(4..8).map(|mut p| p.2.take_lease().unwrap()).collect();
        drop(leases);
        let slab = slabs.now.clone().unwrap();
        assert_eq!(lock(&slab.free).dirty.ranges, [(4 * ALIGN, 4 * ALIGN)]);
        set_next_of(&slabs, HEAP);
        let big = slabs.place_with_gone(4 * ALIGN - 1, Want::Any, false, || unreachable!()).placed.unwrap();
        assert_eq!((big.1, big.2.dirty), (4 * ALIGN, true));
        assert_eq!(lock(&slab.free).dirty.bytes, 0);
        drop((small, big));
    }

    #[test]
    fn full_current_slab_rotates_without_a_redundant_hold() {
        let mut slabs = Slabs::<u32>::with_capacity(counts(), ALIGN);
        let first = slabs.place(ALIGN, || Some(1)).unwrap();
        let second = slabs.place_with_gone(ALIGN, Want::Any, false, || Some(2));
        assert_eq!(second.placed.as_ref().unwrap().0, 2);
        assert_eq!(second.gone.len(), 1);
        drop((first, second));
        let third = slabs.place(ALIGN, || Some(3)).unwrap();
        assert_eq!(third.0, 3);
        assert_eq!(slabs.older.len(), 1, "rotation prunes expired entries");
    }

    #[test]
    fn full_older_heaps_need_no_temporary_holds_until_a_lease_returns() {
        let c = counts();
        let mut slabs = Slabs::<u32>::card(c);
        let mut made = 0;
        let mut copies = fill(&mut slabs, 8 * 4 + 1, LARGEST, Want::Zeroed, &mut made);
        assert_eq!(made, 9);
        let (_, at, mut placed) = copies.remove(1);
        let lease = placed.take_lease().unwrap();
        drop(placed);
        // Losing the shadow alone cannot make the live descriptor's bytes available.
        // Keep more than one large slot free in heap 9 so its fresh tail
        // does not tie the exact hole in heap 1 after retirement.
        let out = slabs.place_with_gone(ALIGN, Want::Any, true, || unreachable!());
        assert_eq!(out.placed.as_ref().unwrap().0, 9);
        assert_eq!(out.gone.len(), 1, "only the current heap in collect_dirty");
        assert!(!out.gone.spilled());
        assert!(out.dirty.is_empty());
        drop(lease);
        let out = slabs.place_with_gone(LARGEST, Want::Zeroed, true, || unreachable!());
        assert_eq!(out.placed.as_ref().unwrap().0, 9);
        assert_eq!(out.dirty.len(), 1);
        let (heap, offset, reused) = slabs.place_with_gone(LARGEST, Want::Any, false, || unreachable!()).placed.unwrap();
        assert_eq!((heap, offset, reused.dirty), (1, at, true));
        assert_eq!(slabs.older[0].1.load(Relaxed), 0);
        assert_eq!((c.dirty.load(Relaxed), c.reserved.load(Relaxed)), (0, 9 * CARD_HEAP));
    }

    #[test]
    fn fragmented_zero_batches_preserve_offsets_and_accounting_across_inline_limit() {
        let mut free = FreeList::default();
        for i in 0..9 {
            assert!(free.give(i * 2 * ALIGN, ALIGN));
        }
        let first = free.take_front(4 * ALIGN);
        assert!(!first.spilled());
        assert_eq!(free.bytes, 5 * ALIGN);
        let rest = free.take_front(ZERO_BATCH);
        assert_eq!(free.bytes, 0);
        assert!(free.ranges.is_empty());
        assert_eq!(first.len() + rest.len(), 9);
        for (i, range) in first.iter().chain(&rest).enumerate() {
            assert_eq!(*range, (i as u64 * 2 * ALIGN, ALIGN));
        }
    }

    #[test]
    fn a_copy_goes_to_the_fullest_heap_that_holds_it() {
        let c = counts();
        let mut slabs = Slabs::<u32>::with_capacity(c, CARD_HEAP);
        let mut made = 0;
        let per_heap = (CARD_HEAP / ALIGN) as usize;
        // Heap 1 full, heap 2 (placed in now) with one copy.
        let mut first = fill(&mut slabs, per_heap + 1, ALIGN, Want::Any, &mut made);
        assert_eq!((first[per_heap - 1].0, first[per_heap].0), (1, 2));
        // Two of heap 1's copies go: two ranges left there, 63 in heap 2.
        let leases: Vec<_> = first.drain(3..5).map(|mut p| p.2.take_lease().unwrap()).collect();
        drop(leases);
        // The fullest heap that holds it, not the one placed in now: heap 2
        // drains while heap 1 fills its holes.
        let (heap, at, _) = &slabs.place_with_gone(ALIGN, Want::Any, false, || unreachable!()).placed.unwrap();
        assert_eq!((*heap, *at), (1, 3 * ALIGN));
        let (heap, at, _) = &slabs.place_with_gone(ALIGN, Want::Any, false, || unreachable!()).placed.unwrap();
        assert_eq!((*heap, *at), (1, 4 * ALIGN));
        // Heap 1 full again: heap 2.
        let (heap, _, _) = &slabs.place_with_gone(ALIGN, Want::Any, false, || unreachable!()).placed.unwrap();
        assert_eq!(*heap, 2);
        // A copy no heap's free bytes hold whole: the bump cursor of heap 2.
        let leases: Vec<_> = first.drain(10..11).map(|mut p| p.2.take_lease().unwrap()).collect();
        drop(leases);
        let (heap, _, _) = &slabs.place_with_gone(2 * ALIGN, Want::Any, false, || unreachable!()).placed.unwrap();
        assert_eq!(*heap, 2);
        drop(first);
    }

    #[test]
    fn heaps_reserved_are_counted_from_before_they_are_made_until_they_go() {
        let c = counts();
        let mut slabs = Slabs::<u32>::with_capacity(c, CARD_HEAP);
        let placing = slabs.place_with_gone(ALIGN, Want::Zeroed, false, || {
            // While the heap is made it is reserved, not kept.
            assert_eq!((c.reserved.load(Relaxed), c.kept.load(Relaxed)), (CARD_HEAP, 0));
            Some(1)
        });
        assert_eq!((c.reserved.load(Relaxed), c.kept.load(Relaxed)), (CARD_HEAP, CARD_HEAP));
        // A heap the host refuses is reserved no longer.
        set_next_of(&slabs, CARD_HEAP);
        assert!(slabs.place_with_gone(ALIGN, Want::Fresh, false, || None).placed.is_none());
        assert_eq!(c.reserved.load(Relaxed), CARD_HEAP);
        drop(placing);
        drop(slabs);
        assert_eq!((c.reserved.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
    }

    #[test]
    fn idle_card_spares_follow_pressure_and_spill_recovery() {
        for budget in [8_u64 << 30, 12 << 30, 16 << 30] {
            let f = crate::cardmem::Figures { budget, system: budget, used: 0 };
            let policy = |used, level, recovery| spare_idle(crate::cardmem::Figures { used, ..f }, false, level, recovery);
            assert_eq!(policy(0, 0, false), (budget <= 12 << 30).then_some((3_000, 90)));
            // A larger card first fills what its textures' heaps may hold free.
            let cold = f.target() / 5 * 4 + if budget > 12 << 30 { 1 << 30 } else { 0 };
            assert_eq!(policy(cold, 0, false), Some((3_000, 90)));
            if budget > 12 << 30 {
                assert_eq!(policy(cold - 1, 0, false), None);
            }
            assert_eq!(policy(0, 1, false), Some((1_000, 30)));
            assert_eq!(policy(f.target(), 0, false), Some((1_000, 30)));
            assert_eq!(policy(budget + 1, 0, false), Some((0, 0)));
            assert_eq!(policy(0, 0, true), Some((0, 0)));
        }
    }

    #[test]
    fn dirty_or_zeroing_space_does_not_make_a_slab_look_full() {
        let c = counts();
        let mut slabs = Slabs::<u32>::with_capacity(c, 8 * ALIGN);
        let mut made = 0;
        let mut copies = fill(&mut slabs, 15, ALIGN, Want::Zeroed, &mut made);
        let mut returned = copies.remove(0);
        drop(returned.2.take_lease());
        let first = &copies[0].2.slab;
        // One reusable hole in heap 1. Heap 2 has a fresh tail but six dirty ranges.
        let mut free = lock(&first.free);
        let at = free.dirty.take(ALIGN, ALIGN).unwrap();
        c.dirty.fetch_sub(ALIGN, Relaxed);
        free.zeroed(at, ALIGN);
        drop(free);
        for copy in &mut copies[8..] {
            drop(copy.2.take_lease());
        }
        let second = slabs.now.as_ref().unwrap();
        let mut free = lock(&second.free);
        assert_eq!(free.slack(), 7 * ALIGN);
        free.dirty.take(ALIGN, ALIGN).unwrap();
        c.dirty.fetch_sub(ALIGN, Relaxed);
        free.zeroing += ALIGN;
        assert_eq!(free.slack(), 7 * ALIGN);
        drop(free);
        let placed = slabs.place(ALIGN, || unreachable!()).unwrap();
        assert_eq!((placed.0, placed.1), (1, 0));
    }

    #[test]
    fn the_sweep_lets_only_an_empty_idle_heap_go() {
        let c = counts();
        let mut slabs = Slabs::<u32>::card(c);
        let placed = slabs.place(ALIGN, || Some(1)).unwrap();
        assert_eq!(c.kept.load(Relaxed), CARD_HEAP, "4 MiB card heaps on every card");
        // A copy in it: kept, idle or not.
        assert!(slabs.take_idle(|_| true).is_none());
        drop(placed);
        // Empty but not idle: kept.
        assert!(slabs.take_idle(|_| false).is_none());
        assert!(slabs.now.is_some());
        let gone = slabs.take_idle(|_| true);
        assert!(gone.is_some() && slabs.now.is_none());
        drop(gone);
        assert_eq!((c.kept.load(Relaxed), c.reserved.load(Relaxed)), (0, 0));
    }

    /// A route driven back and forth: a burst of copies made, then let go.
    /// The card's heaps are 4 MiB on every card, so a survivor keeps 4 MiB,
    /// and once the copies and their buffers are gone only the spare stays
    /// until the sweep lets it go.
    #[test]
    fn copy_heaps_roll_back_after_a_burst_of_copies_goes() {
        let c = counts();
        let owned = Mutex::new(Slabs::<u32>::card(c));
        let uploaded = Mutex::new(Slabs::<u32>::card(c));
        let mut made = 0;
        let mut burst = Vec::new();
        for slabs in [&owned, &uploaded] {
            // Sixty-four copies of 256 KiB: sixteen to a heap, four heaps each.
            burst.extend(fill(&mut lock(slabs), 64, 4 * ALIGN, Want::Zeroed, &mut made));
        }
        assert_eq!((made, c.kept.load(Relaxed)), (8, 8 * CARD_HEAP));
        // One survivor in the first heap of each producer; the rest go with
        // their buffers.
        let mut keep = Vec::new();
        for (i, mut copy) in burst.into_iter().enumerate() {
            if i % 64 == 0 {
                keep.push(copy);
            } else {
                drop(copy.2.take_lease());
            }
        }
        // A survivor keeps its own 4 MiB heap, plus each producer's spare.
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (2 * 4 * ALIGN, 4 * CARD_HEAP));
        for mut copy in keep {
            drop(copy.2.take_lease());
        }
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 2 * CARD_HEAP));
        // Pressure over: the sweep lets the spares go (at once past the budget).
        let f = crate::cardmem::Figures { budget: 16 << 30, system: 16 << 30, used: (16 << 30) + 1 };
        assert_eq!(spare_idle(f, false, 0, false), Some((0, 0)));
        let gone: Vec<_> = [&owned, &uploaded].into_iter().filter_map(|s| lock(s).take_idle(|_| true)).collect();
        assert_eq!(gone.len(), 2);
        drop(gone);
        assert_eq!((c.kept.load(Relaxed), c.reserved.load(Relaxed), c.dirty.load(Relaxed)), (0, 0, 0));
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. With `reuse`, a copy's buffer goes with it.
    /// Returns the copies placed, those left to commit, and the bytes of
    /// copies alive and of heaps kept at the end.
    fn churn(reuse: bool, life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let mut slabs = Slabs::<u32>::new(c);
        let mut alive: std::collections::BTreeMap<u32, Vec<(Placed<u32>, Option<Lease<u32>>)>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match slabs.place_with_gone(ALIGN, Want::Any, false, || Some(n)).placed {
                Some((_, _, mut p)) => {
                    placed += 1;
                    let lease = if reuse { p.take_lease() } else { None };
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push((p, lease)),
                        None => forever.push((p, lease)),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        for reuse in [false, true] {
            let (placed, committed, _, kept) = churn(reuse, |n| Some(200 + n % 300));
            assert_eq!((placed, committed), (200_000, 0));
            // The copies of about two heaps alive at the end.
            assert!(kept <= 3 * HEAP, "kept {kept}");
        }
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        for reuse in [false, true] {
            let (placed, committed, _, _) = churn(reuse, |n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
            assert_eq!(placed + committed, 200_000);
        }
    }

    /// One copy in seven kept for good pins every heap: without reuse, past
    /// the bound the rest are committed on their own; with it, the ranges
    /// of the others are placed again, every copy is placed, and the heaps
    /// kept hold little more than the copies alive.
    #[test]
    fn copies_kept_for_good_pin_heaps_only_without_reuse() {
        let (placed, committed, _, _) = churn(false, |n| (n % 7 != 0).then_some(300));
        assert!(
            placed > 0 && committed > 0,
            "placed {placed} committed {committed}"
        );
        let (placed, committed, live, kept) = churn(true, |n| (n % 7 != 0).then_some(300));
        assert_eq!((placed, committed), (200_000, 0));
        assert!(kept <= live + 3 * HEAP, "kept {kept} live {live}");
    }

    // VODKA v0.7.7 `f6426ea` 8 GB pieces (GPL-3.0-or-later).

    #[test]
    fn bin_heaps_hold_a_few_copies_of_their_class_and_shrink_with_slack() {
        assert_eq!(bin_capacity(ALIGN, 0), 8 * ALIGN);
        assert_eq!(bin_capacity(ALIGN, 64 << 20), 4 * ALIGN);
        assert_eq!(bin_capacity(ALIGN, 128 << 20), 2 * ALIGN);
        assert_eq!(bin_capacity(4 * ALIGN, 0), 2 << 20);
        // never past 2 MiB, never under one copy
        assert_eq!(bin_capacity(LARGEST, 0), 2 << 20);
        assert_eq!(bin_capacity(LARGEST, 1 << 30), 2 << 20);
        for bytes in (1..=CLASSES as u64).map(|k| k * ALIGN) {
            for slack in [0, 64 << 20, 128 << 20] {
                let cap = bin_capacity(bytes, slack);
                assert!(cap >= bytes && cap <= 2 << 20 && cap % bytes == 0, "{bytes} {slack}: {cap}");
            }
        }
        assert_eq!(Sizing::Fixed(CARD_HEAP).capacity(ALIGN, 1 << 30), CARD_HEAP);
    }

    #[test]
    fn copies_go_to_the_bin_of_their_producer_and_size_class() {
        assert_eq!((class(1), class(ALIGN), class(ALIGN + 1), class(LARGEST)), (0, 0, 1, CLASSES - 1));
        let is = |a: &Mutex<Slabs<ID3D12Heap>>, b: &Mutex<Slabs<ID3D12Heap>>| std::ptr::eq(a, b);
        assert!(is(card_slabs(false, 3 * ALIGN, false), &SLABS.0));
        assert!(is(card_slabs(true, 3 * ALIGN, false), &UPLOADED.0));
        assert!(is(card_slabs(false, 3 * ALIGN, true), &OWNED_BINS[2]));
        assert!(is(card_slabs(true, 3 * ALIGN - 1, true), &UPLOADED_BINS[2]));
        assert!(is(card_slabs(true, LARGEST, true), &UPLOADED_BINS[CLASSES - 1]));
        // (what no heap takes keeps the producer's heaps, which refuse it)
        assert!(is(card_slabs(false, 0, true), &SLABS.0));
        assert!(is(card_slabs(true, LARGEST + 1, true), &UPLOADED.0));
    }

    #[test]
    fn a_bin_fills_heaps_of_its_class_and_reuses_their_ranges_exactly() {
        let c = counts();
        let mut slabs = Slabs::<u32>::binned(c);
        let mut made = Vec::new();
        let mut placed: Vec<_> = (0..9)
            .map(|_| {
                slabs
                    .place_sized(ALIGN, Want::Zeroed, false, |cap| {
                        made.push(cap);
                        Some(made.len() as u32)
                    })
                    .placed
                    .unwrap()
            })
            .collect();
        // eight in a heap of eight copies, the ninth in a second, smaller with the slack
        assert_eq!(made, [8 * ALIGN, 8 * ALIGN]);
        assert_eq!(placed.iter().filter(|p| p.0 == 1).count(), 8);
        assert_eq!(c.kept.load(Relaxed), 16 * ALIGN);
        // a range given back (and zeroed) is the next copy's
        let (_, at, mut gone) = placed.remove(3);
        let lease = gone.take_lease().unwrap();
        drop(gone);
        drop(lease);
        let slab = slabs.older.iter().find_map(|(w, _)| w.upgrade()).unwrap();
        let (dirty_at, len) = lock(&slab.free).dirty.take_front(u64::MAX)[0];
        assert_eq!((dirty_at, len), (at, ALIGN));
        lock(&slab.free).zeroed(at, ALIGN);
        drop(slab);
        // (best fit: the exact hole of the older heap is filled first, then
        // the heap placed in last)
        let again = slabs.place_sized(ALIGN, Want::Zeroed, false, |_| unreachable!()).placed.unwrap();
        assert_eq!((again.0, again.1), (1, at));
        let rest: Vec<_> =
            (0..7).map(|_| slabs.place_sized(ALIGN, Want::Zeroed, false, |_| unreachable!()).placed.unwrap()).collect();
        assert!(rest.iter().all(|p| p.0 == 2));
        drop((placed, rest, again));
    }

    #[test]
    fn the_budget_gate_asks_the_card_only_when_set() {
        assert!(growth_allowed(false, CARD_HEAP, |_| unreachable!()));
        assert!(growth_allowed(true, CARD_HEAP, |cap| cap == CARD_HEAP));
        assert!(!growth_allowed(true, CARD_HEAP, |_| false));
        // a refused heap consumes nothing: the copy is committed on its own
        let c = counts();
        let slabs = Mutex::new(Slabs::<u32>::with_capacity(c, CARD_HEAP));
        let (out, spare) = place_card(&slabs, ALIGN, Want::Zeroed, false, false, |cap| {
            growth_allowed(true, cap, |_| false).then_some(1)
        });
        assert!(out.placed.is_none() && spare.is_none());
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
        let (out, _) = place_card(&slabs, ALIGN, Want::Zeroed, false, false, |cap| growth_allowed(true, cap, |_| true).then_some(2));
        assert_eq!(out.placed.as_ref().map(|p| (p.0, p.1)), Some((2, 0)));
    }

    #[test]
    fn tight_and_over_budget_the_last_heap_goes_with_its_last_copy() {
        for spare_gone in [false, true] {
            let c = counts();
            let slabs = Mutex::new(Slabs::<u32>::with_capacity(c, CARD_HEAP));
            let (mut out, spare) = place_card(&slabs, ALIGN, Want::Zeroed, false, spare_gone, |_| Some(1));
            let first = out.placed.take().unwrap();
            assert_eq!(spare.is_some(), spare_gone);
            drop((out, spare));
            // the next copy still goes to that heap while copies hold it
            let (mut out, spare) = place_card(&slabs, ALIGN, Want::Zeroed, false, spare_gone, |_| unreachable!());
            let second = out.placed.take().unwrap();
            assert_eq!((second.0, second.1), (1, ALIGN));
            drop((out, spare));
            assert_eq!(lock(&slabs).now.is_some(), !spare_gone);
            drop((first, second));
            // held as the spare, or gone with its copies
            let kept = if spare_gone { 0 } else { CARD_HEAP };
            assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, kept));
        }
    }

    #[test]
    fn a_spare_let_go_is_released_after_the_lock() {
        struct Probe(Weak<Mutex<Slabs<Arc<Probe>>>>, Arc<AtomicU64>);
        impl Drop for Probe {
            fn drop(&mut self) {
                if let Some(slabs) = self.0.upgrade() {
                    assert!(slabs.try_lock().is_ok(), "heap released under the placement lock");
                    self.1.fetch_add(1, Relaxed);
                }
            }
        }
        let c = counts();
        let slabs = Arc::new(Mutex::new(Slabs::with_capacity(c, CARD_HEAP)));
        let released = Arc::new(AtomicU64::new(0));
        let make = || Arc::new(Probe(Arc::downgrade(&slabs), released.clone()));
        let (out, spare) = place_card(&slabs, ALIGN, Want::Zeroed, false, false, |_| Some(make()));
        drop((out, spare));
        assert_eq!(released.load(Relaxed), 0);
        // over budget on a tight card, a placement that fails lets go of the empty spare
        set_next(&slabs, CARD_HEAP);
        let (out, spare) = place_card(&slabs, ALIGN, Want::Zeroed, false, true, |_| None);
        assert!(out.placed.is_none());
        drop((out, spare));
        assert_eq!(released.load(Relaxed), 1);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
    }

    #[test]
    fn sweeps_visit_only_enabled_card_pools() {
        assert_eq!(active_card_slabs(false).count(), 2);
        assert_eq!(active_card_slabs(true).count(), 2 + 2 * CLASSES);
    }

    #[test]
    fn dirty_heaps_are_collected_for_zeroing_and_the_rest_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32>::with_capacity(c, CARD_HEAP);
        let (_, _, mut a) = slabs.place(ALIGN, || Some(1)).unwrap();
        let kept = slabs.place(ALIGN, || unreachable!()).unwrap();
        drop(a.take_lease());
        let (mut dirty, mut gone) = (Vec::new(), Deferred::new());
        let held = lock(&slabs.now.as_ref().unwrap().free);
        slabs.collect_dirty(&mut dirty, &mut gone);
        assert_eq!((dirty.len(), gone.len()), (0, 1));
        drop(held);
        gone.clear();
        slabs.collect_dirty(&mut dirty, &mut gone);
        assert_eq!((dirty.len(), gone.len()), (1, 0));
        drop((a, dirty));
        // no copy machinery here: nothing to flush, and no host to ask
        flush_zeros();
        drop(kept);
    }
}
