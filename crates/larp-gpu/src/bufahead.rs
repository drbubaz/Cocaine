// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! `LARP_BUFFER_AHEAD=0|report|1` (default `1` ON; `0`/`off` disables).
//!
//! A buffer's host copy is normally created lazily on its first draw-time
//! fetch (`crate::shadow::find` / `found`), which can stall recording threads.
//! Small taken-buffer write closes call [`written`]. Descriptor writers can
//! also pass a view's address and length to that hook. The low-priority
//! `larp-bufahead` worker rechecks registrations in `crate::shadow::precreate`
//! before allocating. Work is bounded per frame (`LARP_BUFFER_AHEAD_FRAME_MB`,
//! `LARP_BUFFER_AHEAD_FRAME_N`) and by idle budget (`LARP_BUFFER_AHEAD_IDLE_MB`).
//! Ranges with nothing left to make do not wake it (`LARP_BUFFER_AHEAD_SKIP_MADE`).

use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak, mpsc};
use std::time::{Duration, Instant};

use crate::shadow::Shadow;

/// 0 off (`0`/`off`), 1 report, 2 on (`1`, default ON).
fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("LARP_BUFFER_AHEAD").unwrap_or_default();
        let m = match v.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => 0,
            "report" => 1,
            "" | "1" | "on" | "true" | "yes" => 2,
            other => {
                tracing::warn!(value = other, "LARP_BUFFER_AHEAD: 0, report, or 1; anything else is off");
                0
            }
        };
        if m != 0 {
            tracing::info!(
                "LARP_BUFFER_AHEAD={}: buffer writes tracked for background host copy creation (frame cap {} MB / {}, idle cap {} MB)",
                if m == 2 { "1" } else { "report" },
                frame_mb(),
                frame_n(),
                idle_mb()
            );
        }
        m
    })
}

#[inline]
pub(crate) fn on() -> bool {
    mode() != 0
}

fn env_u64(var: &str, default: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}
const DEFAULT_LEAD_MS: u64 = 2;
const DEFAULT_FRAME_MB: u64 = 64;
const DEFAULT_FRAME_N: u64 = 128;
const DEFAULT_IDLE_MB: u64 = 128;

fn lead_ms() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_LEAD_MS", DEFAULT_LEAD_MS))
}
fn frame_mb() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_FRAME_MB", DEFAULT_FRAME_MB))
}
fn frame_n() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_FRAME_N", DEFAULT_FRAME_N))
}
fn idle_mb() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_IDLE_MB", DEFAULT_IDLE_MB))
}

/// `LARP_BUFFER_AHEAD_SKIP_MADE` (default on; `0` hands every range, as
/// before): a range the worker could make nothing for is not handed to it.
fn skip_made() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::perf_flags::flag_on_default_on(std::env::var("LARP_BUFFER_AHEAD_SKIP_MADE").ok().as_deref())
    })
}

const REHAND_MS: u64 = 2_000;
const MOST_NOTED: usize = 32_768;
const NOTED_SHARDS: usize = 64;
const SHARD_MOST_NOTED: usize = MOST_NOTED / NOTED_SHARDS;
const MOST_QUEUED: usize = 16_384;
const WORKER_BATCH: usize = 64;
const AGE_FRAMES: u64 = 300;
const RECENT_SLOTS: usize = 8_192;
const RECENT_HASH_MASK: u64 = (1u64 << 48) - 1;
const RECENT_SEC_MOD: u64 = 0xffff;

#[derive(Clone, Copy)]
enum C {
    Handed,
    HandedMb,
    QueueDrops,
    NotedCleared,
    Made,
    MadeBytes,
    MadeNs,
    FoundMade,
    FoundNs,
    NoCopy,
    SkipFrame,
    SkipIdle,
    Used,
    NeverAged,
    NeverLetGo,
    SlowFetch,
    SlowFetchNs,
    Covered,
    SlowNotFinished,
    SlowSkipped,
    SlowOtherRange,
    SlowOtherCopy,
    SlowNotHanded,
    OtherCopyAlive,
}
const N: usize = C::OtherCopyAlive as usize + 1;
static CN: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static LEAD: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static MADE_LONGEST: AtomicU64 = AtomicU64::new(0);

#[inline]
fn add(c: C, n: u64) {
    CN[c as usize].fetch_add(n, Relaxed);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Queued,
    Made(usize),
    Found(usize),
    NoCopy,
    Skipped,
}

#[derive(Clone, Copy)]
struct Note {
    end: u64,
    first: Instant,
    state: State,
}

#[repr(align(64))]
struct NotedShard(Mutex<BTreeMap<u64, Note>>);

struct NotedTable([NotedShard; NOTED_SHARDS]);

impl NotedTable {
    const fn new() -> Self {
        Self([const { NotedShard(Mutex::new(BTreeMap::new())) }; NOTED_SHARDS])
    }

    #[inline]
    fn shard_ix(address: u64) -> usize {
        ((address >> 4) ^ (address >> 16) ^ (address >> 28)) as usize & (NOTED_SHARDS - 1)
    }

    #[inline]
    fn shard(&self, address: u64) -> &Mutex<BTreeMap<u64, Note>> {
        &self.0[Self::shard_ix(address)].0
    }

    /// Returns `(inserted, shard_cleared)`.
    fn note(&self, address: u64, end: u64, now: Instant, missing: bool) -> (bool, bool) {
        let mut noted = self.shard(address).lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = noted.get(&address)
            && n.end == end
            && (!missing || n.state == State::Queued)
            && now.saturating_duration_since(n.first) < Duration::from_millis(REHAND_MS)
        {
            return (false, false);
        }
        // Avoid freeing an entire tree while other writers wait. Reusing
        // an address in a full shard does not need another entry.
        let retired = (noted.len() >= SHARD_MOST_NOTED && !noted.contains_key(&address))
            .then(|| std::mem::take(&mut *noted));
        noted.insert(
            address,
            Note {
                end,
                first: now,
                state: State::Queued,
            },
        );
        drop(noted);
        (true, retired.is_some())
    }

    /// A delayed completion (including a frame retry) must not mark a
    /// newer hint for this address as completed and defeat deduplication.
    fn set_state(&self, hint: Hint, state: State) {
        let (address, len, first) = hint;
        if let Some(n) = self.shard(address).lock().unwrap_or_else(|e| e.into_inner()).get_mut(&address)
            && n.first == first && n.end == address + len
        {
            n.state = state;
        }
    }

    fn covering(&self, address: u64) -> Option<(u64, u64, Instant, State)> {
        // Search the exact start's shard first, including predecessors on
        // a miss. A subrange lookup need only lock each shard once.
        let first = Self::shard_ix(address);
        let mut best: Option<(u64, u64, Instant, State)> = None;
        for index in (first..self.0.len()).chain(0..first) {
            let candidate = self.0[index]
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .range(..=address)
                .rev()
                .take(64)
                .find(|(_, n)| n.end > address)
                .map(|(&start, n)| (start, n.end, n.first, n.state));
            if let Some(c) = candidate
                && best.is_none_or(|b| c.0 > b.0)
            {
                if c.0 == address {
                    return Some(c);
                }
                best = Some(c);
            }
        }
        best
    }
}

/// Lock-free direct-mapped same-second duplicate filter in front of [`NOTED`].
/// Every entry holds `(sec16 << 48) | hash48` with `sec16` in `1..=0xffff`,
/// strictly narrower than [`REHAND_MS`] (2,000 ms) so hot descriptor rewrites
/// fast-reject with a single `Relaxed` load and zero mutex traffic.
struct RecentFilter {
    start: OnceLock<Instant>,
    slots: [AtomicU64; RECENT_SLOTS],
}

impl RecentFilter {
    const fn new() -> Self {
        Self {
            start: OnceLock::new(),
            slots: [const { AtomicU64::new(0) }; RECENT_SLOTS],
        }
    }

    #[inline]
    fn packed(&self, address: u64, end: u64, now: Instant) -> (usize, u64) {
        let mut z = address ^ end.rotate_left(29).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let slot = ((z >> 48) as usize) & (RECENT_SLOTS - 1);
        let tag = z & RECENT_HASH_MASK;
        let origin = *self.start.get_or_init(|| now);
        let sec = now.saturating_duration_since(origin).as_secs();
        let word = (((sec % RECENT_SEC_MOD) + 1) << 48) | tag;
        (slot, word)
    }

    #[inline]
    fn seen(&self, slot: usize, word: u64) -> bool {
        self.slots[slot].load(Relaxed) == word
    }

    #[inline]
    fn remember(&self, slot: usize, word: u64) {
        if self.slots[slot].load(Relaxed) != word {
            self.slots[slot].store(word, Relaxed);
        }
    }
}

static NOTED: NotedTable = NotedTable::new();
static RECENT: RecentFilter = RecentFilter::new();

struct Ahead {
    copy: Weak<Shadow>,
    frame: u64,
}
// Only the worker and slow-fetch diagnostics touch this list. Ordinary
// consumers refund the charge directly through the copy's one-shot bit.
static AHEAD: Mutex<VecDeque<Ahead>> = Mutex::new(VecDeque::new());
static IDLE_BYTES: AtomicU64 = AtomicU64::new(0);

// Many recording threads, one worker. A full channel drops the hint
// without waiting. The ordinary draw-time lookup remains authoritative.
type Hint = (u64, u64, Instant);
static QUEUE: OnceLock<Option<mpsc::SyncSender<Hint>>> = OnceLock::new();

thread_local! {
    static DRAWING: Cell<bool> = const { Cell::new(false) };
    static CREATED: Cell<bool> = const { Cell::new(false) };
}

#[inline]
pub(crate) fn creating(len: u64) {
    IDLE_BYTES.fetch_add(len.next_multiple_of(1 << 16), Relaxed);
    CREATED.set(true);
}

pub(crate) struct Drawing(bool);

#[inline]
pub(crate) fn drawing() -> Option<Drawing> {
    if !on() {
        return None;
    }
    Some(Drawing(DRAWING.replace(true)))
}

impl Drop for Drawing {
    fn drop(&mut self) {
        DRAWING.set(self.0);
    }
}

#[inline(never)]
pub(crate) fn written(address: u64, len: u64) {
    hand(address, len, false);
}

/// The table just proved this taken buffer still needs a copy. A completed
/// hint for a prior allocation at the same address must not suppress it.
pub(crate) fn taken_missing(address: u64, len: u64) {
    hand(address, len, true);
}

/// Whether the worker can make nothing for title memory at `address`,
/// whatever is registered there: the fed graphics heap has one copy for all
/// of it, and a piece (`crate::pieces`) is a part of a buffer that stands,
/// found by its address and never in the table of title buffers.
fn never_made(address: u64, len: u64) -> bool {
    crate::heapfeed::holds(address, len) || crate::pieces::holds(address, len)
}

fn hand(address: u64, len: u64, missing: bool) {
    let mode = mode();
    if mode == 0 || address == 0 || len == 0 {
        return;
    }
    let Some(end) = address.checked_add(len) else {
        return;
    };
    // The title hands the graphics heap's memory out anew every frame, and
    // every streamed buffer is a new piece: the filters below do not know
    // these ranges.
    let skip = !missing && skip_made();
    if skip && never_made(address, len) {
        return;
    }
    let now = Instant::now();
    let (slot, recent_word) = RECENT.packed(address, end, now);
    if !missing && RECENT.seen(slot, recent_word) {
        return;
    }
    // The worker would only find this copy again, at the price of a wake-up.
    if skip && crate::shadow::has_copy(address, end) {
        RECENT.remember(slot, recent_word);
        return;
    }
    let (inserted, cleared) = NOTED.note(address, end, now, missing && mode == 2);
    if cleared {
        add(C::NotedCleared, 1);
    }
    RECENT.remember(slot, recent_word);
    if !inserted {
        return;
    }
    add(C::Handed, 1);
    add(C::HandedMb, len);
    if mode != 2 {
        return;
    }
    let hint = (address, len, now);
    if QUEUE.get_or_init(start_worker).as_ref().is_none_or(|q| q.try_send(hint).is_err()) {
        add(C::QueueDrops, 1);
        NOTED.set_state(hint, State::Skipped);
    }
}

fn start_worker() -> Option<mpsc::SyncSender<Hint>> {
    let (tx, rx) = mpsc::sync_channel(MOST_QUEUED);
    let spawned = std::thread::Builder::new().name("larp-bufahead".into()).spawn(move || worker(rx));
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "LARP_BUFFER_AHEAD: worker failed to start");
        return None;
    }
    Some(tx)
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    fn GetCurrentThread() -> *mut std::ffi::c_void;
}

fn remaining(limit_mb: u64, used: u64) -> u64 {
    limit_mb.saturating_mul(1 << 20).saturating_sub(used)
}

type Hints = VecDeque<Hint>;

// Fresh hints take precedence. Carry at most one batch across one frame
// boundary so a saturated burst cannot build up seconds of stale work.
fn refill(batch: &mut Hints, q: &mpsc::Receiver<Hint>, retry: &mut Hints, next_frame: bool) {
    batch.extend(q.try_iter().take(WORKER_BATCH - batch.len()));
    if next_frame {
        batch.extend(retry.drain(..retry.len().min(WORKER_BATCH - batch.len())));
    }
}

fn worker(q: mpsc::Receiver<Hint>) {
    // THREAD_PRIORITY_BELOW_NORMAL: stay below recording threads.
    // SAFETY: current thread pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), -1) };
    let mut frame = u64::MAX;
    let mut last_pruned = 0;
    let (mut frame_bytes, mut frame_count) = (0u64, 0u64);
    let mut batch = Hints::with_capacity(2 * WORKER_BATCH);
    let mut retried = 0;
    let mut retry = Hints::with_capacity(WORKER_BATCH);
    let mut retry_since = Instant::now();
    let count_cap = frame_n();
    let byte_cap = frame_mb();
    let idle_cap = idle_mb();
    loop {
        if batch.is_empty() {
            if retry.is_empty() {
                let Ok(hint) = q.recv() else { return };
                batch.push_back(hint);
            } else {
                while crate::frame::current() == frame && retry_since.elapsed() < Duration::from_millis(50) {
                    match q.recv_timeout(Duration::from_millis(2)) {
                        Ok(hint) => {
                            batch.push_back(hint);
                            break;
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    }
                }
            }
            let next = crate::frame::current() != frame;
            let pending = retry.len();
            refill(&mut batch, &q, &mut retry, next);
            retried = pending - retry.len();
            if next || batch.is_empty() {
                for hint in retry.drain(..) {
                    add(C::SkipFrame, 1);
                    NOTED.set_state(hint, State::Skipped);
                }
            }
        }
        let Some(hint @ (address, len, _)) = batch.pop_front() else { continue };
        let is_retry = batch.len() < retried;
        retried -= usize::from(is_retry);
        let now_frame = crate::frame::current();
        if now_frame != frame {
            // A boundary can also fall in the middle of a detached batch.
            retried += retry.len();
            batch.append(&mut retry);
            (frame, frame_bytes, frame_count) = (now_frame, 0, 0);
            age(now_frame, &mut last_pruned);
        }
        let frame_room = remaining(byte_cap, frame_bytes);
        let idle_room = remaining(idle_cap, IDLE_BYTES.load(Relaxed));
        if len > frame_room || frame_count >= count_cap {
            if !is_retry && count_cap != 0 && len <= remaining(byte_cap, 0) && retry.len() < WORKER_BATCH {
                if retry.is_empty() {
                    retry_since = Instant::now();
                }
                retry.push_back(hint);
                continue;
            }
            add(C::SkipFrame, 1);
            NOTED.set_state(hint, State::Skipped);
            continue;
        }
        if len > idle_room {
            add(C::SkipIdle, 1);
            NOTED.set_state(hint, State::Skipped);
            continue;
        }
        let began = Instant::now();
        CREATED.set(false);
        let copy = crate::shadow::precreate(address, len, frame_room.min(idle_room));
        let made = CREATED.get();
        let ns = began.elapsed().as_nanos() as u64;
        let Some(copy) = copy else {
            add(C::NoCopy, 1);
            NOTED.set_state(hint, State::NoCopy);
            continue;
        };
        let id = Arc::as_ptr(&copy) as usize;
        if made {
            let len = copy.span().1.next_multiple_of(1 << 16);
            add(C::Made, 1);
            add(C::MadeBytes, len);
            add(C::MadeNs, ns);
            MADE_LONGEST.fetch_max(ns, Relaxed);
            frame_count += 1;
            frame_bytes = frame_bytes.saturating_add(len);
            if copy.is_prefetched() {
                AHEAD.lock().unwrap_or_else(|e| e.into_inner()).push_back(Ahead {
                    copy: Arc::downgrade(&copy), frame: now_frame,
                });
            }
            NOTED.set_state(hint, State::Made(id));
        } else {
            add(C::FoundMade, 1);
            add(C::FoundNs, ns);
            NOTED.set_state(hint, State::Found(id));
        }
    }
}

// Only the worker appends, in frame order. Expire the due prefix each
// frame, and only occasionally visit younger entries to drop stale Weak
// handles. Consumption and final drop refund the idle budget immediately.
fn expired(created: u64, frame: u64) -> bool {
    frame.saturating_sub(created) > AGE_FRAMES
}

fn age(frame: u64, last_pruned: &mut u64) {
    let mut g = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    if IDLE_BYTES.load(Relaxed) == 0 {
        g.clear();
        *last_pruned = frame;
        return;
    }
    while g.front().is_some_and(|a| expired(a.frame, frame)) {
        let a = g.pop_front().unwrap();
        if let Some(copy) = a.copy.upgrade() && copy.take_prefetch() {
            refund(copy.span().1, C::NeverAged);
        }
    }
    if frame.saturating_sub(*last_pruned) >= 16 {
        g.retain(|a| a.copy.upgrade().is_some_and(|copy| copy.is_prefetched()));
        *last_pruned = frame;
    }
}

// Exactly one of consume, expiration and final drop owns the charge.
#[inline]
fn refund(len: u64, reason: C) {
    IDLE_BYTES.fetch_sub(len.next_multiple_of(1 << 16), Relaxed);
    add(reason, 1);
}

pub(crate) fn used(len: u64) {
    refund(len, C::Used);
}

pub(crate) fn discarded(len: u64) {
    refund(len, C::NeverLetGo);
}

#[inline]
pub(crate) fn fetch_begin() -> Option<Instant> {
    (on() && DRAWING.get()).then(Instant::now)
}

pub(crate) fn fetch_end(began: Option<Instant>, address: u64, len: u64, copy: usize) {
    let Some(began) = began else { return };
    let ns = began.elapsed().as_nanos() as u64;
    if ns < 1_000_000 {
        return;
    }
    add(C::SlowFetch, 1);
    add(C::SlowFetchNs, ns);
    let noted = NOTED.covering(address);
    let Some((start, end, first, state)) = noted else {
        LEAD[0].fetch_add(1, Relaxed);
        add(C::SlowNotHanded, 1);
        return;
    };
    let lead = began.saturating_duration_since(first).as_secs_f64() * 1e3;
    let bucket = match lead {
        l if l < 1.0 => 1,
        l if l < 5.0 => 2,
        l if l < 20.0 => 3,
        l if l < 100.0 => 4,
        _ => 5,
    };
    LEAD[bucket].fetch_add(1, Relaxed);
    if lead >= lead_ms() as f64 {
        add(C::Covered, 1);
    }
    if mode() != 2 {
        return;
    }
    if (start, end) != (address, address.saturating_add(len)) {
        add(C::SlowOtherRange, 1);
        return;
    }
    match state {
        State::Queued => add(C::SlowNotFinished, 1),
        State::Skipped => add(C::SlowSkipped, 1),
        State::Made(id) | State::Found(id) if id != copy => {
            add(C::SlowOtherCopy, 1);
            let alive = AHEAD
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .any(|a| a.copy.as_ptr() as usize == id && a.copy.upgrade().is_some_and(|copy| copy.is_prefetched()));
            if alive {
                add(C::OtherCopyAlive, 1);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn age_only_removes_the_expired_prefix_including_frame_gaps() {
        let mut ages = VecDeque::from([1, 1, 2, 5, 5, 20]);
        for (frame, left) in [(301, 6), (302, 4), (306, 1), (320, 1), (321, 0)] {
            while ages.front().is_some_and(|a| expired(*a, frame)) {
                ages.pop_front();
            }
            assert_eq!(ages.len(), left);
        }
    }

    #[test]
    fn taken_reuse_bypasses_completed_hints_but_coalesces_pending_work() {
        let notes = NotedTable::new();
        let t = Instant::now();
        for state in [State::Made(1), State::Found(2), State::Skipped, State::NoCopy] {
            let _ = notes.note(32, 64, t, true);
            assert!(!notes.note(32, 64, t, true).0);
            notes.set_state((32, 32, t), state);
            assert!(!notes.note(32, 64, t, false).0);
            assert!(notes.note(32, 64, t, true).0);
        }
        assert!(notes.note(32, 64, t + Duration::from_millis(REHAND_MS), true).0);
        assert!(notes.note(32, 96, t, true).0);
    }

    #[test]
    fn old_worker_result_cannot_complete_a_replacement_hint() {
        let notes = NotedTable::new();
        let t = Instant::now();
        let later = t + Duration::from_millis(REHAND_MS);
        assert!(notes.note(32, 64, t, true).0);
        assert!(notes.note(32, 96, t, true).0);
        notes.set_state((32, 32, t), State::Made(1));
        assert!(!notes.note(32, 96, t, true).0);
        assert!(notes.note(32, 96, later, true).0);
        notes.set_state((32, 64, t), State::Skipped);
        assert!(!notes.note(32, 96, later, true).0);
        notes.set_state((32, 64, later), State::Made(2));
        assert!(notes.note(32, 96, later, true).0);
    }

    #[test]
    fn refill_preserves_fifo_and_prioritizes_new_hints_over_carry() {
        let mut batch = Hints::new();
        let now = Instant::now();
        let (tx, q) = mpsc::sync_channel(WORKER_BATCH + 3);
        for i in 0..WORKER_BATCH as u64 + 3 {
            tx.try_send((i, 16, now)).unwrap();
        }
        assert!(matches!(tx.try_send((99, 16, now)), Err(mpsc::TrySendError::Full(_))));
        let mut retry: Hints = (100..100 + WORKER_BATCH as u64).map(|i| (i, 32, now)).collect();
        refill(&mut batch, &q, &mut retry, false);
        assert_eq!(batch.len(), WORKER_BATCH);
        assert_eq!(retry.len(), WORKER_BATCH);
        assert!(batch.drain(..).eq((0..WORKER_BATCH as u64).map(|i| (i, 16, now))));
        refill(&mut batch, &q, &mut retry, true);
        assert_eq!(batch.len(), WORKER_BATCH);
        assert!(q.try_recv().is_err());
        assert_eq!(retry.len(), 3);
        assert_eq!(batch[0], (WORKER_BATCH as u64, 16, now));
        assert_eq!(batch[3], (100, 32, now));
        batch.clear();
        refill(&mut batch, &q, &mut retry, false);
        assert!(batch.is_empty());
        refill(&mut batch, &q, &mut retry, true);
        assert_eq!(batch.len(), 3);
        assert!(retry.is_empty());
    }

    #[test]
    fn misses_never_create_loose_windows() {
        let data = [0u8; 128];
        let address = data.as_ptr() as u64;
        assert!(crate::shadow::precreate(address, 128, 4 << 20).is_none());
        assert!(crate::shadow::precreate(u64::MAX, 128, 4 << 20).is_none());
    }

    #[test]
    fn a_range_with_no_copy_is_still_handed() {
        let data = [0u8; 4096];
        let address = data.as_ptr() as u64;
        assert!(!never_made(address, 4096));
        assert!(!crate::shadow::has_copy(address, address + 4096));
        assert!(!crate::shadow::has_copy(address, address));
        assert!(!crate::shadow::has_copy(u64::MAX, 128));
        if !on() {
            return;
        }
        written(address, 4096);
        let noted = NOTED.covering(address).map(|(start, end, ..)| (start, end));
        assert_eq!(noted, Some((address, address + 4096)));
    }

    #[test]
    fn limits_saturate_and_charge_full_allocations() {
        assert_eq!(remaining(1, 1 << 20), 0);
        assert_eq!(remaining(1, 2 << 20), 0);
        assert_eq!(remaining(1, (1 << 20) - 15), 15);
        assert_eq!(remaining(u64::MAX, 1), u64::MAX - 1);
    }

    #[test]
    fn nested_draws_restore_the_previous_scope() {
        let outer = drawing();
        assert_eq!(fetch_begin().is_some(), on());
        drop(drawing());
        assert_eq!(fetch_begin().is_some(), on());
        drop(outer);
        assert!(fetch_begin().is_none());
    }

    #[test]
    fn gunfight_defaults_raise_burst_caps_without_raising_idle_budget() {
        assert_eq!(DEFAULT_FRAME_N, 128);
        assert_eq!(DEFAULT_FRAME_MB, 64);
        assert_eq!(DEFAULT_IDLE_MB, 128);
        assert_eq!(DEFAULT_LEAD_MS, 2);
        assert_eq!(MOST_QUEUED, 16_384);
        assert_eq!(SHARD_MOST_NOTED * NOTED_SHARDS, MOST_NOTED);
    }

    #[test]
    fn recent_filter_and_sharded_noted_deduplicate_without_dropping_distinct_ranges() {
        let recent = RecentFilter::new();
        let noted = NotedTable::new();
        let t0 = Instant::now();
        let (slot_a, word_a) = recent.packed(0x10_0000, 0x10_0100, t0);
        let (slot_b, word_b) = recent.packed(0x10_0000, 0x10_0200, t0);
        assert!(!recent.seen(slot_a, word_a));
        assert_eq!(noted.note(0x10_0000, 0x10_0100, t0, false), (true, false));
        recent.remember(slot_a, word_a);
        assert!(recent.seen(slot_a, word_a));
        // Different length at the same start address is not suppressed.
        assert!(!recent.seen(slot_b, word_b));
        assert_eq!(noted.note(0x10_0000, 0x10_0200, t0, false), (true, false));
        // Within REHAND_MS after the 1-second recent bucket rolls over, NOTED still deduplicates.
        let t1 = t0 + Duration::from_millis(1_100);
        let (slot_a1, word_a1) = recent.packed(0x10_0000, 0x10_0100, t1);
        assert!(!recent.seen(slot_a1, word_a1));
        assert_eq!(noted.note(0x10_0000, 0x10_0200, t1, false), (false, false));
        // Past REHAND_MS, the range is handed again.
        let t2 = t0 + Duration::from_millis(REHAND_MS + 100);
        assert_eq!(noted.note(0x10_0000, 0x10_0200, t2, false), (true, false));
        // Sharded covering lookup returns the closest range covering `address`.
        assert_eq!(noted.note(0x20_0000, 0x20_4000, t2, false), (true, false));
        assert_eq!(noted.note(0x20_1000, 0x20_2000, t2, false), (true, false));
        assert_eq!(noted.covering(0x20_1800).map(|(s, e, _, _)| (s, e)), Some((0x20_1000, 0x20_2000)));
        assert_eq!(noted.covering(0x20_3000).map(|(s, e, _, _)| (s, e)), Some((0x20_0000, 0x20_4000)));
        noted.set_state((0x20_1000, 0x1000, t2), State::Made(7));
        assert!(matches!(noted.covering(0x20_1800).map(|(_, _, _, st)| st), Some(State::Made(7))));
    }

    #[test]
    fn sharded_noted_overflow_clears_only_the_full_shard() {
        let noted = NotedTable::new();
        let now = Instant::now();
        let target_shard = NotedTable::shard_ix(0);
        let peer = (1u64..1024)
            .map(|i| i << 4)
            .find(|&addr| NotedTable::shard_ix(addr) != target_shard)
            .expect("peer address in a different shard");
        assert_eq!(noted.note(peer, peer + 16, now, false), (true, false));
        let mut same_shard = (1u64..)
            .map(|i| i << 4)
            .filter(|&addr| NotedTable::shard_ix(addr) == target_shard);
        for _ in 0..SHARD_MOST_NOTED {
            let addr = same_shard.next().unwrap();
            let (inserted, cleared) = noted.note(addr, addr + 16, now, false);
            assert!(inserted && !cleared);
        }
        let existing = *noted.shard(0).lock().unwrap().keys().next().unwrap();
        assert_eq!(noted.note(existing, existing + 32, now, false), (true, false));
        let overflow_addr = same_shard.next().unwrap();
        let (inserted, cleared) = noted.note(overflow_addr, overflow_addr + 16, now, false);
        assert!(inserted && cleared);
        assert_eq!(noted.covering(peer + 4).map(|(s, e, _, _)| (s, e)), Some((peer, peer + 16)));
    }

    #[test]
    fn concurrent_recent_and_noted_deduplicate_across_six_threads() {
        let recent = Arc::new(RecentFilter::new());
        let noted = Arc::new(NotedTable::new());
        let inserted = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let now = Instant::now();
        let ranges = 256u64;
        std::thread::scope(|scope| {
            for _ in 0..6 {
                let recent = Arc::clone(&recent);
                let noted = Arc::clone(&noted);
                let inserted = Arc::clone(&inserted);
                scope.spawn(move || {
                    for _round in 0..4u64 {
                        for i in 0..ranges {
                            let addr = 0x40_0000 + i * 0x100;
                            let end = addr + 0x80;
                            let (slot, word) = recent.packed(addr, end, now);
                            if recent.seen(slot, word) {
                                continue;
                            }
                            let (did_insert, cleared) = noted.note(addr, end, now, false);
                            assert!(!cleared);
                            recent.remember(slot, word);
                            if did_insert {
                                inserted.fetch_add(1, Relaxed);
                            }
                        }
                    }
                });
            }
        });
        assert_eq!(inserted.load(Relaxed), ranges);
    }
}
