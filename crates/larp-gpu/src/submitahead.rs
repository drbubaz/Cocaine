//! `LARP_SUBMIT_AHEAD` (on by default via [`DEFAULT_ON`]; `0`, `off`, `false`
//! or `no` turns it off): offloads the title's queue submissions and
//! subsequent queue `Signal`/`Wait` calls onto a dedicated layer thread
//! (`larp-submit-ahead`), preserving strict call order while letting the
//! title's `ExecuteCommandLists` return as soon as host-side command lists are
//! detached.
//!
//! Ported from LarpCity PR #5706 (`LARP_SUBMIT_AHEAD`, GPL-3.0-or-later) and
//! adapted to VODKA's queue (`VecDeque<Held>`, `WAITING_LEN` mirror,
//! `Releaser::Queue` pass accounting).
//!
//! What runs where:
//! - On the title's thread, at `ExecuteCommandLists`: what touches the title's
//!   lists (`crate::list::detach`, `detach_parts` from the first list cut at a
//!   memory-value wait, and frame-generation's note of an upscaler dispatch).
//!   The title may reset its lists immediately once the call returns: the
//!   detached host sides (`crate::list::Detached`: its `HostList`, upload
//!   memory and draw state) are owned by the queued call, exactly as with a
//!   submission a waiting queue holds (`Held::Run`, "the title may reset the
//!   list meanwhile").
//! - On `larp-submit-ahead`, in the order of the title's calls across all
//!   queues: submission preparation and host `ExecuteCommandLists`
//!   (`crate::queue::Ahead::run`), plus any queue `Signal` or `Wait` made while
//!   queued calls are still pending.
//!
//! Drain points ([`drain`]) where the title thread waits until every call
//! queued so far has executed: `PresentX`, final queue `Release`, blocking
//! `SetEventOnCompletion` with no event handle, and a null-queue
//! `ExecuteCommandLists`. (Upstream also drains on queue `Suspend`; this tree
//! has no queue suspend method, so there is no such drain point here.)
//! Fences still signal when their flights land after the worker submits them,
//! so title fence waits remain ordered.
//!
//! Lease lifetimes are thread-independent: [`keep_small`](crate::host)'s
//! `(lease, list)` holds and `Deferred::copies_held` travel with the
//! detached lists and are kept until the flight the worker's `execute_late`
//! starts lands, whichever thread started it. `cardzones::frame()` runs on
//! the title's present after the present drain, so no detached list can race
//! it. A [`Work::Written`] submission (`LARP_SUBMIT_AHEAD_WAIT=worker`) holds
//! its lists' recordings from the close on the title's thread until its
//! lists of ours are detached here (`crate::list::ThinMade`): the title may
//! reset its lists meanwhile, and a recording let go of earlier gives its
//! list of ours, host list still attached, to the next recording.
//!
//! Disabled automatically when `LARP_GPU_TIMING` is enabled (no late flights).
//! Logs a periodic summary line alongside the frame line ([`line`]).
//!
//! Wake latency: a worker whose line runs dry spins for the next call for
//! [`IDLE_SPIN`] before it parks ([`Spin`]): the title's calls come in
//! bursts (a submission, then its signal and the next wait), and a park and
//! wake between them is a gap on the card where nothing was sent yet. The
//! spin backs off after [`MISSES_TO_PARK`] dry spins in a row (loading,
//! menus) and comes back once a park ends within [`REARM`]. A producer wakes
//! the worker only when it is parked ([`Line::parked`]). A drain spins on the
//! lock-free done count for [`DRAIN_SPIN`] before it waits on the line.
//!
//! Coalesced calls (`LARP_WDDM_BATCH`, default on): the run of calls queued
//! back to back at the front of the line (queue `Signal` / `Wait` calls and
//! title submissions alike, at most [`CALL_GROUP_MOST`]) is taken from the
//! line at once ([`take_group`]) and run back to back, one lock round trip
//! and one drain broadcast for the run instead of one each, so the
//! submission behind a call (or behind another submission) goes to the host
//! queue with no trip through the line's lock between their
//! `ExecuteCommandLists` (the card's "a submission sent and not begun"
//! gaps). Each submission still goes to the host as its own submission, in
//! order: nothing is reordered, merged across a host fence signal, or held
//! back. A drain registered before the take whose target lies inside the run
//! is woken as soon as its last call has run ([`finish_early`]); one
//! registered later waits for everything pushed before it, the whole run
//! included, as before. Adapted from larp-more-better v0.6.3's
//! `LARP_WDDM_BATCH` (GPL-3.0-or-later).
//!
//! Translate ahead (`LARP_SUBMIT_AHEAD_PREWAIT`, on by default; `0`, `off`,
//! `false` or `no` turns it off; only with [`waits_for_translation`]): a
//! [`Work::Written`] submission's translation is waited for (and helped
//! with) on a second thread, `larp-submit-translate`, in the line's order,
//! while `larp-submit-ahead` prepares and sends the calls before it. At its
//! turn the worker sends it as before, or waits for the rest of the
//! translation the other thread is waiting for, or waits for it itself when
//! that thread has not come to it ([`Prewait`]). Only the wait moves: what
//! reaches the host (submission preparation, host `ExecuteCommandLists`,
//! queue signals and waits, drains) is still done by the worker alone, in
//! the title's order. The translate-ahead thread takes a submission only
//! once the one before it is translated, so a later submission's lists are
//! never put before an earlier one's in the translators' line.
//!
//! With direct recording (the default), no written lists exist. Offer the
//! same thread the copy-step index, refresh batches, shader write ranges
//! and compare unions of large detached submissions. Only the worker
//! reads title memory or executes a refresh. It can take an unclaimed submission
//! immediately and use its usual preparation path. No title pointers,
//! flight snapshots, queue locks or write-watch reads cross this boundary.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether `LARP_SUBMIT_AHEAD` is on when unset, and whether its submissions
/// then wait for their translation on the worker (`LARP_SUBMIT_AHEAD_WAIT`
/// unset): the A/B-tested pair (`=1` with `=worker`) becomes the default
/// when this is `true`. Explicit values win either way.
const DEFAULT_ON: bool = true;

/// How long `larp-submit-ahead` spins for the next call once its line runs
/// dry, before it parks ([`Spin`]).
const IDLE_SPIN: Duration = Duration::from_micros(100);
/// Dry spins in a row after which the worker parks at once ([`Spin`]).
const MISSES_TO_PARK: u8 = 8;
/// A park that ended within this turns spinning back on ([`Spin`]).
const REARM: Duration = Duration::from_micros(500);
/// How long a drain spins on the lock-free done count before it waits.
const DRAIN_SPIN: Duration = Duration::from_micros(50);

/// Maximum queued calls before the title thread waits for room (counted).
/// Sized above 50-60 submission/frame cop-gunfight bursts plus interleaved
/// queue signals and waits so producers do not stall mid-frame.
const MOST_QUEUED: usize = 128;
/// Drain the available burst in one lock acquisition. Never wait to fill it.
const CALL_GROUP_MOST: usize = MOST_QUEUED;
/// Amortize the slot and wake over a batch, never a lone list or wait.
const PREP_MIN_LISTS: usize = 8;

/// Whether a switch value turns a default-on feature off (`0`, `off`,
/// `false`, `no`; any case, surrounding blanks ignored).
fn opted_out(v: &str) -> bool {
    let v = v.trim();
    v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no")
}

/// A default-on switch's state for its value (`None`: unset): on unless
/// [`opted_out`].
fn default_on(value: Option<&str>) -> bool {
    !value.is_some_and(opted_out)
}

/// A default-off switch's state (`None`: unset): on only for an explicit opt-in.
fn default_off(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1"
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

/// A switch's state for its value (`None`: unset) with its `default`.
fn switch(value: Option<&str>, default: bool) -> bool {
    if default { default_on(value) } else { default_off(value) }
}

/// Whether `LARP_SUBMIT_AHEAD` is active ([`DEFAULT_ON`] when unset;
/// `1|on|true|yes` turns it on, `0|off|false|no` off). Read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_SUBMIT_AHEAD").ok();
        if !switch(asked.as_deref(), DEFAULT_ON) {
            tracing::info!(
                default = DEFAULT_ON,
                "submit ahead (LARP_SUBMIT_AHEAD): title queue calls run on the title's threads"
            );
            return false;
        }
        if !crate::host::late() {
            // A warning only when it was asked for by name.
            if asked.is_some() {
                tracing::warn!("submit ahead (LARP_SUBMIT_AHEAD): requires late submission, and LARP_GPU_TIMING is set; off");
            } else {
                tracing::info!("submit ahead (LARP_SUBMIT_AHEAD): off while LARP_GPU_TIMING is set (no late submission)");
            }
            return false;
        }
        tracing::info!(
            default = DEFAULT_ON,
            "submit ahead (LARP_SUBMIT_AHEAD): title queue calls run in order on larp-submit-ahead; \
             ExecuteCommandLists returns once host lists are detached"
        );
        true
    })
}

/// `LARP_SUBMIT_AHEAD_WAIT`'s value: whether submissions whose lists' calls
/// are written down (`crate::list::thin_on`) wait for their translation on
/// `larp-submit-ahead` rather than on the title's thread. Unset: the worker
/// when [`DEFAULT_ON`], else the title's thread (latency as in 0.4.3);
/// `worker` opts in, any other value keeps the title's thread, to A/B
/// smoothness against latency. Adapted from tequila-smooth Wave 12D, after
/// NEAT v0.2.0 50a7f84, GPL-3.0-or-later.
fn wait_here(asked: Option<&str>, default: bool) -> bool {
    asked.map_or(default, |v| v.trim().eq_ignore_ascii_case("worker"))
}

/// Whether written-down submissions wait for their translation on
/// `larp-submit-ahead` ([`wait_here`]): `ExecuteCommandLists` closes them
/// and queues a [`Work::Written`] ([`push_written`]). Read once, only while
/// submit ahead is on.
pub(crate) fn waits_for_translation() -> bool {
    static HERE: OnceLock<bool> = OnceLock::new();
    *HERE.get_or_init(|| {
        let here = on() && wait_here(std::env::var("LARP_SUBMIT_AHEAD_WAIT").ok().as_deref(), DEFAULT_ON);
        tracing::info!(
            here,
            "submit ahead: deferred lists' translation waited for on {} (LARP_SUBMIT_AHEAD_WAIT=title|worker)",
            if here { "larp-submit-ahead" } else { "the title's thread" }
        );
        here
    })
}

/// The submit worker's own switches, on by default
/// (`LARP_SUBMIT_AHEAD_SEND_AS_PREPARED`, `LARP_SUBMIT_AHEAD_UNTHROTTLE`).
fn enabled(name: &str) -> bool {
    default_on(std::env::var(name).ok().as_deref())
}

/// Keep the first call and its immediate successor eligible for early sends.
/// With two title submissions already outstanding, avoid splitting another
/// call into multiple flights (and more helper/epilogue passes). Queue waits
/// and signals alone never imply that there is work to overlap preparation.
/// An explicit send-as-prepared setting takes precedence over this hint.
pub(crate) fn send_as_prepared() -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        std::env::var("LARP_SUBMIT_AHEAD_SEND_AS_PREPARED").ok().map(|s| !opted_out(&s))
    });
    let early = allow_split(asked, crate::perf_flags::wddm_batch(), OUTSTANDING.load(Relaxed));
    if !early && asked.is_none() {
        add(WHOLE, 1);
    }
    early
}

fn allow_split(asked: Option<bool>, batch: bool, outstanding: u64) -> bool {
    asked.unwrap_or(!batch || outstanding < 2)
}

/// Scheduling hint only. Never used for ordering or drain completion.
static OUTSTANDING: AtomicU64 = AtomicU64::new(0);

/// A call queued for `larp-submit-ahead`.
enum Work {
    /// A detached title submission.
    Lists(crate::queue::Ahead),
    /// A title submission whose lists' translation is waited for here, or
    /// ahead on `larp-submit-translate` ([`Prewait`]), before it is detached
    /// (`LARP_SUBMIT_AHEAD_WAIT=worker`).
    Written(Slot),
    /// Direct recording: the host lists already exist.
    Prepare(DirectSlot),
    /// A queue `Signal` or `Wait` (no heap allocation).
    Fence(crate::queue::FenceCall),
    /// Generic closure used by unit tests.
    #[cfg(test)]
    Call(Box<dyn FnOnce() + Send>),
}

/// Pending calls in FIFO order, plus monotonic pushed/done counters.
struct Line {
    queue: VecDeque<(Work, Instant)>,
    pushed: u64,
    done: u64,
    blocked_producers: usize,
    drains: VecDeque<u64>,
    /// The worker waits on [`GIVEN`]: a push must wake it. Not while it runs
    /// a group or spins ([`Spin`]), when it looks at the line again anyway.
    parked: bool,
}

impl Line {
    const fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            pushed: 0,
            done: 0,
            blocked_producers: 0,
            drains: VecDeque::new(),
            parked: false,
        }
    }

    fn register_drain(&mut self, target: u64) {
        // Targets are snapshots of pushed under the line lock. Keep all
        // distinct targets so a second waiter cannot miss its boundary
        // while still waking up from the first broadcast.
        if self.drains.back().is_none_or(|&last| last < target) {
            self.drains.push_back(target);
        }
    }

    fn finish(&mut self, calls: usize) -> bool {
        self.done += calls as u64;
        let mut wake = false;
        while self.drains.front().is_some_and(|&at| at <= self.done) {
            self.drains.pop_front();
            wake = true;
        }
        wake
    }

    fn publish(&mut self, calls: usize) -> bool {
        let wake = self.finish(calls);
        DONE.store(self.done, Release);
        if wake {
            DRAIN_AT.store(self.drains.front().copied().unwrap_or(0), Release);
        }
        wake
    }
}

static LINE: Mutex<Line> = Mutex::new(Line::new());
/// Signalled when an idle worker gets work.
static GIVEN: Condvar = Condvar::new();
/// Signalled when the worker takes a call and a producer needs room.
static ROOM: Condvar = Condvar::new();
/// Signalled when the earliest pending drain reaches its target.
static RAN: Condvar = Condvar::new();
/// Lock-free mirror of [`Line::pushed`] and [`Line::done`] for [`busy`] (updated under [`LINE`]).
static PUSHED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
/// Lock-free mirror of the first of [`Line::drains`] (0: none; updated under
/// [`LINE`]): the worker looks at it between the calls of a group.
static DRAIN_AT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// True on the `larp-submit-ahead` worker thread.
    static WORKER: Cell<bool> = const { Cell::new(false) };
    /// The call the worker runs, by its place in [`Line::pushed`] (0: none).
    static CALL: Cell<u64> = const { Cell::new(0) };
    /// [`CALL`] while its own lists are sent ([`own_lists`]), else 0.
    static SENDING: Cell<u64> = const { Cell::new(0) };
}

/// Waits of the title's queues passed so far ([`wait_passed`]).
static PASSED: AtomicU64 = AtomicU64::new(0);

/// A queue of the title's passed a wait: the title may have written what the
/// lists behind it read until then.
pub(crate) fn wait_passed() {
    PASSED.fetch_add(1, Release);
}

/// A point in what the title gives its queues: the calls queued and the waits
/// passed so far. Title memory read after it holds what the title wrote
/// before each of them.
#[derive(Clone, Copy, Default)]
pub(crate) struct Moment {
    calls: u64,
    passed: u64,
}

impl Moment {
    pub(crate) fn now() -> Self {
        Self { calls: PUSHED.load(Acquire), passed: PASSED.load(Acquire) }
    }

    /// Whether title memory read after this moment holds what the lists of
    /// call `call` ([`sending`]) read, sent now: the call was queued, and
    /// each wait passed since, any queue's, was passed.
    pub(crate) fn covers(self, call: u64) -> bool {
        self.covers_at(call, PASSED.load(Acquire))
    }

    fn covers_at(self, call: u64, passed: u64) -> bool {
        call != 0 && self.calls >= call && self.passed == passed
    }
}

/// Sends the lists the title gave with the call the worker runs now, no wait
/// before them in their queue.
pub(crate) fn own_lists<R>(send: impl FnOnce() -> R) -> R {
    SENDING.set(CALL.get());
    let sent = send();
    SENDING.set(0);
    sent
}

/// The title's call whose own lists this thread sends now (0: none, or not
/// known), for [`Moment::covers`].
pub(crate) fn sending() -> u64 {
    SENDING.get()
}

fn lock() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether any queued calls have not yet finished running. False when off.
pub(crate) fn busy() -> bool {
    on() && PUSHED.load(Acquire) != DONE.load(Acquire)
}

/// Reason the title thread drained the worker ([`drain`]).
#[derive(Clone, Copy)]
pub(crate) enum Drain {
    Present = 0,
    Fence = 1,
    Release = 2,
    Other = 3,
}

// Per-interval telemetry counters.
const CALLS: usize = 0;
const LISTS: usize = 1;
const OTHER: usize = 2;
const TAKE_US: usize = 3;
const RUN_US: usize = 4;
const DELAY_US: usize = 5;
const DELAY_MOST_US: usize = 6;
const QUEUED_MOST: usize = 7;
const FULL: usize = 8;
const FULL_US: usize = 9;
const RUNS: usize = 10;
/// Drains that waited, and their microseconds, by [`Drain`] (2 slots each).
const DRAINS: usize = 11;
/// Runs begun more than [`LATE_US`] after enqueue.
const LATE: usize = DRAINS + 8;
/// Queue calls run in a group behind another ([`take_group`]).
const GROUPED: usize = LATE + 1;
const WHOLE: usize = GROUPED + 1;
/// Idle spins of the worker that found a call, and parks ([`Spin`]).
const SPUN: usize = WHOLE + 1;
const PARKS: usize = SPUN + 1;
/// Drains met while spinning, without the line's lock ([`DRAIN_SPIN`]).
const DRAIN_SPUN: usize = PARKS + 1;
/// Written submissions translated ahead ([`Prewait`]); the worker's waits
/// for the rest of them, for those it waited for itself, and the
/// translate-ahead thread's waits (microseconds).
const AHEAD_MADE: usize = DRAIN_SPUN + 1;
const AHEAD_WAIT_US: usize = AHEAD_MADE + 1;
const SELF_WAIT_US: usize = AHEAD_WAIT_US + 1;
const AHEAD_US: usize = SELF_WAIT_US + 1;
const DIRECT_OFFERED: usize = AHEAD_US + 1;
const DIRECT_MADE: usize = DIRECT_OFFERED + 1;
const DIRECT_LISTS: usize = DIRECT_MADE + 1;
const DIRECT_US: usize = DIRECT_LISTS + 1;
const DIRECT_WAIT_US: usize = DIRECT_US + 1;
const DIRECT_USED: usize = DIRECT_WAIT_US + 1;
const N: usize = DIRECT_USED + 1;

/// Threshold (8 ms, half a 60 FPS frame) past which a queued run is counted late ([`LATE`]).
const LATE_US: u64 = 8_000;

static STATS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// Count each reused offer once, including a matching set of split groups.
/// A held queue, shifted boundary or readback veto can discard an offer.
pub(crate) fn used_preparation() {
    add(DIRECT_USED, 1);
}

/// Spawns `larp-submit-ahead` once; returns false if spawning failed (calls run inline).
fn started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| match std::thread::Builder::new().name("larp-submit-ahead".into()).spawn(worker) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!(error = %e, "submit ahead (LARP_SUBMIT_AHEAD): failed to spawn worker thread; running inline");
            false
        }
    })
}

/// Enqueues `work` in FIFO order behind previously queued calls.
fn push(work: Work) {
    if !started() {
        run(work);
        return;
    }
    if work.submits() {
        OUTSTANDING.fetch_add(1, Relaxed);
    }
    let mut at = Instant::now();
    let mut line = lock();
    let mut full_since = None;
    if line.queue.len() >= MOST_QUEUED {
        full_since = Some(at);
        line.blocked_producers += 1;
        while line.queue.len() >= MOST_QUEUED {
            line = ROOM.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        line.blocked_producers -= 1;
        at = Instant::now();
    }
    // Publish offers in the same critical section as FIFO insertion.
    // Another producer could otherwise promote B while A's producer was
    // descheduled between push and offer. The translator drops OFFERED
    // before claiming a slot and never acquires LINE under it.
    let offer = match &work {
        Work::Written(slot) if translates_ahead() => Some(Offer::Written(slot.clone())),
        Work::Prepare(slot) => Some(Offer::Direct(slot.clone())),
        _ => None,
    };
    let wake_translator = offer.is_some_and(|offer| {
        let mut offered = OFFERED.lock().unwrap_or_else(|e| e.into_inner());
        let empty = offered.is_empty();
        offered.push_back(offer);
        empty
    });
    let wake = std::mem::replace(&mut line.parked, false);
    line.queue.push_back((work, at));
    line.pushed += 1;
    PUSHED.store(line.pushed, Release);
    let queued = line.queue.len();
    drop(line);
    if wake_translator {
        OFFER.notify_one();
    }
    if wake {
        GIVEN.notify_one();
    }
    STATS[QUEUED_MOST].fetch_max(queued as u64, Relaxed);
    if let Some(began) = full_since {
        add(FULL, 1);
        add(FULL_US, at.duration_since(began).as_micros() as u64);
    }
}

/// Enqueues a detached title submission (taken starting at `began`).
pub(crate) fn push_lists(ahead: crate::queue::Ahead, began: Instant) {
    add(CALLS, 1);
    add(LISTS, ahead.lists() as u64);
    if ahead.head_len() >= PREP_MIN_LISTS && translates_ahead() {
        add(DIRECT_OFFERED, 1);
        push(Work::Prepare(std::sync::Arc::new(Prewait::new(ahead))));
    } else {
        push(Work::Lists(ahead));
    }
    add(TAKE_US, began.elapsed().as_micros() as u64);
}

/// Enqueues a title submission closed on the title's thread whose lists'
/// translation is waited for on `larp-submit-ahead` (closed starting at
/// `began`; [`waits_for_translation`]).
pub(crate) fn push_written(written: crate::queue::WrittenDown, began: Instant) {
    add(CALLS, 1);
    add(LISTS, written.lists() as u64);
    let slot = std::sync::Arc::new(Prewait::new(written));
    // Start the translator outside LINE, even on the first submission.
    translates_ahead();
    push(Work::Written(slot));
    add(TAKE_US, began.elapsed().as_micros() as u64);
}

/// A written-down submission's translation ([`Work::Written`]): waited for
/// ahead of its turn on `larp-submit-translate` ([`claim`](Self::claim),
/// [`made`](Self::made)) or by the worker at its turn ([`take`](Self::take),
/// [`waited`](Self::waited)), whichever comes to it first.
struct Prewait<T, U> {
    stage: Mutex<Stage<T, U>>,
    ready: AtomicBool,
    changed: Condvar,
}

enum Stage<T, U> {
    /// Closed on the title's thread; nobody waits for its translation yet.
    Closed(T),
    /// Taken by the translate-ahead thread, which waits for it.
    Ahead,
    /// Translated ahead, to be sent at its turn.
    Made(U),
    /// Taken by the worker, which waits for it itself.
    Worker,
    /// Taken by the worker to be sent.
    Gone,
}

/// What the worker gets at a [`Work::Written`]'s turn ([`Prewait::take`]).
enum Turn<T, U> {
    /// Translated ahead; how long the worker waited for the rest.
    Made(U, Duration),
    /// Not taken ahead: the worker waits for its translation itself, then
    /// says so ([`Prewait::waited`]).
    Closed(T),
}

impl<T, U> Prewait<T, U> {
    fn new(closed: T) -> Self {
        Self { stage: Mutex::new(Stage::Closed(closed)), ready: AtomicBool::new(false), changed: Condvar::new() }
    }

    fn stage(&self) -> std::sync::MutexGuard<'_, Stage<T, U>> {
        self.stage.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The translate-ahead thread: the submission to wait for, unless the
    /// worker has come to it. While the worker waits for it itself, waits
    /// until it is done, so the next submission is not promoted in the
    /// translators' line before this one is translated.
    fn claim(&self) -> Option<T> {
        let mut stage = self.stage();
        loop {
            match std::mem::replace(&mut *stage, Stage::Ahead) {
                Stage::Closed(closed) => return Some(closed),
                Stage::Worker => {
                    *stage = Stage::Worker;
                    stage = self.changed.wait(stage).unwrap_or_else(|e| e.into_inner());
                }
                other => {
                    *stage = other;
                    return None;
                }
            }
        }
    }

    /// The translate-ahead thread: translated, for the worker.
    fn made(&self, made: U) {
        let mut stage = self.stage();
        *stage = Stage::Made(made);
        self.ready.store(true, Release);
        drop(stage);
        self.changed.notify_one();
    }

    /// The worker, at the submission's turn.
    fn take(&self) -> Turn<T, U> {
        let mut stage = self.stage();
        let mut began = None;
        loop {
            match std::mem::replace(&mut *stage, Stage::Gone) {
                Stage::Closed(closed) => {
                    *stage = Stage::Worker;
                    return Turn::Closed(closed);
                }
                Stage::Made(made) => {
                    return Turn::Made(made, began.map_or(Duration::ZERO, |b: Instant| b.elapsed()));
                }
                Stage::Ahead => {
                    *stage = Stage::Ahead;
                    if began.is_none() {
                        began = Some(Instant::now());
                        drop(stage);
                        // A short tail often finishes before a kernel wake.
                        // Always recheck Stage under its mutex before parking.
                        spin_until(Duration::from_micros(20), || self.ready.load(Acquire));
                        stage = self.stage();
                    } else {
                        stage = self.changed.wait(stage).unwrap_or_else(|e| e.into_inner());
                    }
                }
                Stage::Worker | Stage::Gone => unreachable!("a written submission is taken once, at its turn"),
            }
        }
    }

    /// The worker: done waiting for a translation it took itself.
    fn waited(&self) {
        *self.stage() = Stage::Gone;
        self.changed.notify_one();
    }
}

/// `LARP_SUBMIT_AHEAD_PREWAIT` (on by default): whether to translate
/// written submissions or prepare detached recordings ahead. Read once;
/// only with [`waits_for_translation`], and off if the thread cannot start.
fn translates_ahead() -> bool {
    static AHEAD: OnceLock<bool> = OnceLock::new();
    *AHEAD.get_or_init(|| {
        let on = waits_for_translation() && enabled("LARP_SUBMIT_AHEAD_PREWAIT");
        let on = on
            && match std::thread::Builder::new().name("larp-submit-translate".into()).spawn(translator) {
                Ok(_) => true,
                Err(e) => {
                    tracing::warn!(error = %e, "submit ahead: failed to spawn larp-submit-translate; translation waited for at each turn");
                    false
                }
            };
        tracing::info!(
            on,
            "submit ahead (LARP_SUBMIT_AHEAD_PREWAIT): larp-submit-translate handles deferred translation or direct-list preparation"
        );
        on
    })
}

type Slot = std::sync::Arc<Prewait<crate::queue::WrittenDown, crate::queue::Translated>>;
type DirectSlot = std::sync::Arc<Prewait<crate::queue::Ahead, (crate::queue::Ahead, crate::host::sendprep::AheadPreparation)>>;

enum Offer {
    Written(Slot),
    Direct(DirectSlot),
}

/// Both kinds of submission share the same FIFO and claim protocol.
static OFFERED: Mutex<VecDeque<Offer>> = Mutex::new(VecDeque::new());
/// Signalled when a submission is offered.
static OFFER: Condvar = Condvar::new();

/// Claim each offered submission in order unless the worker came first.
fn translator() {
    // A drain here would wait for the worker, which may wait for this thread.
    WORKER.set(true);
    boost("larp-submit-translate");
    loop {
        let slot = {
            let mut offered = OFFERED.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(slot) = offered.pop_front() {
                    break slot;
                }
                offered = OFFER.wait(offered).unwrap_or_else(|e| e.into_inner());
            }
        };
        // The worker waits for this slot: a panic must not leave it waiting.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match slot {
            Offer::Written(slot) => {
                let Some(written) = slot.claim() else { return };
                let began = Instant::now();
                let made = written.translate();
                add(AHEAD_US, began.elapsed().as_micros() as u64);
                slot.made(made);
            }
            Offer::Direct(slot) => {
                let Some(ahead) = slot.claim() else { return };
                let began = Instant::now();
                let prepared = ahead.prepare();
                add(DIRECT_US, began.elapsed().as_micros() as u64);
                slot.made((ahead, prepared));
            }
        })).is_err() {
            tracing::error!("submit ahead: larp-submit-translate panicked; aborting");
            std::process::abort();
        }
    }
}

/// Sends a written submission at its turn on the worker ([`Prewait`]).
fn run_written(slot: &Slot) {
    match slot.take() {
        Turn::Made(made, waited) => {
            add(AHEAD_MADE, 1);
            add(AHEAD_WAIT_US, waited.as_micros() as u64);
            made.run();
        }
        Turn::Closed(written) => {
            let began = Instant::now();
            let made = written.translate();
            add(SELF_WAIT_US, began.elapsed().as_micros() as u64);
            // The translate-ahead thread may go on to the next one now.
            slot.waited();
            made.run();
        }
    }
}

/// Enqueues a queue `Signal` or `Wait` behind pending calls without heap allocation ([`busy`]).
pub(crate) fn push_fence(call: crate::queue::FenceCall) {
    add(OTHER, 1);
    push(Work::Fence(call));
}

/// Waits until every call enqueued before this point has run.
/// No-op on the worker thread itself or when the switch is off.
pub(crate) fn drain(why: Drain) {
    if !busy() || WORKER.get() {
        return;
    }
    wait_all(why);
}

fn wait_all(why: Drain) {
    let began = Instant::now();
    // Every call this thread pushed is counted in `PUSHED` (stored under the
    // line's lock), and `DONE` is published after the calls it counts ran.
    let target = PUSHED.load(Acquire);
    if spin_until(DRAIN_SPIN, || DONE.load(Acquire) >= target) {
        add(DRAIN_SPUN, 1);
        add(DRAINS + 2 * why as usize, 1);
        add(DRAINS + 2 * why as usize + 1, began.elapsed().as_micros() as u64);
        return;
    }
    let mut line = lock();
    let target = line.pushed;
    if line.done >= target {
        return;
    }
    line.register_drain(target);
    if line.drains.len() == 1 {
        DRAIN_AT.store(target, Release);
    }
    while line.done < target {
        line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    add(DRAINS + 2 * why as usize, 1);
    add(
        DRAINS + 2 * why as usize + 1,
        began.elapsed().as_micros() as u64,
    );
}

fn run(work: Work) {
    match work {
        Work::Lists(ahead) => ahead.run(None),
        Work::Prepare(slot) => match slot.take() {
            Turn::Made((ahead, prepared), waited) => {
                add(DIRECT_MADE, 1);
                add(DIRECT_LISTS, ahead.head_len() as u64);
                add(DIRECT_WAIT_US, waited.as_micros() as u64);
                ahead.run(Some(prepared));
            }
            Turn::Closed(ahead) => {
                // No translator to wait for. Release the next offer before
                // inline preparation, so the two workers can overlap.
                slot.waited();
                ahead.run(None);
            }
        },
        Work::Written(slot) => run_written(&slot),
        Work::Fence(call) => call.run(),
        #[cfg(test)]
        Work::Call(call) => call(),
    }
}

impl Work {
    /// A title submission (counted in [`OUTSTANDING`]).
    fn submits(&self) -> bool {
        matches!(self, Work::Lists(_) | Work::Written(_) | Work::Prepare(_))
    }
}

/// The front of the line, and with `coalesce` the calls queued right behind
/// it, queue calls and title submissions alike (at most
/// [`CALL_GROUP_MOST`] in all): they run back to back in their order and
/// finish together, or earlier for a drain ([`finish_early`]).
fn take_group<T>(queue: &mut VecDeque<T>, coalesce: bool, group: &mut Vec<T>) {
    let most = if coalesce { CALL_GROUP_MOST } else { 1 };
    let take = queue.len().min(most);
    group.extend(queue.drain(..take));
}

/// Whether the worker, `ran` calls into a group taken when `base` calls were
/// done, finishes them now: a drain is registered (`drain_at`, 0: none)
/// whose target they reach, and calls of the group remain (`left`; the
/// group's end finishes the rest anyway).
fn finish_early(drain_at: u64, base: u64, ran: u64, left: bool) -> bool {
    left && drain_at != 0 && drain_at <= base + ran
}

/// Spins (with the processor's pause hint) until `ready`, for at most `most`.
fn spin_until(most: Duration, mut ready: impl FnMut() -> bool) -> bool {
    let began = Instant::now();
    loop {
        for _ in 0..32 {
            if ready() {
                return true;
            }
            std::hint::spin_loop();
        }
        if began.elapsed() >= most {
            return ready();
        }
    }
}

/// Whether the worker spins for the next call before it parks: on while
/// spins find calls, off after [`MISSES_TO_PARK`] dry ones in a row, on
/// again once a park ends within [`REARM`] (the call came soon after).
struct Spin {
    on: bool,
    misses: u8,
}

impl Spin {
    const fn new() -> Self {
        Self { on: true, misses: 0 }
    }

    fn spun(&mut self, found: bool) {
        if found {
            self.misses = 0;
        } else {
            self.misses += 1;
            if self.misses >= MISSES_TO_PARK {
                self.on = false;
                self.misses = 0;
            }
        }
    }

    fn woke_after(&mut self, parked: Duration) {
        if parked <= REARM {
            self.on = true;
        }
    }
}

/// The frame thread setup of the submit threads (`larp-submit-ahead`,
/// `larp-submit-translate`): off EcoQoS (`LARP_SUBMIT_AHEAD_UNTHROTTLE`) and
/// above the title's bulk workers, so the card's next submission is not
/// delayed behind them.
fn boost(name: &str) {
    crate::host::frame_thread();
    if enabled("LARP_SUBMIT_AHEAD_UNTHROTTLE") {
        crate::host::disable_thread_power_throttling();
    }
    // SAFETY: GetCurrentThread returns a valid pseudo-handle for this thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        if let Err(error) = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) {
            tracing::warn!(%error, thread = name, "submit ahead: could not raise thread priority");
        }
    }
}

/// Worker loop for `larp-submit-ahead`: executes queued calls in strict FIFO order.
fn worker() {
    WORKER.set(true);
    boost("larp-submit-ahead");
    let coalesce = crate::perf_flags::wddm_batch();
    let mut group: Vec<(Work, Instant)> = Vec::with_capacity(CALL_GROUP_MOST);
    let mut spin = Spin::new();
    // Whether the worker has looked for a call since its last group (spun or parked).
    let mut looked = false;
    let mut pending_wake = false;
    let mut line = lock();
    line.queue.reserve(MOST_QUEUED);
    loop {
        take_group(&mut line.queue, coalesce, &mut group);
        if group.is_empty() {
            if !looked && spin.on {
                // Every taken call is done: the next push moves `PUSHED` past it.
                let idle_at = line.pushed;
                drop(line);
                if pending_wake {
                    RAN.notify_all();
                    pending_wake = false;
                }
                let found = spin_until(IDLE_SPIN, || PUSHED.load(Acquire) != idle_at);
                spin.spun(found);
                add(SPUN, u64::from(found));
                looked = true;
                line = lock();
                continue;
            }
            if pending_wake {
                drop(line);
                RAN.notify_all();
                pending_wake = false;
                line = lock();
                continue;
            }
            looked = true;
            line.parked = true;
            let parked = Instant::now();
            line = GIVEN.wait(line).unwrap_or_else(|e| e.into_inner());
            line.parked = false;
            spin.woke_after(parked.elapsed());
            add(PARKS, 1);
            continue;
        }
        looked = false;
        let needs_room = line.blocked_producers != 0;
        let base = line.done;
        drop(line);
        if pending_wake {
            RAN.notify_all();
        }
        if needs_room {
            if group.len() > 1 {
                ROOM.notify_all();
            } else {
                ROOM.notify_one();
            }
        }
        let taken = group.len();
        let (mut delay_sum, mut delay_max, mut late, mut run_us) = (0, 0, 0, 0);
        // Calls of the group already finished (for a drain inside it).
        let mut finished = 0;
        for (ran, (work, at)) in (1..).zip(group.drain(..)) {
            let began = Instant::now();
            let delay = began.duration_since(at).as_micros() as u64;
            delay_sum += delay;
            delay_max = delay_max.max(delay);
            late += u64::from(delay > LATE_US);
            let lists = work.submits();
            CALL.set(base + ran as u64);
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(work))).is_err() {
                // Mirror the title-thread FFI boundary where unwinding is impossible.
                tracing::error!(
                    "submit ahead (LARP_SUBMIT_AHEAD): a queued title call panicked on larp-submit-ahead; aborting"
                );
                std::process::abort();
            }
            if lists {
                OUTSTANDING.fetch_sub(1, Relaxed);
            }
            run_us += began.elapsed().as_micros() as u64;
            if finish_early(DRAIN_AT.load(Acquire), base, ran as u64, ran < taken) {
                finish(finished..ran);
                finished = ran;
            }
        }
        add(GROUPED, taken as u64 - 1);
        add(RUNS, taken as u64);
        add(DELAY_US, delay_sum);
        STATS[DELAY_MOST_US].fetch_max(delay_max, Relaxed);
        add(LATE, late);
        add(RUN_US, run_us);
        // The rest under the lock the next take needs anyway; wake drains
        // after dropping the lock so waiters do not contend on `LINE`.
        line = lock();
        pending_wake = line.publish(taken - finished);
    }
}

/// Counts the calls `calls` of the worker's group as done, waking the drains
/// they reach.
fn finish(calls: std::ops::Range<usize>) {
    if calls.is_empty() {
        return;
    }
    let mut line = lock();
    let wake_drains = line.publish(calls.len());
    drop(line);
    if wake_drains {
        RAN.notify_all();
    }
}

/// Logs per-frame `LARP_SUBMIT_AHEAD` telemetry alongside the periodic frame line.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let s: [u64; N] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    let per = |v: u64| v as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let runs = s[RUNS].max(1);
    let drain = |d: Drain| {
        (
            per(s[DRAINS + 2 * d as usize]),
            ms(s[DRAINS + 2 * d as usize + 1]),
        )
    };
    let (present, fence, release, other) = (
        drain(Drain::Present),
        drain(Drain::Fence),
        drain(Drain::Release),
        drain(Drain::Other),
    );
    tracing::info!(
        "submit ahead (LARP_SUBMIT_AHEAD), a frame over {frames:.0} frames: {:.1} title submissions ({:.1} lists) \
         and {:.1} signals and waits behind them; on the title's threads {:.3} ms taking the lists, {:.3} ms waiting \
         at present ({:.1}), {:.3} at a fence ({:.1}), {:.3} at queue release ({:.1}), {:.3} elsewhere ({:.1}), \
         {:.3} for room in a full line ({:.1}); on larp-submit-ahead {:.3} ms running them, begun {:.3} ms after \
         enqueue on average and {:.3} at most, {} runs over 8 ms late; at most {} calls waiting; {:.1} calls \
         (signals, waits and title submissions) taken behind another without the line's lock, {:.1} multi-list \
         calls kept whole under backlog (LARP_WDDM_BATCH); {:.1} calls found spinning and {:.1} parks on \
         larp-submit-ahead, {:.1} drains met spinning; deferred translations: {:.1} done ahead on larp-submit-translate \
         ({:.3} ms there), at their turn {:.3} ms waiting for the rest of those and {:.3} ms for the others; \
         direct preparation: {:.1} of {:.1} offers ({:.1} lists) on larp-submit-translate, {:.1} reused, \
         {:.3} ms there, {:.3} ms waiting",
        per(s[CALLS]),
        per(s[LISTS]),
        per(s[OTHER]),
        ms(s[TAKE_US]),
        present.1,
        present.0,
        fence.1,
        fence.0,
        release.1,
        release.0,
        other.1,
        other.0,
        ms(s[FULL_US]),
        per(s[FULL]),
        ms(s[RUN_US]),
        s[DELAY_US] as f64 / 1e3 / runs as f64,
        s[DELAY_MOST_US] as f64 / 1e3,
        s[LATE],
        s[QUEUED_MOST],
        per(s[GROUPED]),
        per(s[WHOLE]),
        per(s[SPUN]),
        per(s[PARKS]),
        per(s[DRAIN_SPUN]),
        per(s[AHEAD_MADE]),
        ms(s[AHEAD_US]),
        ms(s[AHEAD_WAIT_US]),
        ms(s[SELF_WAIT_US]),
        per(s[DIRECT_MADE]),
        per(s[DIRECT_OFFERED]),
        per(s[DIRECT_LISTS]),
        per(s[DIRECT_USED]),
        ms(s[DIRECT_US]),
        ms(s[DIRECT_WAIT_US]),
    );
}

#[cfg(test)]
mod tests {
    use super::{
        CALL_GROUP_MOST, DEFAULT_ON, Drain, Line, MISSES_TO_PARK, Moment, Prewait, REARM, Spin, Turn, Work, default_off,
        default_on, finish_early, opted_out, push, spin_until, switch, take_group, wait_all,
    };
    use std::time::Duration;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    /// Calls and submissions queued back to back are taken together in
    /// their order, up to the limit; off, one at a time.
    #[test]
    fn queued_calls_and_submissions_group_in_order() {
        let mut queue: VecDeque<u32> = [0, 2, 4, 5, 6, 8, 7, 9].into_iter().collect();
        let mut group = Vec::new();
        take_group(&mut queue, false, &mut group);
        assert_eq!(group, [0], "off: one at a time");
        group.clear();
        take_group(&mut queue, true, &mut group);
        assert_eq!(group, [2, 4, 5, 6, 8, 7, 9], "nothing reordered or left behind");
        group.clear();
        take_group(&mut queue, true, &mut group);
        assert!(group.is_empty());

        let mut calls: VecDeque<u32> = (0..2 * CALL_GROUP_MOST as u32).collect();
        take_group(&mut calls, true, &mut group);
        assert_eq!(group, (0..CALL_GROUP_MOST as u32).collect::<Vec<_>>());
        group.clear();
        take_group(&mut calls, true, &mut group);
        assert_eq!(group, (CALL_GROUP_MOST as u32..2 * CALL_GROUP_MOST as u32).collect::<Vec<_>>());
        assert!(calls.is_empty());
    }

    /// A drain whose target lies inside a group is finished as soon as its
    /// last call has run; none, or one beyond, waits for the group's end.
    #[test]
    fn a_drain_inside_a_group_finishes_it_early() {
        // Group of 4 taken at done = 10: calls 11..=14.
        assert!(!finish_early(0, 10, 1, true), "no drain");
        assert!(!finish_early(12, 10, 1, true), "target not reached yet");
        assert!(finish_early(12, 10, 2, true), "target reached mid-group");
        assert!(finish_early(11, 10, 3, true), "an earlier target is reached too");
        assert!(!finish_early(14, 10, 4, false), "the group's end finishes it");
        assert!(!finish_early(20, 10, 3, true), "a target past the group waits for its end");
    }

    /// Finishing a group counts each call, and wakes a drain whose target
    /// lies inside it.
    #[test]
    fn a_finished_group_wakes_drains_inside_it() {
        let mut line = Line::new();
        line.pushed = 5;
        line.register_drain(2);
        let woke = line.finish(3);
        assert!(woke);
        assert_eq!(line.done, 3);
        assert!(line.drains.is_empty());
    }

    #[test]
    fn opt_out_parsing_accepts_expected_values() {
        for v in ["0", " 0 ", "off", "OFF", "false", "False", "no", " NO "] {
            assert!(opted_out(v), "{v:?} turns it off");
        }
        for v in ["1", "on", "true", "yes", "", "2", "auto"] {
            assert!(!opted_out(v), "{v:?} leaves it on");
        }
    }

    /// Default-off and default-on switch helpers follow their policies;
    /// `LARP_SUBMIT_AHEAD` itself follows [`DEFAULT_ON`].
    #[test]
    fn switches_follow_their_default_policies() {
        assert!(!default_off(None), "unset submit-ahead: off");
        for v in ["1", "on", "true", "TRUE", "yes", " 1 "] {
            assert!(default_off(Some(v)), "{v:?}: on");
        }
        for v in ["0", "off", "false", "no", " Off ", "", "auto"] {
            assert!(!default_off(Some(v)), "{v:?}: off");
        }
        assert!(default_on(None), "unset: on");
        for v in ["1", "on", "true", "TRUE", " 1 "] {
            assert!(default_on(Some(v)), "{v:?}: on");
        }
        for v in ["0", "off", "false", "no", " Off "] {
            assert!(!default_on(Some(v)), "{v:?}: off");
        }
    }

    #[test]
    fn translation_finishing_during_the_spin_to_park_handoff_is_never_lost() {
        for delay in [0, 32, 256, 4096] {
            let slot = Prewait::<usize, usize>::new(delay);
            assert_eq!(slot.claim(), Some(delay));
            std::thread::scope(|s| {
                let worker = s.spawn(|| slot.take());
                for _ in 0..delay {
                    std::hint::spin_loop();
                }
                slot.made(delay + 1);
                assert!(matches!(worker.join().unwrap(), Turn::Made(n, _) if n == delay + 1));
            });
            assert_eq!(slot.claim(), None);
        }
    }

    /// Translated ahead before its turn: the worker sends what was made.
    #[test]
    fn a_submission_translated_ahead_is_taken_made() {
        let slot = Prewait::<u32, u32>::new(1);
        assert_eq!(slot.claim(), Some(1));
        slot.made(2);
        assert!(matches!(slot.take(), Turn::Made(2, _)));
        assert_eq!(slot.claim(), None, "sent: nothing to take ahead");
    }

    /// The worker comes to a submission the translate-ahead thread waits for:
    /// it waits for the rest of that translation, not for its own.
    #[test]
    fn the_worker_waits_for_a_translation_under_way_ahead() {
        let slot = Arc::new(Prewait::<u32, u32>::new(1));
        assert_eq!(slot.claim(), Some(1));
        let ahead = Arc::clone(&slot);
        let made = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            ahead.made(2);
        });
        let Turn::Made(made_ahead, waited) = slot.take() else { panic!("translated ahead") };
        assert_eq!(made_ahead, 2);
        assert!(waited > Duration::ZERO);
        made.join().unwrap();
    }

    /// The worker came first: the translate-ahead thread takes nothing, and
    /// goes on only once the worker's own wait is over (in order).
    #[test]
    fn the_translate_ahead_thread_waits_behind_the_workers_own_wait() {
        let slot = Arc::new(Prewait::<u32, u32>::new(1));
        let Turn::Closed(closed) = slot.take() else { panic!("not taken ahead") };
        assert_eq!(closed, 1);
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (ahead, seen) = (Arc::clone(&slot), Arc::clone(&done));
        let claimed = std::thread::spawn(move || {
            let claimed = ahead.claim();
            (claimed, seen.load(std::sync::atomic::Ordering::SeqCst))
        });
        std::thread::sleep(Duration::from_millis(5));
        done.store(true, std::sync::atomic::Ordering::SeqCst);
        slot.waited();
        assert_eq!(claimed.join().unwrap(), (None, true), "claimed nothing, after the worker's wait");
    }

    /// `LARP_SUBMIT_AHEAD_WAIT` keeps the title's thread unless `worker`.
    #[test]
    fn a_written_submission_counts_as_one_and_waits_for_nothing_closed() {
        let closed = crate::list::thin_close(&[]);
        let written = crate::queue::WrittenDown::new(std::ptr::null(), closed);
        assert_eq!(written.lists(), 0);
        let written = super::Work::Written(std::sync::Arc::new(super::Prewait::new(written)));
        assert!(written.submits(), "outstanding like a detached submission");
        assert!(!super::Work::Call(Box::new(|| {})).submits());
        // No title list closed: nothing to wait for, nothing submitted.
        let closed = crate::list::thin_close(&[]);
        assert_eq!(closed.lists(), 0);
        assert!(closed.wait().is_empty());
    }

    #[test]
    fn translation_wait_stays_on_the_title_thread_unless_worker() {
        assert!(!super::wait_here(None, false), "unset: title");
        assert!(super::wait_here(None, true), "unset with submit ahead on by default: worker");
        for default in [false, true] {
            for v in ["", "title", "TITLE", " Title ", "1", "0", "here", "workers"] {
                assert!(!super::wait_here(Some(v), default), "{v:?}: title");
            }
            for v in ["worker", "WORKER", " Worker "] {
                assert!(super::wait_here(Some(v), default), "{v:?}: worker");
            }
        }
    }

    /// Submit ahead defaults on via [`DEFAULT_ON`]; explicit values win over
    /// either default (`LARP_SUBMIT_AHEAD=0` restores synchronous submission).
    #[test]
    fn submit_ahead_default_is_one_constant_and_explicit_values_win() {
        assert!(DEFAULT_ON, "promoted after DTVC A/B win; explicit =0 restores sync");
        for default in [false, true] {
            assert_eq!(switch(None, default), default);
            assert!(switch(Some("1"), default) && switch(Some(" yes "), default));
            assert!(!switch(Some("0"), default) && !switch(Some("off"), default));
        }
    }

    /// The idle spin backs off after dry spins and comes back after a park
    /// that a call ended soon.
    #[test]
    fn idle_spin_backs_off_when_dry_and_rearms_on_a_quick_wake() {
        let mut spin = Spin::new();
        assert!(spin.on);
        for _ in 1..MISSES_TO_PARK {
            spin.spun(false);
            assert!(spin.on);
        }
        spin.spun(true);
        for _ in 1..MISSES_TO_PARK {
            spin.spun(false);
        }
        assert!(spin.on, "a found call starts the count again");
        spin.spun(false);
        assert!(!spin.on, "dry in a row: parks at once");
        spin.woke_after(REARM * 4);
        assert!(!spin.on, "a long park keeps it off");
        spin.woke_after(REARM);
        assert!(spin.on, "a call soon after parking: spins again");
    }

    #[test]
    fn spin_until_returns_when_ready_or_after_its_budget() {
        let mut n = 0;
        assert!(spin_until(Duration::from_secs(5), || {
            n += 1;
            n == 100
        }));
        let began = std::time::Instant::now();
        assert!(!spin_until(Duration::from_micros(200), || false));
        assert!(began.elapsed() >= Duration::from_micros(200));
    }

    /// Only the default can adapt to a backlog of title submissions.
    #[test]
    fn send_as_prepared_keeps_frame_start_and_explicit_overrides() {
        for outstanding in 0..=64 {
            assert_eq!(super::allow_split(None, true, outstanding), outstanding < 2);
            assert!(super::allow_split(None, false, outstanding));
            assert!(super::allow_split(Some(true), true, outstanding));
            assert!(!super::allow_split(Some(false), false, outstanding));
        }
    }

    #[test]
    fn overlapping_drains_wake_at_the_earliest_target() {
        let mut line = Line::new();
        line.pushed = 4;
        line.register_drain(2);
        line.register_drain(3);
        line.register_drain(3);
        assert!(!line.finish(1));
        assert!(line.finish(1));
        // The second waiter need not wake and register again.
        line.register_drain(4);
        assert_eq!(line.drains, [3, 4]);
        assert!(line.finish(1));
        assert!(line.finish(1));
        assert!(line.drains.is_empty());
    }

    /// Each call sends its own lists under its place in the line, and
    /// anything else under none.
    #[test]
    fn own_lists_are_sent_under_their_calls_place() {
        let _guard = crate::queue::QUEUE_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let before = Moment::now().calls;
        for i in 0..20 {
            let seen = Arc::clone(&seen);
            push(Work::Call(Box::new(move || {
                if i == 0 {
                    // The rest go in one group behind this one.
                    std::thread::sleep(Duration::from_millis(20));
                }
                let own = super::own_lists(super::sending);
                seen.lock().unwrap().push((own, super::sending(), Moment::now().calls));
            })));
        }
        wait_all(Drain::Other);
        let seen = seen.lock().unwrap();
        for (at, &(own, other, queued)) in (before + 1..).zip(seen.iter()) {
            assert_eq!((own, other), (at, 0));
            assert!(queued >= at);
        }
        assert_eq!(seen.len(), 20);
        assert_eq!(super::own_lists(super::sending), 0, "not on the worker");
    }

    #[test]
    fn a_moment_covers_the_calls_queued_by_then_until_a_wait_is_passed() {
        let then = Moment { calls: 5, passed: 2 };
        assert!(then.covers_at(4, 2) && then.covers_at(5, 2));
        assert!(!then.covers_at(6, 2), "queued later");
        assert!(!then.covers_at(4, 3), "written before the wait was let go");
        assert!(!then.covers_at(0, 2), "a call that is not known");
    }

    /// The title writes a buffer and queues a call that reads it; for every
    /// third call it writes behind the call and then lets go of a wait
    /// before it. The buffer is read again only when no earlier read covers
    /// the call, and each call finds its bytes.
    #[test]
    fn a_covered_call_finds_what_the_title_wrote_for_it() {
        use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};
        const CALLS: u64 = 30_000;
        let [title, queued, let_go, passed] = [const { AtomicU64::new(0) }; 4];
        let mut covered = 0;
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for call in 1..=CALLS {
                    if call % 3 != 0 {
                        title.store(call, Relaxed);
                    }
                    queued.store(call, Release);
                    if call % 3 == 0 {
                        title.store(call, Relaxed);
                        let_go.store(call, Release);
                    }
                    if call % 64 == 0 {
                        std::thread::yield_now();
                    }
                }
            });
            let (mut read, mut card) = (Moment::default(), 0);
            for call in 1..=CALLS {
                while queued.load(Acquire) < call {
                    std::hint::spin_loop();
                }
                if call % 3 == 0 {
                    while let_go.load(Acquire) < call {
                        std::hint::spin_loop();
                    }
                    passed.fetch_add(1, Release);
                }
                if read.covers_at(call, passed.load(Acquire)) {
                    covered += 1;
                } else {
                    read = Moment { calls: queued.load(Acquire), passed: passed.load(Acquire) };
                    card = title.load(Relaxed);
                }
                assert!(card >= call, "call {call} finds {card}");
            }
        });
        assert!(covered < CALLS);
    }

    /// Calls run in strict FIFO order even past a full line, and `wait_all` waits for completion.
    #[test]
    fn calls_run_in_order_and_a_drain_waits_for_them() {
        // Hold `QUEUE_TEST` while this test makes `submitahead::busy()` true so
        // concurrent queue unit tests do not unexpectedly defer onto the worker.
        let _guard = crate::queue::QUEUE_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..(super::MOST_QUEUED as u32 * 2) {
            let seen = Arc::clone(&seen);
            push(Work::Call(Box::new(move || {
                if i % 50 == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                seen.lock().unwrap().push(i);
            })));
        }
        wait_all(Drain::Other);
        assert_eq!(*seen.lock().unwrap(), (0..(super::MOST_QUEUED as u32 * 2)).collect::<Vec<_>>());
    }
}
