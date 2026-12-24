//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    held: std::sync::Mutex<VecDeque<Held>>,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// One thing a waiting queue holds back.
enum Held {
    /// The sole releaser is sending a run with the queue mutex unlocked.
    /// Producers must still append behind it, even if it was the last run.
    Sending,
    /// The queue waits for the fence to reach the value; when it was given,
    /// if the fence was below the value then (the queue stood at it: timed
    /// for [`TELEMETRY`]).
    Wait(crate::fence::FenceRef, u64, Option<std::time::Instant>),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in; and per
    /// host queue (`crate::queues`) the fence value from which the card has
    /// run what came before the bottom-of-pipe write that met a wait before
    /// it ([`value_met`]; 0: none).
    Run(Vec<crate::list::Detached>, Vec<usize>, [u64; 2]),
    /// A signal of the queue's, due after what it holds before it.
    Signal(crate::fence::FenceRef, u64),
}

/// The queues that hold something (their addresses). A queue is taken off
/// with this lock and [`RELEASING`] held before it is freed ([`release`]).
/// Every reader holds one of the two until done with the queue.
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
/// Lock-free mirror of `WAITING.len()` so `release_held()` skips the mutex
/// completely when no queue is waiting.
static WAITING_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// A second queue could mask a missing first-wait registration in these tests.
#[cfg(test)]
pub(crate) static QUEUE_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// One pass of [`release_held`] at a time. Only this pass consumes a
/// queue's entries, including while [`Held::Sending`] lets producers
/// append during a host submission. This lock also orders the
/// pass's last word, [`STANDS_AT_VALUE`]: each pass says whether a queue
/// is left standing at an unmet memory value, and with two passes at once
/// an older pass's "no" could land after a newer pass's "yes", and the
/// watcher ([`watch_values`]) would sleep while a queue stands at the gate.
/// It also keeps a queue from
/// being freed while a pass reads it from its copy of [`WAITING`]
/// ([`release`]).
static RELEASING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Who waits to take [`RELEASING`] ([`RELEASE_WAITED`]'s places).
#[derive(Clone, Copy)]
pub(crate) enum Releaser {
    /// The title's queue calls: a submission, a wait, the release of a
    /// queue.
    Queue = 0,
    /// The title's present.
    Present = 1,
    /// A fence set at once by a signal (`crate::fence`): the title's
    /// signal on the fence, or a queue's that nothing holds back.
    Fence = 2,
    /// The thread that looks at the queues after a landing
    /// (`crate::host`).
    Helper = 3,
    /// The thread that watches the memory value a queue stands at
    /// ([`watch_values`]).
    Watcher = 4,
}

/// Since the last frame-rate line: microseconds spent waiting to take
/// [`RELEASING`], by [`Releaser`].
static RELEASE_WAITED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`RELEASING`], taken for `by`, its wait counted.
fn releasing(by: Releaser) -> std::sync::MutexGuard<'static, ()> {
    if let Ok(one) = RELEASING.try_lock() {
        return one;
    }
    let waiting = std::time::Instant::now();
    let one = lock(&RELEASING);
    RELEASE_WAITED[by as usize].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
    one
}

/// For the frame-rate line: [`RELEASE_WAITED`] since the last one, and
/// zeroed.
pub(crate) fn release_waited() -> [u64; 5] {
    RELEASE_WAITED.each_ref().map(|w| w.swap(0, Ordering::Relaxed))
}

/// Whether a queue stands at a wait for a memory value that is not met
/// ([`release_held`] says so each time it has looked), and the word for the
/// thread that watches such memory ([`watch_values`]).
static STANDS_AT_VALUE: (std::sync::Mutex<bool>, std::sync::Condvar) =
    (std::sync::Mutex::new(false), std::sync::Condvar::new());

/// How often the memory of a value wait a queue stands at is read.
const VALUE_WATCH: std::time::Duration = std::time::Duration::from_micros(100);

/// The thread that reads the memory value a queue stands at, while one
/// does, and has the queues looked at once it is met.
///
/// A queue's wait for a memory value is the card's on the console: the
/// card goes on when the value is there, whoever stored it. The title
/// stores one such value with its CPU, with no call of ours behind the
/// store: its CPU gate word, by a job that nothing on its CPU waits for.
/// Everything else that
/// looks at the queues is a call of the title's or a landing of ours
/// ([`release_held`]'s callers), and the title need not make one: its
/// render thread, in a synchronous texture read-back, submits and then
/// spins on its fence's memory, the signal of which the queue holds behind
/// the gate's wait. With the store after the last look, no frame followed
/// (five runs, the first frame of the world at a cap of
/// 60).
///
/// `LARP_FAST_VALUE_WATCH=1` (`crate::perf_flags::fast_value_watch`, default
/// off; ported from `larp-more-better v0.6.3`, GPL-3.0-or-later): while a
/// queue stands, spin-poll for [`SPIN_BUDGET`] before sleeping. Both modes
/// check immediately on wake and use the high-resolution timer so a 100 us
/// nap need not take a whole system tick.
fn watch_values() {
    crate::host::frame_thread();
    let fast = crate::perf_flags::fast_value_watch();
    loop {
        wait_to_stand();
        if fast {
            VALUE_WATCH_WAKES.fetch_add(1, Ordering::Relaxed);
            let watched = watch_stand(
                value_met_now,
                || STANDING.load(Ordering::Acquire),
                value_met_hit,
                SPIN_BUDGET,
                VALUE_WATCH,
                crate::frame::sleep_coarse,
            );
            SPIN_HITS.fetch_add(watched.spin_hits, Ordering::Relaxed);
            SLEEP_HITS.fetch_add(watched.sleep_hits, Ordering::Relaxed);
            WAIT_US.fetch_add(watched.wait_us, Ordering::Relaxed);
            continue;
        }
        watch_stand(
            value_met_now,
            || STANDING.load(Ordering::Acquire),
            value_met_hit,
            std::time::Duration::ZERO,
            VALUE_WATCH,
            crate::frame::sleep_coarse,
        );
    }
}

/// Blocks the watcher until a queue stands at an unmet memory value.
fn wait_to_stand() {
    let mut stands = lock(&STANDS_AT_VALUE.0);
    while !*stands {
        let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
        stands = STANDS_AT_VALUE.1.wait(stands).unwrap_or_else(|e| e.into_inner());
    }
}

/// Whether the memory value a waiting queue stands at is met now.
fn value_met_now() -> bool {
    // Without a wait for a lock a looker holds: it looks itself.
    WAITING.try_lock().is_ok_and(|waiting| {
        waiting.iter().any(|&q| {
            // SAFETY: a live queue: one is freed and taken off the list with the list locked ([`release`]).
            let held = unsafe { &(*(q as *const Queue)).held };
            held.try_lock().is_ok_and(|held| matches!(held.front(), Some(Held::Value(wait)) if wait.met()))
        })
    })
}

/// A met value no call stood behind: the queues are looked at.
fn value_met_hit() {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let seen = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if seen <= 4 || seen.is_power_of_two() {
        tracing::debug!(
            times = seen,
            "queues: a memory value a queue stood at was stored with no call behind it; the queues are looked at"
        );
    }
    release_held(false, Releaser::Watcher);
}

/// Mirror of [`STANDS_AT_VALUE`] the fast watch reads without its lock.
static STANDING: AtomicBool = AtomicBool::new(false);
static VALUE_WATCH_WAKES: AtomicU64 = AtomicU64::new(0);
static SPIN_HITS: AtomicU64 = AtomicU64::new(0);
static SLEEP_HITS: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);

/// How long the fast watch spins before it naps ([`watch_stand`]).
const SPIN_BUDGET: std::time::Duration = std::time::Duration::from_micros(250);
const SPINS_PER_LOOK: u32 = 32;

/// For the frame-rate line: the fast value watch's wakes, values met while
/// spinning and after a nap, and microseconds to a hit; zeroed.
#[allow(dead_code)]
pub(crate) fn value_watch_counts() -> [u64; 4] {
    [&VALUE_WATCH_WAKES, &SPIN_HITS, &SLEEP_HITS, &WAIT_US].map(|count| count.swap(0, Ordering::Relaxed))
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Watched {
    spin_hits: u64,
    sleep_hits: u64,
    wait_us: u64,
}

/// While `standing`: spin-polls `met` for `spin`, then polls it after each
/// `nap` (slept by `sleep`); each time it is met calls `hit` and then naps
/// once, so a value that stays met (the queue not yet released) is not
/// hammered.
fn watch_stand(
    mut met: impl FnMut() -> bool,
    standing: impl Fn() -> bool,
    mut hit: impl FnMut(),
    spin: std::time::Duration,
    nap: std::time::Duration,
    mut sleep: impl FnMut(std::time::Duration),
) -> Watched {
    let mut watched = Watched::default();
    let began = std::time::Instant::now();
    let mut waiting_since = began;
    let mut slept = false;
    let mut just_hit = false;
    while standing() {
        if met() {
            if just_hit {
                sleep(nap);
                slept = true;
                just_hit = false;
                continue;
            }
            if slept {
                watched.sleep_hits += 1;
            } else {
                watched.spin_hits += 1;
            }
            watched.wait_us += u64::try_from(waiting_since.elapsed().as_micros()).unwrap_or(u64::MAX);
            hit();
            just_hit = true;
            continue;
        }
        if just_hit {
            waiting_since = std::time::Instant::now();
            just_hit = false;
        }
        if began.elapsed() < spin {
            for _ in 0..SPINS_PER_LOOK {
                std::hint::spin_loop();
            }
        } else {
            sleep(nap);
            slept = true;
        }
    }
    watched
}

/// Says whether a queue stands at an unmet wait for a memory value
/// ([`STANDS_AT_VALUE`]), and starts the thread that watches for it.
fn stands_at_value(stands: bool) {
    // Only the holder of RELEASING writes either copy. Take the
    // condition variable's mutex only for an actual transition.
    if STANDING.load(Ordering::Relaxed) == stands {
        return;
    }
    let mut now = lock(&STANDS_AT_VALUE.0);
    *now = stands;
    STANDING.store(stands, Ordering::Release);
    drop(now);
    if stands {
        static WATCHER: std::sync::Once = std::sync::Once::new();
        WATCHER.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("larp-value-wait".into()).spawn(watch_values) {
                tracing::warn!(error = %e, "queues: no thread to watch the memory values they wait for");
            }
        });
        STANDS_AT_VALUE.1.notify_one();
    }
}

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

// Queues wait for fences, and a list is cut into host lists at its waits
// for memory values (`crate::list::cut`): a queue runs a submission part by
// part ([`submit_cut`]), standing at each wait until the value is in
// memory, with everything recorded before the wait run and its
// bottom-of-pipe writes done, as on the console.
//
// Holding a submission whole made the title's queues wait for each other:
// a graphics submission was held for a value a compute list writes, and
// that compute list for a value an earlier list of the same graphics
// submission writes. Nothing moved until the present forced it, and the
// title reached its present only after waiting about 2.5 s, every frame
// (four runs: 2.4-2.9 s from the last submission to the present call,
// 13-32 ms before waits were honoured; the frame's main graphics
// submissions, 88 lists, ran forced, the compute lists before them).
// Held list by list a wait still held its whole list: the title's lists
// are chains of jobs, each behind a wait for a value another queue's list
// writes in the middle of its own chain (one frame: a compute
// list of 433 commands with 13 waits; graphics lists of the form "341
// dispatches, wait, draws"), so two lists each waited for a write behind
// the other's wait and only the present moved them, in the wrong order.
//
// A present runs what queues still hold: a wait is not kept across frames.

/// A submission to a queue whose lists are cut at their waits.
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    tele(crate::queues::for_kind(queue(this).kind), T_SUBMITS, 1);
    // `LARP_SUBMIT_AHEAD`: detach host lists on the title thread and prepare/submit on the layer thread.
    if crate::submitahead::on() {
        let began = std::time::Instant::now();
        let ahead = Ahead::take(this, lists);
        crate::dlssfg::submitted(lists);
        crate::submitahead::push_lists(ahead, began);
        return;
    }
    let held = lock(&queue(this).held);
    let first = if held.is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    let late = first > 0 && crate::host::late();
    // A concurrent signal or wait on this title queue goes after every
    // group of the immediate submission.
    let sent = late && crate::host::sendprep::execute(host, &lists[..first], crate::queues::for_kind(queue(this).kind));
    drop(held);
    if late && !sent {
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        host.execute_late(taken, order, crate::queues::for_kind(queue(this).kind), [0; 2]);
    } else if first > 0 && !late {
        let now: Vec<_> = lists[..first]
            .iter()
            .flat_map(|&l| crate::list::host_lists_of(l))
            .collect();
        host.execute(&now);
        // They have run: their descriptor tables' slots are free again, as
        // on the path without cuts ([`execute`]). This path replaced that
        // one without the call, so the lists that run at once kept their
        // slots until the title's reset and the ring ran out as before
        // (one run: 3,143 of 15,942 tables refused in one frame).
        crate::list::tables_done(&lists[..first]);
    }
    // An upscaler dispatch among them is the one the next present's frame
    // generation goes by, whether its list runs now or is held at a wait:
    // the present runs what the queues still hold before it shows anything.
    crate::dlssfg::submitted(lists);
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::debug!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "queues: a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        tele(crate::queues::for_kind(queue(this).kind), T_HELD_PARTS, parts.len() as u64);
        {
            let mut held = lock(&queue(this).held);
            let first = held.is_empty();
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(Held::Value));
                held.push_back(Held::Run(taken, order, [0; 2]));
            }
            if first && !held.is_empty() {
                mark_waiting(this);
            }
        }
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false, Releaser::Queue);
}

/// `LARP_SUBMIT_AHEAD` (`crate::submitahead`): detached title submission sent on the layer thread.
/// Ported from LarpCity PR #5706 (GPL-3.0-or-later), adapted to VODKA's
/// queue (`VecDeque<Held>` with the `WAITING_LEN` mirror).
pub(crate) struct Ahead {
    queue: usize,
    to: usize,
    head: Option<(Vec<crate::list::Detached>, Vec<usize>)>,
    counts: Vec<usize>,
    tail: crate::list::Parts,
    lists: usize,
}

// SAFETY: detached host command lists are Send, and the queue stays live until `release`,
// which drains `submitahead` first.
unsafe impl Send for Ahead {}

impl Ahead {
    fn take(this: This, lists: &[This]) -> Ahead {
        let cut = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
        let counts = crate::host::sendprep::ahead_counts(&lists[..cut]);
        let head = (cut > 0).then(|| crate::list::detach(&lists[..cut]));
        let tail = if cut < lists.len() { crate::list::detach_parts(&lists[cut..]) } else { Vec::new() };
        Ahead {
            queue: this as usize,
            to: crate::queues::for_kind(queue(this).kind),
            head,
            counts,
            tail,
            lists: lists.len(),
        }
    }

    pub(crate) fn lists(&self) -> usize {
        self.lists
    }

    pub(crate) fn head_len(&self) -> usize {
        self.head.as_ref().map_or(0, |(_, order)| order.len())
    }

    pub(crate) fn prepare(&self) -> crate::host::sendprep::AheadPreparation {
        let (taken, order) = self.head.as_ref().expect("only immediate prefixes are offered");
        crate::host::sendprep::prepare_ahead(taken, order, &self.counts)
    }

    pub(crate) fn run(self, prepared: Option<crate::host::sendprep::AheadPreparation>) {
        let this = self.queue as This;
        let Some(host) = crate::host::host() else {
            return;
        };
        // Only the immediate prefix can split. A held run must retain its
        // wait dependencies and will be submitted by release_held.
        let gate = &queue(this).held;
        let mut held = lock(gate);
        let mut behind = self.head;
        if held.is_empty() && let Some((taken, order)) = behind.take() {
            drop(held);
            crate::submitahead::own_lists(|| {
                crate::host::sendprep::execute_ahead(host, taken, order, self.counts, self.to, prepared);
            });
            if self.tail.is_empty() {
                release_held(false, Releaser::Queue);
                return;
            }
            held = lock(gate);
        }
        if behind.is_some() || !self.tail.is_empty() {
            tele(self.to, T_HELD_PARTS, (usize::from(behind.is_some()) + self.tail.len()) as u64);
            let first = held.is_empty();
            if let Some((taken, order)) = behind {
                held.push_back(Held::Run(taken, order, [0; 2]));
            }
            for (waits, taken, order) in self.tail {
                held.extend(waits.into_iter().map(Held::Value));
                held.push_back(Held::Run(taken, order, [0; 2]));
            }
            if first {
                mark_waiting(this);
            }
        }
        drop(held);
        release_held(false, Releaser::Queue);
    }
}

/// `LARP_SUBMIT_AHEAD_WAIT=worker`: a title submission whose lists' calls are
/// written down, closed on the title's thread ([`execute`]) and queued on
/// `larp-submit-ahead` before their translation is done: waited for there
/// at its turn, or ahead of it (`crate::submitahead`'s translate-ahead
/// thread) while earlier calls are sent ([`WrittenDown::translate`]), then
/// sent at its turn ([`Translated::run`]).
pub(crate) struct WrittenDown {
    queue: usize,
    closed: crate::list::ThinClosed,
}

impl WrittenDown {
    pub(crate) fn new(this: This, closed: crate::list::ThinClosed) -> Self {
        WrittenDown { queue: this as usize, closed }
    }

    pub(crate) fn lists(&self) -> usize {
        self.closed.lists()
    }

    /// Waits for the translation of the submission's lists
    /// ([`crate::list::ThinClosed::wait`], helping with it), on whichever
    /// thread: nothing is sent, and the lists of ours made are held until
    /// [`Translated::run`] detaches them, in line.
    pub(crate) fn translate(self) -> Translated {
        Translated { queue: self.queue, made: self.closed.wait() }
    }
}

/// A [`WrittenDown`] submission whose translation is done ([`WrittenDown::translate`]),
/// to be sent in line on `larp-submit-ahead` ([`Translated::run`]).
pub(crate) struct Translated {
    queue: usize,
    made: crate::list::ThinMade,
}

// SAFETY: the lists of ours made and their recordings are handed to the one
// thread that sends them; the queue stays live until `release`, which drains
// `submitahead` first.
unsafe impl Send for Translated {}

impl Translated {
    pub(crate) fn run(self) {
        run_written(self.queue as This, &self.made);
    }
}

/// On `larp-submit-ahead`, in line with the queue's other calls, once the
/// translation of a submission's lists is done ([`WrittenDown::translate`]):
/// submits the lists of ours as [`execute`] does with submit ahead on,
/// there and then: anything queued behind it (a signal) is run after it, so
/// it is not queued again ([`Ahead::run`]). `made` is kept by the caller
/// until the lists are detached.
fn run_written(this: This, made: &crate::list::ThinMade) {
    let lists = &made[..];
    if crate::host::host().is_none() {
        return;
    }
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Queue);
    if crate::hudless::wanted() {
        for &list in lists {
            crate::list::submit_hudless(list);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::submitted(this as usize, queue(this).kind, lists.iter().flat_map(|&l| crate::list::host_parts(l)));
    tele(crate::queues::for_kind(queue(this).kind), T_SUBMITS, 1);
    let ahead = Ahead::take(this, lists);
    crate::dlssfg::submitted(lists);
    ahead.run(None);
}

/// Publish exactly on the empty-to-nonempty transition under the queue
/// mutex, paired with drain_held removing the queue under that mutex.
/// WAITING readers use try_lock or release WAITING before taking the gate.
fn mark_waiting(this: This) {
    let mut waiting = lock(&WAITING);
    if !waiting.contains(&(this as usize)) {
        waiting.push(this as usize);
        WAITING_LEN.store(waiting.len(), Ordering::Release);
    }
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push_back(what());
    true
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Called
/// where a fence may have moved: after a signal and after a submission (a
/// list's bottom-of-pipe write may be into a fence), never from inside
/// one. `by` says who calls, for the count of waits to take
/// [`RELEASING`].
pub(crate) fn release_held(all: bool, by: Releaser) {
    if WAITING_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    // A concurrent pass may empty WAITING after the mirror check.
    // drain_held already handles an empty snapshot under RELEASING.
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Release);
    // `LARP_OPT_RELEASE_HELD`: passes that do not wait for another.
    if crate::renderopt::release_held() {
        release_held_flagged(all, by);
        return;
    }
    let _one = releasing(by);
    drain_held(all);
}

/// `LARP_OPT_RELEASE_HELD` (ported from the newer source tree): set by a
/// pass that found [`RELEASING`] held and left; the holder, having let the
/// lock go, finds it and runs one more pass (not forced).
///
/// Nothing is lost: the flag is set (sequentially consistent) before the
/// failed try-lock, so the holder that made it fail lets the lock go after
/// the set, and every holder reads the flag after letting the lock go; a
/// holder clears it only right before a pass, which then sees what the
/// flag was set for. A holder that finds the flag but cannot take the lock
/// again leaves it to the thread that has the lock, which reads the flag
/// in its turn. Every holder of [`RELEASING`] does so ([`release`] too).
static RECHECK: AtomicBool = AtomicBool::new(false);

/// [`release_held`] with `LARP_OPT_RELEASE_HELD`: a title queue call, the
/// helper and the value watcher, not forcing, leave at a held lock (the
/// flag set); a fence signal and the present wait for it as before.
fn release_held_flagged(all: bool, by: Releaser) {
    let speculative = !all && matches!(by, Releaser::Queue | Releaser::Helper | Releaser::Watcher);
    let mut one = if speculative {
        RECHECK.store(true, Ordering::SeqCst);
        match RELEASING.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                return;
            }
        }
    } else {
        releasing(by)
    };
    let mut all = all;
    loop {
        RECHECK.store(false, Ordering::SeqCst);
        drain_held(all);
        drop(one);
        if !RECHECK.load(Ordering::SeqCst) {
            break;
        }
        // A rerun never forces: what was left for it is a speculative pass.
        all = false;
        one = match RELEASING.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                break;
            }
        };
    }
}

/// One pass over the waiting queues, [`RELEASING`] held by the caller.
/// Waits a present passed unmet (BuildWatch audit, item C): a fence below its value, a memory
/// value not reached. Each one means the part behind it ran before what it waited for.
const FORCED_FENCE: usize = 0;
const FORCED_VALUE: usize = 1;
static FORCED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// One line per report interval: how many held waits presents passed unmet.
pub(crate) fn forced_report(frames: f64) {
    let [fence, value] = [FORCED_FENCE, FORCED_VALUE].map(|i| FORCED[i].swap(0, Ordering::Relaxed));
    let line = format!(
        "queues: waits a present passed unmet per frame: fence {:.2}, memory value {:.2} (0 means every held \
         submission ran after what it waited for)",
        fence as f64 / frames.max(1.0),
        value as f64 / frames.max(1.0),
    );
    if fence + value == 0 {
        tracing::info!("{line}");
    } else {
        tracing::warn!("{line}");
    }
    telemetry_report(frames);
}

// Wave 9F: what the title's queues give each host queue (`crate::queues`)
// and what holds it back on the CPU, so the cross-queue waits CARDZONES
// shows ("behind a wait for the other queue") can be traced to their
// source. Always counted (relaxed atomics, a few per submission) and said
// once per report interval with [`forced_report`].
//
// The GPU waits themselves are placed by `crate::host::Host::order` (the
// other host queue) and `Host::behind_copies` (the copy queue). Both keep
// a monotonic waterline per consumer queue and skip a value already
// waited for or already completed, and the copy queue's fence is signalled
// once per batch (`Host::signal_copies`). So what is left here is
// how often a held run reaches the card behind a mark of the other queue,
// and how long title fence waits hold a queue on the CPU. That second
// figure is the room a GPU-side title fence wait (larp-more-better
// v0.6.3's `LARP_NATIVE_FENCE_WAIT`, which needs `crate::host`) would have.

/// Title `ExecuteCommandLists` calls on a host queue's title queues.
const T_SUBMITS: usize = 0;
/// Parts of them held behind a wait (fence, memory value or what the queue
/// held already).
const T_HELD_PARTS: usize = 1;
/// Held runs released to the host queue.
const T_RUNS: usize = 2;
/// Of them, behind a bottom-of-pipe write's mark of the other host queue
/// (a host queue wait, unless that queue's fence is there already).
const T_RUN_AFTER: usize = 3;
/// Of them, released in the same pass right behind another held run of
/// the queue with only waits met in memory between: one host submission
/// could have carried both ([`held_run_merge`]).
const T_BACK_TO_BACK: usize = 4;
/// Of them, joined to the run before ([`held_run_merge`]).
const T_MERGED: usize = 5;
/// Title fence waits the queue stood at (the fence below its value when
/// given), released.
const T_FENCE_STOOD: usize = 6;
/// Microseconds those waits held the queue on the CPU.
const T_FENCE_US: usize = 7;
/// Of those waits, the fence last signalled by a title queue on the same
/// host queue. The host queue's own order covers the producer's lists
/// there. A late signal also stands behind the other queue's flights and
/// the CPU-side landing of their writes, so this counts candidates, not
/// waits that are safe to drop.
const T_FENCE_SAME: usize = 8;
/// Of those waits, the fence last signalled by a title queue on the other
/// host queue. The rest were signalled by the CPU or by nothing seen.
const T_FENCE_OTHER: usize = 9;
const T_COUNT: usize = 10;

/// Per host queue, the `T_` counts since the last report.
static TELEMETRY: [[AtomicU64; T_COUNT]; 2] = [const { [const { AtomicU64::new(0) }; T_COUNT] }; 2];

fn tele(host_queue: usize, at: usize, n: u64) {
    TELEMETRY[host_queue][at].fetch_add(n, Ordering::Relaxed);
}

/// The host queue each title fence was last signalled from by a title
/// queue (fence address, host queue), newest last. Telemetry only: a freed
/// fence's address reused by another at most misfiles a few waits.
static PRODUCERS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
/// The fences [`PRODUCERS`] keeps (the title makes a handful).
const PRODUCERS_MOST: usize = 64;

/// A title queue on host queue `host_queue` signals `fence`.
fn note_producer(fence: usize, host_queue: usize) {
    note_in(&mut lock(&PRODUCERS), fence, host_queue, PRODUCERS_MOST);
}

fn note_in(producers: &mut Vec<(usize, usize)>, fence: usize, host_queue: usize, most: usize) {
    if let Some(last) = producers.last_mut()
        && last.0 == fence
    {
        last.1 = host_queue;
        return;
    }
    if let Some(at) = producers.iter().rposition(|&(f, _)| f == fence) {
        producers.remove(at);
    } else if producers.len() >= most {
        producers.remove(0);
    }
    producers.push((fence, host_queue));
}

/// The host queue `fence` was last signalled from by a title queue.
fn producer(fence: usize) -> Option<usize> {
    lock(&PRODUCERS).iter().find(|&&(f, _)| f == fence).map(|&(_, q)| q)
}

/// A title fence wait a queue on host queue `consumer` stood at since
/// `since` is passed.
fn fence_waited(consumer: usize, fence: usize, since: std::time::Instant) {
    tele(consumer, T_FENCE_STOOD, 1);
    tele(consumer, T_FENCE_US, u64::try_from(since.elapsed().as_micros()).unwrap_or(u64::MAX));
    match producer(fence) {
        Some(p) if p == consumer => tele(consumer, T_FENCE_SAME, 1),
        Some(_) => tele(consumer, T_FENCE_OTHER, 1),
        None => {}
    }
}

/// One line per report interval of [`TELEMETRY`], per frame; zeroed.
fn telemetry_report(frames: f64) {
    let t = TELEMETRY.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Ordering::Relaxed)));
    if t.iter().flatten().all(|&n| n == 0) {
        return;
    }
    let per = |n: u64| n as f64 / frames.max(1.0);
    let side = |q: usize| {
        let c = &t[q];
        format!(
            "{} {:.1} submissions, {:.1} parts held, {:.1} held runs released ({:.1} behind a mark of the other \
             host queue, {:.1} back to back past waits met in memory, {:.1} joined), {:.2} title fence waits stood \
             at for {:.3} ms on the CPU ({:.2} signalled from the same host queue, {:.2} from the other)",
            crate::queues::name(q),
            per(c[T_SUBMITS]),
            per(c[T_HELD_PARTS]),
            per(c[T_RUNS]),
            per(c[T_RUN_AFTER]),
            per(c[T_BACK_TO_BACK]),
            per(c[T_MERGED]),
            per(c[T_FENCE_STOOD]),
            per(c[T_FENCE_US]) / 1000.0,
            per(c[T_FENCE_SAME]),
            per(c[T_FENCE_OTHER]),
        )
    };
    tracing::info!(
        "queues: per frame, the title's queue work by host queue: {}; {}",
        side(crate::queues::GRAPHICS),
        side(crate::queues::COMPUTE)
    );
}

/// `LARP_HELD_RUN_MERGE` (default on; `0` / `off` / `false` / `no` turns it off):
/// a held run released by [`drain_held`] takes along the runs right behind it
/// whose waits memory meets already ([`joinable`]), as one host submission: one
/// `ExecuteCommandLists`, one fence signal and one pass of submission
/// preparation instead of several. The GPU order is the same. The parts
/// ran one right after the other on the same host queue anyway.
///
/// The host decides some things per submission, and a join would put the
/// earlier part behind what only the later one needs: a setup list's wait for
/// everything on the other host queue, a wait for a texture or range a flight
/// of the other queue touches, or a settle for title memory the later part
/// reads. [`T_BACK_TO_BACK`] counts the chances either way, so a benchmark can
/// weigh the tradeoff.
fn held_run_merge() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool_default_on(
        &ON,
        "LARP_HELD_RUN_MERGE",
        "held runs behind waits met in memory join the run before",
    )
}

/// The most list places a joined run takes ([`held_run_merge`]).
const HELD_RUN_MERGE_MOST: usize = 256;

/// What [`joinable`] sees of a held entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Look {
    /// A wait for a memory value that memory meets now.
    Met,
    /// A wait for a memory value that memory does not meet now.
    Unmet,
    /// A run of `lists` list places; `clear`: not behind a mark of either
    /// host queue.
    Run { lists: usize, clear: bool },
    /// A fence wait or a signal: an order point a join must not cross.
    Other,
}

fn look(held: &Held) -> Look {
    match held {
        Held::Value(wait) if wait.met() => Look::Met,
        Held::Value(_) => Look::Unmet,
        Held::Run(_, order, after) => Look::Run { lists: order.len(), clear: *after == [0; 2] },
        Held::Sending | Held::Wait(..) | Held::Signal(..) => Look::Other,
    }
}

/// With a run of `lists` list places just taken off a queue and the queue's
/// entries behind it (`behind`, front first): how many waits, all met in
/// memory, stand before a run that may join it. That run must not be
/// behind a mark, and the two together take at most `most` places.
fn joinable(behind: impl Iterator<Item = Look>, lists: usize, most: usize) -> Option<usize> {
    let mut values = 0;
    for look in behind {
        match look {
            Look::Met => values += 1,
            Look::Run { lists: more, clear } => return (clear && lists + more <= most).then_some(values),
            Look::Unmet | Look::Other => return None,
        }
    }
    None
}

/// Appends run `more` (its lists and their order) to run `lists`, `order`:
/// its order's places move past the lists already there.
fn join<T>(lists: &mut Vec<T>, order: &mut Vec<usize>, more: Vec<T>, more_order: Vec<usize>) {
    let base = lists.len();
    lists.extend(more);
    order.extend(more_order.into_iter().map(|i| base + i));
}

/// Temporarily yield the producer lock, retaining the queue's place in
/// WAITING and the releaser's exclusive right to consume it. The popped
/// run already left room for the marker. No producer removes entries.
fn while_sending<'a>(
    gate: &'a std::sync::Mutex<VecDeque<Held>>,
    mut held: std::sync::MutexGuard<'a, VecDeque<Held>>,
    send: impl FnOnce(),
) -> std::sync::MutexGuard<'a, VecDeque<Held>> {
    held.push_front(Held::Sending);
    drop(held);
    send();
    let mut held = lock(gate);
    assert!(matches!(held.pop_front(), Some(Held::Sending)));
    held
}

fn drain_held(all: bool) {
    // Whether a queue is left standing at a memory value: the last pass
    // over the queues says (it moves nothing).
    let mut at_value;
    loop {
        at_value = false;
        if WAITING_LEN.load(Ordering::Acquire) == 0 {
            break;
        }
        // One graphics and four compute queues normally fit inline.
        // Keep the overflow path for titles creating additional queues.
        let queues = smallvec::SmallVec::<[usize; 8]>::from_slice(&lock(&WAITING));
        let mut moved = false;
        for q in queues {
            // SAFETY: a live queue: one is freed and taken off the list
            // only with `RELEASING` held, which this pass holds
            // ([`release`]).
            let gate = unsafe { &(*(q as *const Queue)).held };
            // SAFETY: a live queue, as above.
            let host_queue = crate::queues::for_kind(unsafe { (*(q as *const Queue)).kind });
            let mut held = lock(gate);
            // Whether this pass took a run off the queue with only waits
            // met in memory taken since: a run behind could have gone in
            // the same host submission ([`T_BACK_TO_BACK`]).
            let mut run_behind = false;
            loop {
                let met = match held.front() {
                    None => break,
                    Some(Held::Wait(fence, value, _))
                        if crate::fence::value(fence.as_this()) < *value =>
                    {
                        if !all {
                            break;
                        }
                        // Passed at a present before its fence reached the value.
                        FORCED[FORCED_FENCE].fetch_add(1, Ordering::Relaxed);
                        None
                    }
                    Some(Held::Value(wait)) => match value_met(wait) {
                        None if !all => {
                            at_value = true;
                            break;
                        }
                        met => met,
                    },
                    Some(_) => None,
                };
                match held.pop_front().expect("the queue holds the entry just checked") {
                    Held::Sending => unreachable!("only the sending pass consumes this queue"),
                    Held::Wait(fence, _, stood) => {
                        crate::submitahead::wait_passed();
                        run_behind = false;
                        if let Some(since) = stood {
                            fence_waited(host_queue, fence.addr(), since);
                        }
                    }
                    Held::Value(wait) => {
                        crate::submitahead::wait_passed();
                        // Met in memory, the part behind may join the run
                        // before; behind a mark or forced, it may not.
                        if met != Some([0; 2]) {
                            run_behind = false;
                        }
                        // The part behind the wait goes behind the write
                        // that meets it, on whichever host queue.
                        if let Some(after) = met
                            && after != [0; 2]
                            && let Some(Held::Run(_, _, behind)) = held.iter_mut().find(|h| matches!(h, Held::Run(..)))
                        {
                            for (b, a) in behind.iter_mut().zip(after) {
                                *b = (*b).max(a);
                            }
                        }
                        // Passed at a present without being met: what the
                        // queue stood at.
                        if all && met.is_none() {
                            FORCED[FORCED_VALUE].fetch_add(1, Ordering::Relaxed);
                            static SEEN: AtomicU64 = AtomicU64::new(0);
                            if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    queue = format_args!("{q:#x}"),
                                    ?wait,
                                    "queues: a wait for a memory value was not met at a present; the queue runs on"
                                );
                            }
                        }
                    }
                    Held::Run(mut lists, mut order, after) => {
                        tele(host_queue, T_RUNS, 1);
                        if run_behind {
                            tele(host_queue, T_BACK_TO_BACK, 1);
                        }
                        if after[crate::queues::other(host_queue)] != 0 {
                            tele(host_queue, T_RUN_AFTER, 1);
                        }
                        // `LARP_HELD_RUN_MERGE`: the runs right behind,
                        // past waits memory meets now, go in this one's
                        // host submission ([`held_run_merge`]).
                        if held_run_merge() {
                            while let Some(values) = joinable(held.iter().map(look), order.len(), HELD_RUN_MERGE_MOST) {
                                // Waits met in memory: nothing to carry.
                                held.drain(..values);
                                crate::submitahead::wait_passed();
                                let Some(Held::Run(more, more_order, _)) = held.pop_front() else {
                                    unreachable!("joinable stops at a run");
                                };
                                join(&mut lists, &mut order, more, more_order);
                                tele(host_queue, T_RUNS, 1);
                                tele(host_queue, T_BACK_TO_BACK, 1);
                                tele(host_queue, T_MERGED, 1);
                            }
                        }
                        run_behind = true;
                        // Diagnostics: the fed heap's check names the
                        // lists a released part (`crate::heapfeed::Released`).
                        #[cfg(feature = "diagnostics")]
                        let _released = crate::heapfeed::Released::part();
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(q, || {
                            format!(
                                "RUN held submission of {} lists (forced {all})",
                                order.len()
                            )
                        });
                        // Diagnostics: the part behind this one stands at
                        // waits that are met already, so the two could have
                        // been one host submission (one wait for the card,
                        // each range shaders write compared once).
                        #[cfg(feature = "diagnostics")]
                        {
                            let waits = held.iter().take_while(|h| matches!(h, Held::Value(_))).count();
                            if waits > 0
                                && matches!(held.get(waits), Some(Held::Run(..)))
                                && held.iter().take(waits).all(|h| matches!(h, Held::Value(w) if w.met()))
                            {
                                crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                            }
                        }
                        if crate::host::late()
                            && let Some(host) = crate::host::host()
                        {
                            // Not waited for: the host keeps the lists
                            // until they are settled.
                            let send = || host.execute_late(lists, order, host_queue, after);
                            if all {
                                // A present must not force a newly appended
                                // wait while sending the previous frame.
                                send();
                            } else {
                                held = while_sending(gate, held, send);
                            }
                        } else {
                            let _ = after;
                            let ran = {
                                let runs: Vec<&crate::host::HostList> =
                                    order.iter().map(|&i| lists[i].host()).collect();
                                match crate::host::host() {
                                    Some(host) => {
                                        host.execute(&runs);
                                        true
                                    }
                                    None => false,
                                }
                            };
                            // They have run: their host lists are used again.
                            if ran {
                                crate::list::recycle(lists, &order);
                            }
                        }
                        if all {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Forced, 1);
                            static ONCE: AtomicBool = AtomicBool::new(false);
                            if !ONCE.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "queues: a queue still held a submission at a present; its fence was not reached"
                                );
                            }
                        }
                    }
                    // Behind what was sent to the card and not waited
                    // for, if anything was.
                    Held::Signal(fence, value) => {
                        run_behind = false;
                        if !crate::host::late_signal(fence.addr(), value) {
                            crate::fence::set(fence.as_this(), value);
                        }
                    }
                }
                moved = true;
            }
            if held.is_empty() {
                let mut waiting = lock(&WAITING);
                waiting.retain(|&w| w != q);
                WAITING_LEN.store(waiting.len(), Ordering::Release);
            }
        }
        if !moved {
            break;
        }
    }
    stands_at_value(at_value);
}

/// What each waiting queue holds, for the stall report (`crate::stall`):
/// its kind, what it stands at with the value there now, and what is
/// behind that. A title thread that waits for a fence a queue holds a
/// signal of, before the present that would run the queue on, waits for
/// good (the title's synchronous texture read-back does, in three runs).
/// Looks without waiting: a lock found held is said.
pub(crate) fn held_report() -> Vec<String> {
    let Ok(waiting) = WAITING.try_lock() else {
        return vec!["queues: the list of waiting queues is locked".into()];
    };
    let mut lines = Vec::new();
    for &q in waiting.iter() {
        // SAFETY: a live queue: one is freed and taken off the list with the list locked ([`release`]).
        let queue = unsafe { &*(q as *const Queue) };
        let Ok(held) = queue.held.try_lock() else {
            lines.push(format!("queue {q:#x} kind {}: what it holds is locked", queue.kind));
            continue;
        };
        let stands = match held.front() {
            None => "nothing".to_string(),
            Some(Held::Sending) => "a run being submitted".to_string(),
            Some(Held::Wait(fence, value, _)) => {
                format!("a wait for the fence {:#x} to reach {value} (now {})", fence.addr(), crate::fence::value(fence.as_this()))
            }
            Some(Held::Value(wait)) => format!("{wait:?} (in memory now: {:?})", wait.now()),
            Some(Held::Run(_, order, _)) => format!("a submission of {} lists", order.len()),
            Some(Held::Signal(fence, value)) => format!("a signal of the fence {:#x} to {value}", fence.addr()),
        };
        let count = |f: fn(&Held) -> bool| held.iter().filter(|h| f(h)).count();
        let signals: Vec<String> = held
            .iter()
            .filter_map(|h| match h {
                Held::Signal(fence, value) => {
                    Some(format!("{:#x} to {value} (now {})", fence.addr(), crate::fence::value(fence.as_this())))
                }
                _ => None,
            })
            .take(4)
            .collect();
        lines.push(format!(
            "queue {q:#x} kind {} stands at {stands}; behind it {} fence waits, {} value waits, {} submissions, {} signals {signals:?}",
            queue.kind,
            count(|h| matches!(h, Held::Wait(..))),
            count(|h| matches!(h, Held::Value(_))),
            count(|h| matches!(h, Held::Run(..))),
            count(|h| matches!(h, Held::Signal(..))),
        ));
    }
    lines
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run. If it may, per host queue the
/// fence value from which the card has run what came before the
/// bottom-of-pipe write that meets it (0: none), which the part behind the
/// wait goes behind.
fn value_met(wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    if wait.met() {
        return Some([0; 2]);
    }
    if crate::host::late() { crate::host::late_met(wait) } else { None }
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "queues: command queue made");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        held: Default::default(),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "queues: console command queue made");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
/// The title's release of a queue reference. The last one frees the queue,
/// which may still be in [`WAITING`]; whoever reads a queue through that
/// list holds [`RELEASING`] (a pass of [`release_held`], from its copy of
/// the list to its end) or the list's own lock (the memory value watcher,
/// the stall report). So the last release takes both, in a pass's order,
/// and removes the address. With old readers gone and new ones unable to
/// find it, the queue and all its detached lists can drop outside both
/// locks. A release that leaves a reference takes neither.
extern "system" fn release(this: This) -> u32 {
    object::release_boxed_held::<Queue, _>(this, || {
        crate::submitahead::drain(crate::submitahead::Drain::Release);
        {
            let _one = releasing(Releaser::Queue);
            let mut waiting = lock(&WAITING);
            waiting.retain(|&q| q != this as usize);
            WAITING_LEN.store(waiting.len(), Ordering::Release);
            if waiting.is_empty() {
                // No further pass is required to stop the value watcher.
                stands_at_value(false);
            }
        }
        // Honor a speculative pass before potentially expensive destruction
        // of the detached recordings. Only the final release took RELEASING.
        if crate::renderopt::release_held() && RECHECK.load(Ordering::SeqCst) {
            release_held(false, Releaser::Queue);
        }
    })
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    let _timed = crate::framewaits::call(crate::framewaits::Call::Execute);
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        // Lists whose calls are written down: the lists of ours made from them.
        let made;
        let lists = if crate::list::thin_on() {
            // `LARP_SUBMIT_AHEAD_WAIT=worker`: the lists are closed here and
            // their translation is waited for on `larp-submit-ahead`, in
            // line with this queue's other calls ([`run_written`]).
            if !this.is_null() && crate::submitahead::waits_for_translation() {
                let began = std::time::Instant::now();
                larp_tracy::title_thread_name("title: submits");
                let written = WrittenDown::new(this, crate::list::thin_close(lists));
                crate::submitahead::push_written(written, began);
                return;
            }
            made = crate::list::thin_submitted(lists);
            &made[..]
        } else {
            lists
        };
        larp_tracy::title_thread_name("title: submits");
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Queue);
        // Thin backs are ready. Consume their host recording keys before
        // either submit-ahead or synchronous execution can detach them.
        if crate::hudless::wanted() {
            for &list in lists {
                crate::list::submit_hudless(list);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::passes::submitted(
            this as usize,
            if this.is_null() { u32::MAX } else { queue(this).kind },
            lists.iter().flat_map(|&l| crate::list::host_parts(l)),
        );
        if !this.is_null() {
            submit_cut(this, lists);
            return;
        }
        crate::submitahead::drain(crate::submitahead::Drain::Other);
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order, [0; 2])
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::host_list(l) {
                    Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        let host_lists: Vec<_> = lists
            .iter()
            .flat_map(|&l| crate::list::host_lists_of(l))
            .collect();
        host.execute(&host_lists);
        crate::list::tables_done(lists);
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false, Releaser::Queue);
        return;
    }
    let _ = this;
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "queues: command lists submitted with no host device to run them");
    }
}

/// A present's plane as the title fills it (`frame_submit_thread_main`,
/// 72 bytes each): frame token, the plane's resources, then the part of
/// each that is shown and where on the screen (the title gives the whole
/// of one resource over the whole screen, `crate::planes`) and its colour
/// space.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    _source: *const u8,
    _placement: *const u8,
    colour_space: u32,
    _rest: [u32; 7],
}
const _: () = assert!(std::mem::size_of::<Plane>() == 72);
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
/// The queue stays live through the release drain, just as for Ahead.
/// Transfer the worker's retained reference if the operation is held.
pub(crate) enum FenceCall {
    Signal(usize, crate::fence::FenceRef, u64),
    Wait(usize, crate::fence::FenceRef, u64),
}

impl FenceCall {
    pub(crate) fn run(self) {
        match self {
            Self::Signal(queue, fence, value) => {
                let _ = signal_now(queue as This, fence.as_this(), value, Some(fence));
            }
            Self::Wait(queue, fence, value) => wait_now(queue as This, fence.as_this(), value, Some(fence)),
        }
    }
}

extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Signal);
    let _timed = crate::framewaits::call(crate::framewaits::Call::Signal);
    crate::framewaits::signalled(fence as usize, value);
    if !this.is_null() && crate::submitahead::busy() {
        let (queue, fence) = (this as usize, crate::fence::FenceRef::retain(fence));
        let call = FenceCall::Signal(queue, fence, value);
        crate::submitahead::push_fence(call);
        return S_OK;
    }
    signal_now(this, fence, value, None)
}

fn signal_now(this: This, fence: This, value: u64, mut retained: Option<crate::fence::FenceRef>) -> HRESULT {
    if !this.is_null() {
        note_producer(fence as usize, crate::queues::for_kind(queue(this).kind));
    }
    // A queue that waits signals after what it holds.
    if hold(this, || Held::Signal(retained.take().unwrap_or_else(|| crate::fence::FenceRef::retain(fence)), value)) {
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    if crate::host::late_signal(fence as usize, value) {
        return S_OK;
    }
    let _ = this;
    crate::fence::signal(fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Wait);
    let _timed = crate::framewaits::call(crate::framewaits::Call::Wait);
    if !this.is_null() && crate::submitahead::busy() {
        let (queue, fence) = (this as usize, crate::fence::FenceRef::retain(fence));
        let call = FenceCall::Wait(queue, fence, value);
        crate::submitahead::push_fence(call);
        return S_OK;
    }
    wait_now(this, fence, value, None);
    S_OK
}

fn wait_now(this: This, fence: This, value: u64, retained: Option<crate::fence::FenceRef>) {
    if !this.is_null() {
        let now = crate::fence::value(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.load(Ordering::Relaxed) < 8 && CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::debug!(kind = queue(this).kind, now, value, "queues: a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        let behind = {
            let mut held = lock(&queue(this).held);
            let first = held.is_empty();
            let behind = !first || now < value;
            if behind {
                let stood = (now < value).then(std::time::Instant::now);
                let fence = retained.unwrap_or_else(|| crate::fence::FenceRef::retain(fence));
                held.push_back(Held::Wait(fence, value, stood));
                if first {
                    mark_waiting(this);
                }
            }
            behind
        };
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.load(Ordering::Relaxed) < 8 && SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::debug!(
                    kind = queue(this).kind,
                    now,
                    value,
                    "queues: a queue waits for a fence not reached yet"
                );
            }
        }
        if behind {
            // The fence may have got there meanwhile.
            release_held(false, Releaser::Queue);
        } else {
            crate::submitahead::wait_passed();
        }
    }
    let _ = (this, value);
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
    /// The qword at this address of a mapped host buffer the list keeps,
    /// as the list's work left it (a host structure's compacted size).
    Mapped(usize),
    /// The answer of a title query at this address (`crate::query`), as
    /// the lists that counted it left it.
    Answer(usize),
    /// Into the layer's own memory, not the title's (`crate::query`'s
    /// answers): this value.
    Own(u64),
    /// Into the layer's own memory: the qword there plus the one at this
    /// address of a mapped host buffer the list keeps (a host query's
    /// count).
    Add(usize),
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        // The layer's own words: an aligned qword held while the list that
        // writes it is.
        let own = || {
            // SAFETY: as above.
            unsafe { &*at.cast::<std::sync::atomic::AtomicU64>() }
        };
        match self {
            Written::Own(v) => {
                own().store(v, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            Written::Add(from) => {
                // SAFETY: a qword of a mapping the list keeps.
                let n = unsafe { std::ptr::read_volatile(from as *const u64) };
                own().fetch_add(n, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            _ => {}
        }
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
            // SAFETY: a mapped buffer the list keeps until its reset.
            Written::Mapped(from) => unsafe { std::ptr::read_volatile(from as *const u64) },
            Written::Answer(from) => crate::query::landed(from),
            Written::Own(_) | Written::Add(_) => return,
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
        // Into a live piece's system copy: the piece does not see it
        // (counted).
        #[cfg(feature = "diagnostics")]
        crate::pieces::ours(at as usize, bytes, crate::pieces::Ours::BottomOfPipe);
        // Into the heap fed in the card's memory: likewise.
        crate::heapfeed::layer_wrote(at as usize, bytes);
    }
}

fn system_timestamp() -> u64 {
    let mut count = 0;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
    count as u64
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// What runs after each present, on the presenting thread, once the host's
/// Present has returned (`larp-hle` gameinput: the time from a change of
/// pad state to the presents after it).
static ON_PRESENT: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets what runs after each present.
pub fn on_present(hook: fn()) {
    let _ = ON_PRESENT.set(hook);
}

/// Frames presented so far ([`FRAMES`]).
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Counts one present without presenting (tests of present-paced state).
#[cfg(test)]
pub(crate) fn record_present_for_test() {
    FRAMES.fetch_add(1, Ordering::Relaxed);
}

/// Shows the planes' first resources in our window, the later planes laid
/// over the first (`crate::planes`).
///
/// shortcut: every plane whole over the whole window, whatever part and
/// placement its parameters give; the sources expected in the common
/// state.
extern "system" fn present(
    _: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    larp_tracy::title_thread_name("title: presents");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Present);
    let _timed = crate::framewaits::call(crate::framewaits::Call::Present);
    crate::submitahead::drain(crate::submitahead::Drain::Present);
    #[cfg(feature = "diagnostics")]
    crate::copystat::present_begins();
    #[cfg(feature = "diagnostics")]
    crate::passrec::present_begins();
    // The present is sent ahead too: what waits for a value a flight will
    // write runs behind that flight, and nothing is settled here; what a
    // queue holds runs in its own order before anything is forced.
    if crate::host::late() {
        release_held(false, Releaser::Present);
    }
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence or memory value: a wait is not kept across frames.
    //
    // On the console the queue that stands at a wait stays there, and the
    // present, posted behind it on the same queue, waits with it. The one
    // wait the title leaves to time is its CPU gate:
    // the frame's
    // graphics lists wait on the GPU for the gate word, which a write-back
    // job stores, and nothing on the title's CPU waits for that job before
    // the present of the same frame is posted. So only time orders the
    // gate's store before the present; on the console the present simply
    // runs once the queue has passed the gate. Serving that faithfully
    // means a present held in the queue behind the wait and made by another
    // thread once the queue reaches it. The layer instead runs, at the
    // present, everything a queue still holds, the wait passed unmet. A
    // run's log shows when it happens: "a wait for a memory value was not
    // met at a present" (each wait passed so, the first 16) and "a queue
    // still held a submission at a present" (once).
    release_held(true, Releaser::Present);
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    let total_draws = crate::draw::drawn();
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, total_draws),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        tracing::debug!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "present: draws and dispatches since the last line, and those run on the host"
        );
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::debug!(hits, misses, "shaders: from the cache and translated so far");
        }
    }
    let world = crate::draw::presented(total_draws);
    crate::capture::frame_drew(frame, world);
    #[cfg(feature = "diagnostics")]
    if crate::capture::listed(frame) {
        crate::capture::dump_targets(frame);
    }
    if planes > 0 && !plane_parameters.is_null() {
        // SAFETY: the title passes `planes` plane descriptions.
        let all = unsafe { std::slice::from_raw_parts(plane_parameters, planes as usize) };
        // Under HDR10 with two planes (Series S), `frame_end` passes the sRGB HUD
        // plane first and the HDR10 scene plane (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 = 12)
        // second. The HDR10 scene is the base and the HUD blends over it.
        const HDR10_COLOUR_SPACE: u32 = 12;
        let base = all
            .iter()
            .position(|p| p.colour_space == HDR10_COLOUR_SPACE && p.count > 0 && !p.resources.is_null())
            .unwrap_or(0);
        if let Some(plane) = all.get(base)
            && plane.count > 0
            && !plane.resources.is_null()
            // SAFETY: the plane lists `count` resources.
            && let resource = unsafe { *plane.resources }
            && let Some((texture, _)) = crate::resource::host_side(resource)
            && let Some(host) = crate::host::host()
        {
            #[cfg(feature = "diagnostics")]
            if crate::capture::listed(frame) {
                tracing::debug!(frame, resource = ?resource, layouts = ?texture.layouts(), "present: a captured frame's picture");
            }
            // The remaining planes, laid over the base plane in order.
            let over: Vec<_> = all
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != base)
                // SAFETY: each plane lists `count` resources.
                .filter_map(|(_, plane)| unsafe {
                    (plane.count > 0 && !plane.resources.is_null())
                        .then(|| crate::resource::host_copy(*plane.resources))
                        .flatten()
                })
                .collect();
            let reflex = crate::reflex::present_begin();
            let shown = host.present(&texture, &over, frame);
            crate::reflex::present_end(reflex);
            // Register the title's base plane for subsequent draws and
            // retire any copy the presenters did not take this frame.
            if crate::hudless::wanted() {
                crate::hudless::presented(&texture.texture);
            }
            #[cfg(feature = "diagnostics")]
            blinks(frame, resource, shown, total_draws);
            #[cfg(not(feature = "diagnostics"))]
            let _ = shown;
        }
    }
    // Diagnostics: the pass recorder's frame, triggers and saves.
    #[cfg(feature = "diagnostics")]
    crate::passrec::presented(frame);
    if let Some(hook) = ON_PRESENT.get() {
        hook();
    }
    // The profiler's frame: from present to present.
    larp_tracy::frame_mark();
    S_OK
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(feature = "diagnostics")]
fn blinks(frame: u64, resource: This, shown: Option<bool>, drawn: u64) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::debug!(
            frame,
            resource = ?resource,
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "present: a black frame after a frame that was not"
        );
        for d in draws {
            tracing::trace!("present: black frame {frame}, draw: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::debug!(frame, levels = ?crate::capture::recent_levels(), "present: levels six frames after the black frame");
    }
    *last = (black, drawn, last.2);
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 14] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    // 29 (0xe8) `CopyPageMappingsBatchX`: the title's streaming pager calls
    // it, and it does not run (`crate::pager`); a call is said by the
    // slot's report.
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

/// The table has the newer queues' length, 38 methods (to 0x128): a call of
/// one we do not have is answered and said, not a jump past the table.
const fn queue_table(newer: bool) -> [*const (); 38] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 38>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<38> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<38> = Table(queue_table(true));

#[cfg(test)]
mod tests {
    use super::*;

    fn watch_until_hit(
        flips_after: std::time::Duration,
        nap: std::time::Duration,
    ) -> (Watched, std::time::Duration, u32) {
        let start = std::time::Instant::now();
        let hits = std::cell::Cell::new(0u32);
        let watched = watch_stand(
            || start.elapsed() >= flips_after,
            || hits.get() == 0,
            || hits.set(hits.get() + 1),
            SPIN_BUDGET,
            nap,
            std::thread::sleep,
        );
        (watched, start.elapsed(), hits.get())
    }

    #[test]
    fn non_spinning_watch_checks_on_wake_and_sleeps_only_for_unmet_values() {
        let done = std::cell::Cell::new(false);
        let naps = std::cell::Cell::new(0);
        for expected in [0, 2] {
            done.set(false);
            naps.set(0);
            watch_stand(
                || naps.get() == expected,
                || !done.get(),
                || done.set(true),
                std::time::Duration::ZERO,
                VALUE_WATCH,
                |d| {
                    assert_eq!(d, VALUE_WATCH);
                    naps.set(naps.get() + 1);
                    assert!(naps.get() <= expected);
                },
            );
            assert_eq!(naps.get(), expected);
        }
    }

    #[test]
    fn fast_value_watch_sees_a_value_stored_within_the_spin_budget_without_sleeping() {
        let (watched, took, hits) =
            watch_until_hit(std::time::Duration::from_micros(30), std::time::Duration::from_millis(50));
        assert_eq!(hits, 1);
        assert!(took < std::time::Duration::from_millis(5), "took {took:?}");
        assert!(watched.spin_hits >= 1, "{watched:?}");
        assert_eq!(watched.sleep_hits, 0, "{watched:?}");
        assert!((20..5000).contains(&watched.wait_us), "{watched:?}");
    }

    #[test]
    fn fast_value_watch_falls_back_to_sleeping_once_the_spin_budget_is_spent() {
        let (watched, took, hits) = watch_until_hit(std::time::Duration::from_millis(3), VALUE_WATCH);
        assert_eq!(hits, 1);
        assert!(took >= std::time::Duration::from_millis(3), "took {took:?}");
        assert_eq!(watched.spin_hits, 0, "{watched:?}");
        assert_eq!(watched.sleep_hits, 1, "{watched:?}");
        assert!(watched.wait_us >= 2900, "{watched:?}");
    }

    #[test]
    fn fast_value_watch_naps_between_looks_that_stay_met() {
        let nap = std::time::Duration::from_millis(5);
        let start = std::time::Instant::now();
        let hits = std::cell::Cell::new(0u32);
        let watched =
            watch_stand(|| true, || hits.get() < 3, || hits.set(hits.get() + 1), SPIN_BUDGET, nap, std::thread::sleep);
        let took = start.elapsed();
        assert_eq!(hits.get(), 3);
        assert!(took >= nap * 2, "took {took:?}");
        assert_eq!(watched.spin_hits + watched.sleep_hits, 3, "{watched:?}");
    }

    #[test]
    fn fast_value_watch_stops_when_no_queue_stands() {
        let looks = std::cell::Cell::new(0u32);
        let watched = watch_stand(
            || {
                looks.set(looks.get() + 1);
                false
            },
            || looks.get() < 10,
            || unreachable!(),
            SPIN_BUDGET,
            VALUE_WATCH,
            std::thread::sleep,
        );
        assert_eq!(looks.get(), 10);
        assert_eq!(watched, Watched::default());
    }

    /// A held wait and a held signal keep a reference of their own to their
    /// fence (#3033): the title may release its last one first. Draining
    /// drops it; so does releasing the queue that still holds them.
    #[test]
    fn queued_wait_and_signal_retain_fence_until_drained_or_queue_released() {
        let _guard = QUEUE_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let make_fence = |initial: u64| -> This {
            let mut out: This = std::ptr::null();
            assert_eq!(
                crate::fence::create(std::ptr::null(), initial, 0, &crate::fence::FENCE_IIDS[0], &mut out),
                S_OK
            );
            out
        };
        let make_queue = || -> This {
            let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
            let mut q: This = std::ptr::null();
            assert_eq!(create(std::ptr::null(), &raw const desc, &QUEUE_IIDS[0], &mut q), S_OK);
            q
        };
        let release_com = |obj: This| -> u32 {
            // SAFETY: a live object of ours; slot 2 of its table is Release.
            let rel: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*(*obj).table().add(2)) };
            rel(obj)
        };
        let refs = |obj: This| -> u32 {
            object::add_ref(obj);
            release_com(obj)
        };

        let (q, gate, signalled) = (make_queue(), make_fence(0), make_fence(0));
        assert_eq!(refs(gate), 1);
        assert_eq!(wait(q, gate, 1), S_OK);
        assert_eq!(refs(gate), 2, "a held wait retains its fence");
        assert_eq!(signal(q, signalled, 3), S_OK);
        assert_eq!(refs(signalled), 2, "a held signal retains its fence");

        // The title lets its own reference go while the wait is held: the
        // fence lives until the wait is drained.
        assert_eq!(release_com(gate), 1);
        assert_eq!(crate::fence::value(gate), 0);

        crate::fence::set(gate, 1);
        release_held(false, Releaser::Fence);
        assert_eq!(crate::fence::value(signalled), 3);
        assert_eq!(refs(signalled), 1, "a drained signal drops its reference");
        assert!(lock(&queue(q).held).is_empty());
        assert_eq!(release_com(signalled), 0);
        assert_eq!(release_com(q), 0);

        // The inline submit-ahead variants must own both references until
        // the worker transfers them to the held queue, in FIFO order.
        let (q, gate, signalled) = (make_queue(), make_fence(0), make_fence(0));
        let wait_call = FenceCall::Wait(q as usize, crate::fence::FenceRef::retain(gate), 1);
        let signal_call = FenceCall::Signal(q as usize, crate::fence::FenceRef::retain(signalled), 7);
        assert_eq!(release_com(gate), 1);
        if crate::submitahead::on() {
            crate::submitahead::push_fence(wait_call);
            crate::submitahead::push_fence(signal_call);
            crate::submitahead::drain(crate::submitahead::Drain::Other);
        } else {
            wait_call.run();
            signal_call.run();
        }
        assert_eq!(crate::fence::value(signalled), 0);
        assert_eq!(refs(signalled), 2);
        crate::fence::set(gate, 1);
        release_held(false, Releaser::Fence);
        assert_eq!(crate::fence::value(signalled), 7);
        assert_eq!(release_com(signalled), 0);
        assert_eq!(release_com(q), 0);

        // A queue released with a wait still held drops the fence's reference.
        let (q, gate) = (make_queue(), make_fence(0));
        assert_eq!(wait(q, gate, 1), S_OK);
        assert_eq!(refs(gate), 2);
        assert_eq!(release_com(q), 0);
        assert_eq!(refs(gate), 1, "releasing the queue drops held fence references");
        assert_eq!(release_com(gate), 0);
    }

    #[test]
    fn held_send_allows_appends_without_exposing_an_empty_queue_or_reordering() {
        for earlier in [false, true] {
            let gate = std::sync::Mutex::new(VecDeque::new());
            let mut held = lock(&gate);
            if earlier {
                held.push_back(Held::Run(Vec::new(), Vec::new(), [1, 0]));
            }
            let mut held = while_sending(&gate, held, || {
                let mut producer = gate.try_lock().expect("a submission must not block producers");
                assert!(matches!(producer.front(), Some(Held::Sending)));
                producer.push_back(Held::Run(Vec::new(), Vec::new(), [2, 0]));
            });
            if earlier {
                assert!(matches!(held.pop_front(), Some(Held::Run(_, _, [1, 0]))));
            }
            assert!(matches!(held.pop_front(), Some(Held::Run(_, _, [2, 0]))));
            assert!(held.is_empty());
        }
    }

    #[test]
    fn joinable_takes_runs_past_waits_met_in_memory_only() {
        use Look::*;
        let run = |lists| Run { lists, clear: true };
        // Straight behind, and past met waits.
        assert_eq!(joinable([run(3)].into_iter(), 2, 256), Some(0));
        assert_eq!(joinable([Met, Met, run(3), Unmet].into_iter(), 2, 256), Some(2));
        // An unmet wait, a fence wait or a signal is an order point.
        assert_eq!(joinable([Met, Unmet, run(3)].into_iter(), 2, 256), None);
        assert_eq!(joinable([Other, run(3)].into_iter(), 2, 256), None);
        assert_eq!(joinable([Met, Other, run(3)].into_iter(), 2, 256), None);
        // A run behind a mark of a host queue keeps its own submission.
        assert_eq!(joinable([Met, Run { lists: 1, clear: false }].into_iter(), 2, 256), None);
        // Nothing behind, or only waits.
        assert_eq!(joinable([].into_iter(), 2, 256), None);
        assert_eq!(joinable([Met, Met].into_iter(), 2, 256), None);
        // The cap on list places.
        assert_eq!(joinable([run(4)].into_iter(), 4, 8), Some(0));
        assert_eq!(joinable([run(5)].into_iter(), 4, 8), None);
    }

    #[test]
    fn joinable_reads_memory_only_up_to_the_run_it_finds() {
        let looked = std::cell::Cell::new(0);
        let behind = [Look::Met, Look::Run { lists: 1, clear: true }, Look::Met, Look::Unmet]
            .into_iter()
            .inspect(|_| looked.set(looked.get() + 1));
        assert_eq!(joinable(behind, 1, 256), Some(1));
        assert_eq!(looked.get(), 2);
    }

    #[test]
    fn join_moves_the_later_runs_places_past_the_earlier_lists() {
        // A run whose order repeats a list and puts a prepass first.
        let (mut lists, mut order) = (vec!['a', 'b'], vec![1, 0, 1]);
        join(&mut lists, &mut order, vec!['c', 'd', 'e'], vec![2, 0, 1]);
        assert_eq!(lists, ['a', 'b', 'c', 'd', 'e']);
        assert_eq!(order, [1, 0, 1, 4, 2, 3]);
        assert_eq!(order.iter().map(|&i| lists[i]).collect::<String>(), "babecd");
        let (mut lists, mut order) = (Vec::<u8>::new(), Vec::new());
        join(&mut lists, &mut order, vec![7], vec![0]);
        assert_eq!((lists, order), (vec![7], vec![0]));
    }

    #[test]
    fn producers_keep_the_newest_signal_per_fence_and_drop_the_oldest_fence() {
        let mut p = Vec::new();
        note_in(&mut p, 10, 0, 2);
        note_in(&mut p, 20, 1, 2);
        note_in(&mut p, 10, 1, 2);
        assert_eq!(p, [(20, 1), (10, 1)]);
        note_in(&mut p, 30, 0, 2);
        assert_eq!(p, [(10, 1), (30, 0)]);
        note_in(&mut p, 30, 1, 2);
        assert_eq!(p, [(10, 1), (30, 1)]);
    }

    /// A title fence wait a queue stands at is timed when it passes, and
    /// filed by the host queue of the title queue that signalled the fence.
    #[test]
    fn fence_waits_stood_at_are_counted_by_the_signalling_host_queue() {
        use crate::queues::{COMPUTE, GRAPHICS};
        let _guard = QUEUE_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let make_fence = || -> This {
            let mut out: This = std::ptr::null();
            assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut out), S_OK);
            out
        };
        let make_queue = |kind: u32| -> This {
            let desc = QueueDesc { kind, priority: 0, flags: 0, nodes: 0 };
            let mut q: This = std::ptr::null();
            assert_eq!(create(std::ptr::null(), &raw const desc, &QUEUE_IIDS[0], &mut q), S_OK);
            q
        };
        let release_com = |obj: This| -> u32 {
            // SAFETY: a live object of ours; slot 2 of its table is Release.
            let rel: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*(*obj).table().add(2)) };
            rel(obj)
        };
        let count = |at: usize| TELEMETRY[GRAPHICS][at].load(Ordering::Relaxed);
        let consumer = make_queue(0);
        assert_eq!(crate::queues::for_kind(0), GRAPHICS);
        let compute_producer = crate::queues::for_kind(2);

        // A wait for a fence already there does not stand.
        let (ready, compute, graphics) = (make_fence(), make_fence(), make_fence());
        crate::fence::set(ready, 1);
        let stood = count(T_FENCE_STOOD);
        assert_eq!(wait(consumer, ready, 1), S_OK);
        assert!(lock(&queue(consumer).held).is_empty());
        assert_eq!(count(T_FENCE_STOOD), stood);

        // Signalled from a title compute queue.
        let producer = make_queue(2);
        let (stood, same, other) = (count(T_FENCE_STOOD), count(T_FENCE_SAME), count(T_FENCE_OTHER));
        assert_eq!(wait(consumer, compute, 1), S_OK);
        assert_eq!(lock(&queue(consumer).held).len(), 1);
        assert_eq!(signal(producer, compute, 1), S_OK);
        assert!(lock(&queue(consumer).held).is_empty());
        assert_eq!(count(T_FENCE_STOOD), stood + 1);
        if compute_producer == COMPUTE {
            assert_eq!((count(T_FENCE_SAME), count(T_FENCE_OTHER)), (same, other + 1));
        } else {
            // `LARP_ONE_QUEUE=1`: both on the graphics host queue.
            assert_eq!((count(T_FENCE_SAME), count(T_FENCE_OTHER)), (same + 1, other));
        }
        assert_eq!(release_com(producer), 0);

        // Signalled from a title graphics queue.
        let producer = make_queue(0);
        let (stood, same) = (count(T_FENCE_STOOD), count(T_FENCE_SAME));
        assert_eq!(wait(consumer, graphics, 1), S_OK);
        assert_eq!(signal(producer, graphics, 1), S_OK);
        assert!(lock(&queue(consumer).held).is_empty());
        assert_eq!((count(T_FENCE_STOOD), count(T_FENCE_SAME)), (stood + 1, same + 1));
        assert_eq!(producer_of(graphics), Some(GRAPHICS));
        assert_eq!(release_com(producer), 0);

        assert_eq!(release_com(consumer), 0);
        for fence in [ready, compute, graphics] {
            assert_eq!(release_com(fence), 0);
        }
    }

    fn producer_of(fence: This) -> Option<usize> {
        producer(fence as usize)
    }
}
