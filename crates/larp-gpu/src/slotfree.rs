//! The title's view slots go back to its pool only when no list in flight
//! can name them, and their host slots keep what they showed until then.
//!
//! The title gives a view slot back with `desc_view_pool_free`, a lock-free
//! push onto a list that is last in, first out, with no frame count and no
//! fence: the slot freed last is the next one handed out.
//! Two of its paths free a slot
//! while frames in flight still pick it by the index in their data (a
//! material's parameter change, the mip record's release): lists recorded
//! before the free, and for the mip record's release lists of the frame
//! being recorded at the free, recorded after it, carry the index (the same
//! section). On the console that shows nothing: at most one frame is in
//! flight, and a slot handed out again names nothing until its texture's
//! reads are complete, then complete memory. Here the slot's next view is of
//! a host texture whose bytes are copied in at the next submission, and a
//! list sent before reads the texture's piece of the heap as it was left.
//!
//! So the push waits: [`defer`] (from the detour of `desc_view_pool_free`,
//! on the title's thread) queues the slot, and it is pushed ([`send`], and
//! at each later free, via the return worker) when [`FRAMES`] frames have begun since and every
//! submission started by then has finished ([`wait_frames`]: one more than
//! the swap chain's buffers, at least four). The frames counted are the
//! title's submit thread's (`crate::frame::current`: the frame-begin items it
//! has processed), not its render thread's, and a frame's lists are all
//! submitted once the submit thread begins the next frame. While the render
//! thread records frame M, the last frame whose lists can name the slot is
//! M, and the count is M-2 at least: the render thread waits for the present
//! before the last, no more.
//! Once it has recorded M, that last frame is M+1, which the update thread
//! builds then and whose draw data may name the slot, and the count is M-1
//! at least. Either way the count rises by three before every such list is
//! submitted. Until the
//! push no view can be written in the slot: the pool does not have it. The
//! layer's own state is as before: the detour tells it at the title's call
//! that the slot is freed (`crate::descriptor` `view_slot_freeing`,
//! `view_slot_freed`), and its record reads as no view from then
//! ([`defer`] clears the word the push will overwrite with the list's link;
//! no title code reads a freed slot's record).
//!
//! The same wait keeps the host slot: a slot freed while it showed a texture
//! of `crate::texevents`' registry keeps showing it while the slot waits here
//! (`crate::texevents::freed_held`), for the lists above, which may run up to
//! the push. Just before the push [`send`] ends that hold, and the host slot
//! is made from its record, null (`crate::texevents::slot_returning`): after
//! the push the pool may give the slot to a view on any thread at once, and
//! that view's making must find the hold over. So no record is ever written
//! in a slot whose hold stands, and one clock, this module's, ends both.
//!
//! The stamp is two-phase (W5A). [`defer`] runs on any title thread while
//! up to 64 submissions may still sit in `crate::submitahead`'s line, not yet
//! counted by `crate::host::started`: a stamp taken there named a submission
//! older than the lists that still pick the slot, and on a quick card
//! (`finished == started`) the slot was stamped and pushed in the same call,
//! its host slot made null and the pool's LIFO handing it to another texture
//! before the queued lists ran (walls, doors and decals flashing black or
//! showing another texture for a frame or two). So [`defer`] never stamps; it
//! only pushes what is already stamped and finished. [`send`] (from
//! `Host::submit`) stamps, and only when no submission queued ahead can still
//! be uncounted ([`may_stamp`]), with the submission after the last started
//! (`started + 1`, the one being submitted): a slot is never stamped and
//! pushed in one call.
//!
//! The pool has no count of its own and `desc_view_pool_alloc` returns 0
//! from an empty list, untested by its callers. More than [`LIMIT`] slots
//! waiting is taken as a fault of this module's: the oldest are pushed
//! early, their holds ended first all the same, counted and said once.
//!
//! The host slots of a frame reset's frees do not wait as long ([`let_go`]):
//! they hold the old render-size targets, and the title makes the new ones
//! within a frame. The slots themselves go back on the clock above.
//!
//! What the push calls is the title's function as it was, which is a
//! compare-and-exchange loop on the pool's globals and may run on any
//! thread. A dedicated return thread drains finished batches so that
//! registry callbacks and pool pushes need no time on the submit worker.
//! Limit enforcement and worker startup failure retain synchronous returns.

use smallvec::SmallVec;
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock, mpsc};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::time::{Duration, Instant};

/// Frames the submit thread must have begun since a free before its stamp
/// is taken (module comment) at the least: the count assumed double
/// buffering; [`wait_frames`] raises it with the swap chain's buffers.
const FRAMES: u64 = 3;

/// The swap chain's buffers, as `crate::host`'s private `buffers` reckons
/// them: Streamline's count while it owns the swap chain (and XeFG does not),
/// else `LARP_SWAP_BUFFERS` (2 to 4, 3 when unset or unreadable).
pub(crate) fn swap_buffers() -> u64 {
    if !crate::xefg::on() && crate::streamline::owns_swap_chain() {
        u64::from(crate::streamline::buffers())
    } else {
        static COUNT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *COUNT.get_or_init(|| plain_swap_buffers(std::env::var("LARP_SWAP_BUFFERS").ok().as_deref()))
    }
}

fn plain_swap_buffers(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<i64>().ok()).unwrap_or(3).clamp(2, 4) as u64
}

/// Frames a freed slot waits before its stamp for `buffers` swap-chain
/// buffers: one more than the buffers, never under [`FRAMES`] + 1 (four
/// under double or triple buffering, five under four buffers).
const fn frames_for(buffers: u64) -> u64 {
    (if buffers > FRAMES { buffers } else { FRAMES }) + 1
}

/// Frames a freed slot waits before its stamp ([`frames_for`] the swap
/// chain's buffers).
fn wait_frames() -> u64 {
    frames_for(swap_buffers())
}

/// The name `crate::submitahead` gives its worker thread.
const SUBMIT_AHEAD_THREAD: &str = "larp-submit-ahead";

/// Whether a stamp taken now can name every submission that may still pick
/// a freed slot: nothing is queued on `crate::submitahead`'s line ahead of
/// the caller. On the worker itself the call it is running counts as queued
/// (`busy` until it returns), yet every call queued before it has run (the
/// line is FIFO): there a stamp is safe, and refusing it would stamp nothing
/// while submit-ahead is on (the default), filling the queue to [`LIMIT`]
/// and pushing slots early. Also used by `crate::texevents`' linger.
pub(crate) fn may_stamp() -> bool {
    stamp_allowed(crate::submitahead::busy(), on_submit_worker)
}

fn on_submit_worker() -> bool {
    std::thread::current().name() == Some(SUBMIT_AHEAD_THREAD)
}

/// [`may_stamp`] for `busy` (`crate::submitahead::busy`); `on_worker` is
/// asked only when busy.
fn stamp_allowed(busy: bool, on_worker: impl FnOnce() -> bool) -> bool {
    !busy || on_worker()
}

/// Slots waiting at most. The pool holds 327,680; a driven run frees up to
/// some 2,800 a frame.
const LIMIT: usize = 65_536;

// A frame's frees share both gates. The consumer detaches whole
// batches before running any callbacks. Bound growth per batch.
const BATCH: usize = 2048;

struct Batch {
    slots: VecDeque<u64>,
    frame: u64,
    stamp: u64,
}

type Ready = SmallVec<[VecDeque<u64>; 2]>;

struct Queue {
    entries: VecDeque<Batch>,
    len: usize,
    // Number of stamped batches at the front.
    stamped: usize,
}

impl Queue {
    const fn new() -> Self {
        Self { entries: VecDeque::new(), len: 0, stamped: 0 }
    }

    fn push(&mut self, slot: u64, frame: u64) {
        if let Some(last) = self.entries.back_mut()
            && last.frame == frame && last.stamp == 0 && last.slots.len() < BATCH
        {
            last.slots.push_back(slot);
        } else {
            let mut slots = VecDeque::with_capacity(1024);
            slots.push_back(slot);
            self.entries.push_back(Batch { slots, frame, stamp: 0 });
        }
        self.len += 1;
    }

    fn stamp(&mut self, frame: u64, started: u64, wait: u64) {
        while let Some(batch) = self.entries.get_mut(self.stamped) {
            if frame < batch.frame.saturating_add(wait) {
                break;
            }
            batch.stamp = started.saturating_add(1);
            self.stamped += 1;
        }
    }

    fn drain(&mut self, frame: u64, finished: u64) -> (Ready, u64, u64) {
        let mut ready = Ready::new();
        let mut early = 0;
        let mut waited_frames = 0;
        while let Some(batch) = self.entries.front_mut() {
            let mut n = batch.slots.len();
            if batch.stamp == 0 || finished < batch.stamp {
                if self.len <= LIMIT {
                    break;
                }
                // Only forced returns split a batch. Evict exactly the excess.
                n = n.min(self.len - LIMIT);
                early += n as u64;
            }
            self.len -= n;
            waited_frames += frame.saturating_sub(batch.frame) * n as u64;
            if n < batch.slots.len() {
                ready.push(batch.slots.drain(..n).collect());
                break;
            }
            self.stamped -= usize::from(batch.stamp != 0);
            ready.push(self.entries.pop_front().unwrap().slots);
        }
        (ready, early, waited_frames)
    }
}

// Submit and title threads publish to the same FIFO. Only the worker
// normally touches the receiver and batch cursor. Keep a mutex for the
// synchronous emergency path so it always takes the oldest slots first.
enum Event {
    Free { slot: u64, frame: u64 },
    Stamp { frame: u64, started: u64, wait: u64 },
}

struct Returns {
    tx: mpsc::Sender<Event>,
    consumer: Mutex<(mpsc::Receiver<Event>, Queue)>,
    // Includes events not yet batched, excludes detached callbacks.
    waiting: AtomicUsize,
    // Zero means no stamped front or an already requested wake.
    fence: AtomicU64,
    stamped_frame: AtomicU64,
}

impl Returns {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            tx,
            consumer: Mutex::new((rx, Queue::new())),
            waiting: AtomicUsize::new(0),
            fence: AtomicU64::new(0),
            stamped_frame: AtomicU64::new(u64::MAX),
        }
    }

    fn push(&self, slot: u64, frame: u64) -> usize {
        // Count before publication: even a simultaneous drain can never
        // refund an uncharged slot. Recheck after send for racing producers.
        self.waiting.fetch_add(1, AcqRel);
        self.tx.send(Event::Free { slot, frame }).unwrap();
        self.waiting.load(Acquire)
    }

    fn stamp(&self, frame: u64, started: u64, wait: u64) {
        self.tx.send(Event::Stamp { frame, started, wait }).unwrap();
        self.stamped_frame.store(frame, Release);
    }

    fn due(&self, finished: impl FnOnce() -> u64) -> bool {
        let fence = self.fence.load(Acquire);
        fence != 0 && finished() >= fence
            && self.fence.compare_exchange(fence, 0, AcqRel, Acquire).is_ok()
    }

    fn detach(&self, frame: u64, finished: impl FnOnce() -> u64) -> (Ready, u64, u64) {
        let mut guard = self.consumer.lock().unwrap_or_else(|e| e.into_inner());
        let (rx, queue) = &mut *guard;
        for event in rx.try_iter() {
            match event {
                Event::Free { slot, frame } => queue.push(slot, frame),
                Event::Stamp { frame, started, wait } => queue.stamp(frame, started, wait),
            }
        }
        // Publish the next fence before testing completion. A producer
        // observing completion during this drain can schedule another pass.
        let front = queue.entries.front().map_or(0, |b| b.stamp);
        self.fence.store(front, Release);
        let before = queue.len;
        let out = queue.drain(frame, finished());
        if before != queue.len {
            self.waiting.fetch_sub(before - queue.len, AcqRel);
            self.fence.store(queue.entries.front().map_or(0, |b| b.stamp), Release);
        }
        out
    }
}

fn returns() -> &'static Returns {
    static RETURNS: OnceLock<Returns> = OnceLock::new();
    RETURNS.get_or_init(Returns::new)
}

// One pending notification suffices even if callbacks are still running.
static RETURNER: OnceLock<Option<mpsc::SyncSender<()>>> = OnceLock::new();

/// `desc_view_pool_free` as it was (`apps/larp` `hooks`), as an address;
/// 0 until the detour is placed.
static PUSH: AtomicUsize = AtomicUsize::new(0);

const DEFERRED: usize = 0;
const PUSHED: usize = 1;
const EARLY: usize = 2;
const WAITED_FRAMES: usize = 3;
/// Host slots made null while their slot waits here: of texture and other
/// views (must be 0: `crate::texevents::freed_held` keeps a registry
/// texture's), of buffer views (the draws' pass over the buffer views picked
/// by index, `crate::draw`, looks at a freed one again and makes it null).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const NULLED_WAITING: usize = 4;
const COUNTS: usize = 6;
static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static MOST: AtomicU64 = AtomicU64::new(0);
static EARLY_SAID: AtomicU64 = AtomicU64::new(0);
/// Adapted from lemonteaau's iceboerg00/larp-amd#209 via vodka-rdna
/// 1d86ea3. A Radeon draw can still read the descriptor and its stride
/// after the title has cleared the record. Keep a separate index because
/// registration must precede that clear, before the slot enters the FIFO.
// At 32-byte strides the pool normally spans one or two 16 MiB
// regions. Preserve the low five bits in the key so differently aligned
// addresses never alias. Readers never wait for region initialization.
const REGION_BITS: usize = 1 << 19;
const INDEX_MASK: u64 = (REGION_BITS as u64 - 1) << 5;

struct Region {
    key: u64,
    bits: Box<[AtomicU64]>,
    next: OnceLock<Box<Region>>,
}

#[derive(Default)]
struct Holds {
    first: OnceLock<Box<Region>>,
}

impl Holds {
    fn bit(&self, slot: u64, create: bool) -> Option<(&AtomicU64, u64)> {
        let key = slot & !INDEX_MASK;
        let index = ((slot & INDEX_MASK) >> 5) as usize;
        let mut link = &self.first;
        loop {
            let region = if create {
                link.get_or_init(|| Box::new(Region {
                    key,
                    bits: (0..REGION_BITS / 64).map(|_| AtomicU64::new(0)).collect(),
                    next: OnceLock::new(),
                }))
            } else {
                link.get()?
            };
            if region.key == key {
                return Some((&region.bits[index / 64], 1 << (index % 64)));
            }
            link = &region.next;
        }
    }

    fn register(&self, slot: u64) {
        let (word, mask) = self.bit(slot, true).unwrap();
        word.fetch_or(mask, Release);
    }

    fn contains(&self, slot: u64) -> bool {
        // A missing first region is already a fast negative. Read the
        // bitmap directly: it also covers holds before record clear and
        // detached batches. No shared counter for all producers to update.
        self.bit(slot, false).is_some_and(|(word, mask)| word.load(Acquire) & mask != 0)
    }

    fn release(&self, ready: impl IntoIterator<Item = u64>) {
        // Only bits 5..11 select a bit within one bitmap word. Preserve
        // the low alignment bits and the entire region key when grouping.
        const BIT_MASK: u64 = 63 << 5;
        let mut pending: Option<(u64, &AtomicU64, u64)> = None;
        for slot in ready {
            let key = slot & !BIT_MASK;
            if let Some((prev, _, bits)) = &mut pending && *prev == key {
                *bits |= 1 << ((slot & BIT_MASK) >> 5);
                continue;
            }
            if let Some((word, mask)) = self.bit(slot, false) {
                if let Some((_, prev, bits)) = pending {
                    prev.fetch_and(!bits, Release);
                }
                pending = Some((key, word, mask));
            }
        }
        if let Some((_, word, bits)) = pending {
            word.fetch_and(!bits, Release);
        }
    }

    #[cfg(test)]
    fn count(&self) -> usize {
        std::iter::successors(self.first.get(), |r| r.next.get())
            .flat_map(|r| r.bits.iter())
            .map(|word| word.load(Acquire).count_ones() as usize)
            .sum()
    }
}

static WAITING: Holds = Holds { first: OnceLock::new() };

fn track_holds() -> bool {
    cfg!(feature = "diagnostics") || larp_shader::emit::host_is_amd()
}

/// The title pool detour owns the eventual return of every freed slot.
pub(crate) fn active() -> bool {
    PUSH.load(Relaxed) != 0
}

/// Whether the slot at `slot` (its record's address) waits here for its push.
pub(crate) fn waits(slot: u64) -> bool {
    WAITING.contains(slot)
}

/// The detour is placed: `push` is `desc_view_pool_free` as it was.
pub fn placed(push: usize) {
    if push != 0 {
        RETURNER.get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel(1);
            let run = move || {
                while rx.recv().is_ok() {
                    drain();
                }
            };
            match std::thread::Builder::new().name("larp-slot-return".into()).spawn(run) {
                Ok(_) => Some(tx),
                Err(error) => {
                    tracing::warn!(%error, "slot returns will run synchronously");
                    None
                }
            }
        });
    }
    PUSH.store(push, Release);
}

fn schedule() {
    if let Some(Some(worker)) = RETURNER.get()
        && matches!(worker.try_send(()), Ok(()) | Err(mpsc::TrySendError::Full(())))
    {
        return;
    }
    drain();
}

fn drain() {
    let push = PUSH.load(Acquire);
    if push != 0 {
        let (ready, early, waited) = returns().detach(crate::frame::current(), crate::host::finished);
        finish_send(push, ready, early, waited);
    }
}

fn clear_record(slot: u64, holds: Option<&Holds>) {
    // Publish the hold before a reader can see the cleared record.
    if let Some(holds) = holds {
        holds.register(slot);
    }
    // A write of the record, counted as the layer's writes are
    // (`crate::descriptor::writing`).
    {
        let _writing = crate::descriptor::writing(slot);
        // SAFETY: the slot's record, which the title gave up with this call
        // and which no thread writes until the pool hands the slot out
        // again; the push writes this word.
        unsafe { (slot as *mut u32).write_unaligned(0) };
    }
}

/// The title freed the view slot at `slot` (its record's address), and the
/// layer has been told: the record reads as no view from here on, and the
/// slot goes back to the title's pool when no list in flight can name it
/// (module comment). Schedule a return if the fence has advanced.
pub fn defer(slot: u64) {
    clear_record(slot, track_holds().then_some(&WAITING));
    if cfg!(feature = "diagnostics") {
        FRAME[DEFERRED].fetch_add(1, Relaxed);
    }
    let queue = returns();
    let waiting = queue.push(slot, crate::frame::current());
    if cfg!(feature = "diagnostics") && waiting as u64 > MOST.load(Relaxed) {
        MOST.fetch_max(waiting as u64, Relaxed);
    }
    if waiting > LIMIT {
        drain();
    } else if queue.due(crate::host::finished) {
        schedule();
    }
}

/// Only the submit thread can authorize a stamp. Capture the gates here:
/// by the time the worker processes it several submissions may have run.
/// Further frees in this frame cannot qualify for this frame's stamp.
pub(crate) fn send() {
    if PUSH.load(Acquire) == 0 {
        return;
    }
    let queue = returns();
    if queue.waiting.load(Acquire) == 0 {
        return;
    }
    let frame = crate::frame::current();
    if frame != queue.stamped_frame.load(Acquire) && may_stamp() {
        queue.stamp(frame, crate::host::started(), wait_frames());
        schedule();
    } else if queue.due(crate::host::finished) {
        schedule();
    }
}

fn finish_send(push: usize, ready: Ready, early: u64, waited_frames: u64) {
    if waited_frames > 0 {
        FRAME[WAITED_FRAMES].fetch_add(waited_frames, Relaxed);
    }
    if early > 0 {
        FRAME[EARLY].fetch_add(early, Relaxed);
        if EARLY_SAID.swap(1, Relaxed) == 0 {
            tracing::warn!(
                "freed view slots: more than {LIMIT} wait to go back to the title's pool; the oldest go back before \
                 their lists have finished (said once; counted in the periodic line)"
            );
        }
    }
    if ready.is_empty() {
        return;
    }
    FRAME[PUSHED].fetch_add(ready.iter().map(|batch| batch.len() as u64).sum(), Relaxed);
    if track_holds() {
        WAITING.release(ready.iter().flatten().copied());
    }
    // SAFETY: `desc_view_pool_free(slot)` as it was, for a slot the title
    // freed and nothing has taken since; a compare-and-exchange loop on the
    // pool's list, on any thread.
    let push: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(push) };
    for slot in ready.into_iter().flatten() {
        // Before the push: once the pool has the slot, a view written there
        // on another thread is made at once and must find no hold.
        crate::texevents::slot_returning(slot);
        crate::descriptor::view_slot_returning(slot);
        push(slot);
    }
}

/// Diagnostics: the host slot of the title slot at `handle` was made null;
/// `buffer`: it held a buffer view. Counted if the slot waits here; of
/// texture and other views, counted by `what` it showed (the texture's
/// description) for the periodic line, and the first [`SAID`] since the
/// start or the title's last frame reset ([`frame_reset`]) said with `how`
/// (who made it null). What it showed, if it was so counted.
#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
pub(crate) fn nulled(handle: u64, buffer: bool, what: impl FnOnce() -> String, how: impl FnOnce() -> String) -> Option<String> {
    #[cfg(feature = "diagnostics")]
    if PUSH.load(Relaxed) != 0 && waits(handle) {
        FRAME[NULLED_WAITING + usize::from(buffer)].fetch_add(1, Relaxed);
        if !buffer {
            let what = what();
            if NULLED_SAID.fetch_add(1, Relaxed) < SAID {
                tracing::trace!(
                    "freed view slots: the host slot of {handle:#x} made null while the slot is held back: it showed \
                     {what}; {} (frame {})",
                    how(),
                    crate::frame::current()
                );
            }
            *NULLED_BY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).entry(what.clone()).or_insert(0) += 1;
            return Some(what);
        }
    }
    None
}

/// The title's frame reset begins (`crate::dlss::resetting`): diagnostics
/// builds say the next [`SAID`] nulls of [`nulled`] again, those of what the
/// reset releases. What the views it released showed is let go of
/// ([`let_go`]) unless `LARP_RESET_LET_GO=0`.
pub(crate) fn frame_reset() {
    #[cfg(feature = "diagnostics")]
    {
        NULLED_SAID.store(0, Relaxed);
        tracing::debug!("freed view slots: the title's frame reset begins (frame {})", crate::frame::current());
    }
    if crate::optimization("LARP_RESET_LET_GO") {
        let_go();
    }
}

/// The longest [`let_go`] waits for what was sent last.
const IDLE_WAIT: Duration = Duration::from_millis(250);

/// The title has waited for all its frames and released its whole pool of
/// render-size targets just before this, and makes the new ones within the
/// next frame. The host slots of the freed views would hold the old ones
/// [`wait_frames`] frames longer, both sets on the card at once: the one
/// change measured with neural rendering on, at 3840x2160, went 905 MB past
/// the card's budget, and a target took up to 114 ms to make. No list is left
/// that could read such a slot, so all of them let go here. Their slots go
/// back to the title's pool no sooner than before, so no new view meets this.
/// Should something still run after [`IDLE_WAIT`], all stays as it was.
fn let_go() {
    let began = Instant::now();
    if !idle_within(IDLE_WAIT, || {
        !crate::submitahead::busy() && crate::host::finished() >= crate::host::started()
    }) {
        tracing::info!("frame reset: the card is not done; the old targets go as their view slots return");
        return;
    }
    let waited = began.elapsed();
    let before = card_mb();
    let slots = crate::descriptor::let_go_of_ended();
    if slots != 0 {
        // The reaper drops what they held, in the order given, so this one
        // goes once all of it has.
        crate::renderopt::hand_over(vec![(LetGo { slots, before, waited, began }, 0)]);
    }
}

fn card_mb() -> u64 {
    crate::cardmem::fresh_figures().map_or(0, |f| f.used >> 20)
}

/// Says, as it is dropped behind the old targets, how much they gave back.
struct LetGo {
    slots: u32,
    before: u64,
    waited: Duration,
    began: Instant,
}

impl Drop for LetGo {
    fn drop(&mut self) {
        let after = card_mb();
        tracing::info!(
            slots = self.slots,
            freed_mb = self.before.saturating_sub(after),
            card_mb = after,
            waited_ms = format_args!("{:.1}", self.waited.as_secs_f64() * 1e3),
            ms = format_args!("{:.1}", self.began.elapsed().as_secs_f64() * 1e3),
            "frame reset: the old targets are let go of before the new ones are made (LARP_RESET_LET_GO)"
        );
    }
}

/// Whether `idle` holds within `most`, asked every millisecond.
fn idle_within(most: Duration, mut idle: impl FnMut() -> bool) -> bool {
    let began = Instant::now();
    while !idle() {
        if began.elapsed() >= most {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// The nulls [`nulled`] says at most, from the start and from each frame
/// reset.
#[cfg(feature = "diagnostics")]
const SAID: u64 = 200;
#[cfg(feature = "diagnostics")]
static NULLED_SAID: AtomicU64 = AtomicU64::new(0);
/// Since the last line: the nulls [`nulled`] counted of texture and other
/// views, by what the slot showed.
#[cfg(feature = "diagnostics")]
static NULLED_BY: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);

/// The periodic line (diagnostics builds): per frame, the frees held back
/// and the slots pushed, how long they waited, those pushed early for the
/// limit (must be 0), and the host slots made null while they waited
/// ([`nulled`]), then those of texture and other views by what they showed.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64);
        let waiting = returns().waiting.load(Acquire);
        if c[DEFERRED] > 0.0 || waiting > 0 {
            tracing::debug!(
                "freed view slots per frame: {:.1} held back from the title's pool, {:.1} given back (after {:.1} frames \
                 on average), {:.2} given back early for the limit of {LIMIT} waiting (expected 0); host slots made \
                 null while their slot was held back: of texture and other views {:.2} (expected 0), of buffer views \
                 {:.2}; now {waiting} wait, the most since the start {}",
                c[DEFERRED] / frames,
                c[PUSHED] / frames,
                if c[PUSHED] > 0.0 { c[WAITED_FRAMES] / c[PUSHED] } else { 0.0 },
                c[EARLY] / frames,
                c[NULLED_WAITING] / frames,
                c[NULLED_WAITING + 1] / frames,
                MOST.load(Relaxed),
            );
        }
        let by = NULLED_BY.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        if !by.is_empty() {
            let mut by: Vec<(String, u64)> = by.into_iter().collect();
            by.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let kinds = by.len();
            let most: Vec<String> = by.iter().take(16).map(|(what, n)| format!("{n} of {what}")).collect();
            tracing::debug!(
                "freed view slots: host slots of texture and other views made null while held back since the last \
                 line, by what they showed ({kinds} kinds, the 16 most): {}",
                most.join("; ")
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Waiting {
        slot: u64,
        frame: u64,
        stamp: u64,
    }

    impl Queue {
        fn drain_ready(&mut self, frame: u64, started: u64, finished: u64, can_stamp: bool, wait: u64)
            -> (Ready, u64, u64)
        {
            if can_stamp {
                self.stamp(frame, started, wait);
            }
            self.drain(frame, finished)
        }

        fn take_ready(&mut self, frame: u64, started: u64, finished: u64, can_stamp: bool, wait: u64)
            -> (Vec<u64>, u64, u64)
        {
            let (ready, early, waited) = self.drain_ready(frame, started, finished, can_stamp, wait);
            (ready.into_iter().flatten().collect(), early, waited)
        }
    }

    /// The wait under triple buffering.
    const W: u64 = frames_for(3);

    #[test]
    fn worker_wake_covers_multiple_batches_and_never_stamps_new_frees() {
        let q = Returns::new();
        for slot in 1..=3_000 {
            q.push(slot, 1);
        }
        assert!(!q.due(|| unreachable!()));
        q.stamp(1 + W, 100, W);
        assert!(q.detach(1 + W, || 100).0.is_empty());
        assert!(!q.due(|| 100));
        assert!(q.due(|| 101));
        q.push(3_001, 1 + W);
        assert!(!q.due(|| 101), "a wake is already pending");
        let (ready, early, waited) = q.detach(1 + W, || 101);
        assert_eq!((early, waited), (0, 3_000 * W));
        assert!(ready.into_iter().flatten().eq(1..=3_000));
        assert_eq!(q.waiting.load(Acquire), 1);
        assert!(q.detach(10, || 200).0.is_empty());
    }

    #[test]
    fn pending_worker_does_not_disable_emergency_returns() {
        let q = Returns::new();
        for slot in 0..=LIMIT as u64 {
            q.push(slot, 1);
        }
        let (ready, early, _) = q.detach(1, || 0);
        assert!(ready.into_iter().flatten().eq([0]));
        assert_eq!(early, 1);
        assert_eq!(q.waiting.load(Acquire), LIMIT);
    }

    #[test]
    fn delayed_worker_obeys_each_stamp_in_fifo_order() {
        let q = Returns::new();
        q.push(1, 0);
        q.push(2, 1);
        q.stamp(W, 10, W);
        q.push(3, W);
        q.stamp(W + 1, 20, W);
        // The worker slept through two stamp events. Neither the later
        // frame nor its fence can change which frees the first one saw.
        assert!(q.detach(20, || 10).0.is_empty());
        assert!(q.detach(20, || 11).0.into_iter().flatten().eq([1]));
        assert!(!q.due(|| 20));
        assert!(q.due(|| 21));
        assert!(q.detach(20, || 21).0.into_iter().flatten().eq([2]));
        assert_eq!(q.waiting.load(Acquire), 1);
        q.stamp(20, 21, W);
        assert!(q.detach(20, || 21).0.is_empty());
        assert!(q.detach(20, || 22).0.into_iter().flatten().eq([3]));
    }

    #[test]
    fn producers_publish_while_consumer_is_busy_without_losing_or_reordering_frees() {
        let q = Returns::new();
        let held = q.consumer.lock().unwrap();
        std::thread::scope(|scope| {
            for producer in 0..6 {
                let q = &q;
                scope.spawn(move || {
                    for sequence in 0..1000 {
                        q.push(producer * 1000 + sequence, 10);
                    }
                });
            }
        });
        q.stamp(10 + W, 99, W);
        drop(held);
        let (ready, early, waited) = q.detach(10 + W, || 100);
        let mut next = [0; 6];
        for slot in ready.into_iter().flatten() {
            let index = (slot / 1000) as usize;
            assert_eq!(slot % 1000, next[index]);
            next[index] += 1;
        }
        assert_eq!(next, [1000; 6]);
        assert_eq!((early, waited), (0, 6000 * W));
        assert_eq!(q.waiting.load(Acquire), 0);
    }

    #[test]
    fn grouped_release_keeps_alignment_and_region_in_word_key() {
        let holds = Holds::default();
        let region = 1 << 24;
        for base in [0, 1, region] {
            holds.register(base);
            holds.register(base + 32);
        }
        holds.release([0, 33, region]);
        assert_eq!(holds.count(), 3);
        assert!(holds.contains(32) && holds.contains(1) && holds.contains(region + 32));
    }

    #[test]
    fn grouped_mask_clears_only_registered_bits_across_word_boundaries() {
        let holds = Holds::default();
        for i in 0..130 {
            holds.register(i * 32);
        }
        holds.release([0, 32, 32, 63 * 32, 64 * 32, 65 * 32, 129 * 32, 130 * 32, 0]);
        assert_eq!(holds.count(), 124);
        for i in 0..130 {
            assert_eq!(holds.contains(i * 32), ![0, 1, 63, 64, 65, 129].contains(&i));
        }
    }

    #[test]
    fn wait_frames_follow_the_swap_chain_buffers() {
        assert_eq!(frames_for(2), 4);
        assert_eq!(frames_for(3), 4, "triple buffering waits four frames");
        assert_eq!(frames_for(4), 5);
        assert_eq!(plain_swap_buffers(None), 3);
        assert_eq!(plain_swap_buffers(Some(" 4 ")), 4);
        assert_eq!(plain_swap_buffers(Some("9")), 4);
        assert_eq!(plain_swap_buffers(Some("1")), 2);
        assert_eq!(plain_swap_buffers(Some("x")), 3);
    }

    #[test]
    fn a_reset_waits_for_the_card_but_not_forever() {
        assert!(idle_within(Duration::ZERO, || true));
        let mut asked = 0;
        assert!(idle_within(Duration::from_secs(10), || {
            asked += 1;
            asked == 3
        }));
        assert_eq!(asked, 3);
        assert!(!idle_within(Duration::from_millis(3), || false));
    }

    #[test]
    fn stamps_wait_for_submissions_queued_ahead() {
        // Idle line: stamp. Busy line off the worker: no stamp (queued
        // submissions are not counted by `started` yet). On the worker: the
        // calls queued before the running one have all run.
        assert!(stamp_allowed(false, || panic!("not asked when idle")));
        assert!(!stamp_allowed(true, || false));
        assert!(stamp_allowed(true, || true));
        // A test thread is not the worker.
        assert!(!on_submit_worker());
        let named = std::thread::Builder::new().name(SUBMIT_AHEAD_THREAD.into()).spawn(on_submit_worker).unwrap();
        assert!(named.join().unwrap());
    }

    #[test]
    fn defer_never_stamps_and_a_stamp_never_frees_in_its_own_call() {
        let mut queue = Queue::new();
        queue.push(0x40, 1);
        // A quick card (`finished == started`), well past the wait: the
        // free-side call (`can_stamp == false`) neither stamps nor pushes.
        for _ in 0..3 {
            assert!(queue.take_ready(1 + 10 * W, 7, 7, false, W).0.is_empty());
            assert_eq!(queue.entries[0].stamp, 0);
            assert_eq!(queue.stamped, 0);
        }
        // Submit-ahead busy (`send` with `may_stamp() == false`): the same.
        assert!(queue.take_ready(1 + 10 * W, 8, 8, false, W).0.is_empty());
        // The submission's call stamps the one being submitted, past
        // everything finished, so not in that call...
        assert!(queue.take_ready(1 + 10 * W, 8, 8, true, W).0.is_empty());
        assert_eq!(queue.entries[0].stamp, 9);
        // ...nor by a free while 9 runs...
        assert!(queue.take_ready(1 + 10 * W, 9, 8, false, W).0.is_empty());
        // ...but by a free (or a submission) once it has finished.
        assert_eq!(queue.take_ready(1 + 10 * W, 9, 9, false, W).0, [0x40]);
        assert!(queue.entries.is_empty());
        assert_eq!(queue.stamped, 0);
    }

    #[test]
    fn triple_buffering_holds_slots_for_four_frames() {
        let mut queue = Queue::new();
        queue.push(0x80, 10);
        for frame in 10..10 + W {
            assert!(queue.take_ready(frame, 100, 100, true, W).0.is_empty());
            assert_eq!(queue.entries[0].stamp, 0, "frame {frame}: stamped before {W} frames");
        }
        assert!(queue.take_ready(10 + W, 100, 100, true, W).0.is_empty());
        assert_eq!(queue.entries[0].stamp, 101);
        assert_eq!(queue.take_ready(10 + W, 101, 101, true, W).0, [0x80]);
    }

    #[test]
    fn cleared_record_stays_held_on_another_thread_until_the_return() {
        let holds = Holds::default();
        let mut words = [1_u32; 8];
        let slot = words.as_mut_ptr() as u64;
        let ready = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                ready.wait();
                assert_eq!(crate::descriptor::read_record::<3>(slot), [0, 1, 1]);
                assert!(holds.contains(slot));
            });
            clear_record(slot, Some(&holds));
            ready.wait();
        });
        holds.release([slot]);
        assert!(!holds.contains(slot));
        assert_eq!(words[0], 0);
    }

    #[test]
    fn forced_return_releases_only_the_oldest_held_slot() {
        let holds = Holds::default();
        let mut queue = Queue::new();
        for slot in 1..=LIMIT as u64 + 1 {
            queue.push(slot, 1);
        }
        holds.register(1);
        holds.register(2);
        let (ready, early, _) = queue.take_ready(1, 0, 0, true, W);
        assert_eq!(early, 1);
        assert_eq!(ready, [1]);
        holds.release(ready);
        assert!(!holds.contains(1));
        assert!(holds.contains(2));
    }

    #[test]
    fn held_views_survive_the_frame_and_submission_gates_until_reuse() {
        let holds = Holds::default();
        let mut queue = Queue::new();
        for (slot, frame) in [(32, 1), (64, 2)] {
            holds.register(slot);
            assert!(holds.contains(slot));
            queue.push(slot, frame);
        }
        // Frame 4 < 1 + W: no stamp, whatever has finished.
        assert!(queue.take_ready(W, 9, 9, true, W).0.is_empty());
        // Frame 5: 32 is stamped 11 (the submission after the last started),
        // past every finished one: not pushed in the call that stamps it.
        assert!(queue.take_ready(W + 1, 10, 10, true, W).0.is_empty());
        assert_eq!(queue.entries[0].stamp, 11);
        assert!(queue.take_ready(W + 1, 11, 10, true, W).0.is_empty());
        assert!(holds.contains(32));
        let ready = queue.take_ready(W + 1, 11, 11, true, W).0;
        assert_eq!(ready, [32]);
        holds.release(ready);
        assert!(!holds.contains(32));
        assert!(holds.contains(64));
        holds.register(32);
        // 64 stamped 12 at frame 6, pushed once 12 finishes.
        assert!(queue.take_ready(W + 2, 11, 11, true, W).0.is_empty());
        holds.release(queue.take_ready(W + 2, 12, 12, true, W).0);
        assert!(!holds.contains(64));
        assert!(holds.contains(32));
        holds.release([32]);
        assert!(!holds.contains(32));
    }

    #[test]
    fn concurrent_free_lookup_and_drain_share_bitmap_words() {
        let holds = Holds::default();
        let queue = Mutex::new(Queue::new());
        let slots = |lane: u64| (0..1_500_u64).map(move |i| 0x1000 + (3 * i + lane) * 32);
        for slot in slots(0) {
            holds.register(slot);
            queue.lock().unwrap().push(slot, 1);
        }
        assert!(queue.lock().unwrap().drain_ready(W + 1, 7, 7, true, W).0.is_empty());
        for slot in slots(1) {
            holds.register(slot);
        }
        let start = std::sync::Barrier::new(3);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                start.wait();
                for slot in slots(2) {
                    holds.register(slot);
                    queue.lock().unwrap().push(slot, W + 1);
                    assert!(holds.contains(slot));
                }
            });
            scope.spawn(|| {
                start.wait();
                for slot in slots(1) {
                    assert!(holds.contains(slot));
                    assert!(!holds.contains(slot + 1));
                }
            });
            start.wait();
            let (ready, early, waited) = queue.lock().unwrap().drain_ready(W + 1, 8, 8, true, W);
            assert_eq!((ready.len(), early, waited), (1, 0, 1_500 * W));
            assert!(ready[0].iter().copied().eq(slots(0)));
            assert!(ready[0].iter().all(|&slot| holds.contains(slot)));
            holds.release(ready.into_iter().flatten());
        });
        assert!(slots(0).all(|slot| !holds.contains(slot)));
        assert!(slots(1).chain(slots(2)).all(|slot| holds.contains(slot)));
        let mut queue = queue.into_inner().unwrap();
        assert_eq!(queue.len, 1_500);
        assert!(queue.drain_ready(2 * W + 1, 8, 8, true, W).0.is_empty());
        let ready = queue.drain_ready(2 * W + 1, 9, 9, false, W).0;
        assert!(ready.iter().flatten().copied().eq(slots(2)));
        holds.release(ready.into_iter().flatten());
        holds.release(slots(1));
        assert_eq!(holds.count(), 0);
    }

    #[test]
    fn concurrent_registration_distinguishes_regions_and_alignment() {
        let holds = Holds::default();
        let slots = [32, 33, 32 + (1 << 24), 32 + (1 << 40)];
        assert!(!holds.contains(32));
        assert!(holds.first.get().is_none());
        std::thread::scope(|scope| {
            for slot in &slots {
                scope.spawn(|| holds.register(*slot));
            }
        });
        for (i, slot) in slots.into_iter().enumerate() {
            assert!(holds.contains(slot));
            holds.release([slot]);
            assert!(slots[..=i].iter().all(|&s| !holds.contains(s)));
        }
        assert_eq!(holds.count(), 0);
    }

    fn ref_take_ready(
        q: &mut VecDeque<Waiting>,
        frame: u64,
        started: u64,
        finished: u64,
    ) -> (Vec<u64>, u64, u64) {
        if q.is_empty() {
            return (Vec::new(), 0, 0);
        }
        for w in q.iter_mut() {
            if w.stamp != 0 {
                continue;
            }
            if frame < w.frame.saturating_add(W) {
                break;
            }
            w.stamp = started + 1;
        }
        let mut ready = Vec::new();
        let mut early = 0u64;
        let mut waited_frames = 0u64;
        while let Some(w) = q.front() {
            let over = q.len() > LIMIT;
            if !over && (w.stamp == 0 || finished < w.stamp) {
                break;
            }
            early += u64::from(over && (w.stamp == 0 || finished < w.stamp));
            waited_frames += frame.saturating_sub(w.frame);
            ready.push(w.slot);
            q.pop_front();
        }
        (ready, early, waited_frames)
    }

    #[test]
    fn queue_stamp_cursor_matches_full_scan_and_limit_eviction() {
        let mut fast = Queue::new();
        let mut reference: VecDeque<Waiting> = VecDeque::new();
        let mut slot = 0x1000u64;
        let mut frame = 1u64;
        let mut started = 1u64;
        let mut finished = 0u64;

        let check_invariant = |q: &Queue, r: &VecDeque<Waiting>| {
            assert_eq!(q.len, r.len());
            assert!(q.stamped <= q.entries.len());
            let mut expected = r.iter();
            for (i, batch) in q.entries.iter().enumerate() {
                assert_eq!(batch.stamp != 0, i < q.stamped);
                for &slot in &batch.slots {
                    let b = expected.next().unwrap();
                    assert_eq!((slot, batch.frame, batch.stamp), (b.slot, b.frame, b.stamp));
                }
            }
            assert!(expected.next().is_none());
        };

        // Steady-state frames with staggered submissions & finishes.
        for step in 0..400u64 {
            if step % 20 == 0 {
                frame += 1;
            }
            if step % 7 == 0 {
                started += 1;
            }
            if step % 11 == 0 && finished < started {
                finished += 1;
            }
            for _ in 0..5 {
                slot += 0x20;
                fast.push(slot, frame);
                reference.push_back(Waiting { slot, frame, stamp: 0 });
                let got = fast.take_ready(frame, started, finished, true, W);
                let exp = ref_take_ready(&mut reference, frame, started, finished);
                assert_eq!(got, exp);
                check_invariant(&fast, &reference);
            }
        }

        // Drain everything.
        frame += W + 1;
        started += 1;
        // Stamped `started + 1` in this call: drained by the next one.
        let got = fast.take_ready(frame, started, finished, true, W);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        started += 1;
        finished = started;
        let got = fast.take_ready(frame, started, finished, true, W);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert!(fast.entries.is_empty());
        assert_eq!(fast.stamped, 0);

        // Exceed LIMIT while stamped == 0 (all unstamped -> early eviction must not underflow stamped).
        for _ in 0..=LIMIT + 10 {
            slot += 0x20;
            fast.push(slot, frame);
            reference.push_back(Waiting { slot, frame, stamp: 0 });
        }
        let got = fast.take_ready(frame, started, finished, true, W);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(got.1, 11);
        assert_eq!(fast.stamped, 0);
        check_invariant(&fast, &reference);

        // Exceed LIMIT with a mix of stamped (unfinished) and unstamped entries.
        frame += W;
        started += 10;
        let got = fast.take_ready(frame, started, finished, true, W);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(fast.stamped, fast.entries.len());
        let stamped_batches = fast.stamped;
        check_invariant(&fast, &reference);
        for _ in 0..5 {
            slot += 0x20;
            fast.push(slot, frame);
            reference.push_back(Waiting { slot, frame, stamp: 0 });
        }
        let got = fast.take_ready(frame, started, finished, true, W);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(got.1, 5);
        // Both the first and last stamped batches are partial after eviction.
        assert_eq!(fast.stamped, stamped_batches);
        check_invariant(&fast, &reference);
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_slotfree_batch() {
        use std::time::Instant;

        let queue = Returns::new();
        let holds = Holds::default();
        let mut samples = Vec::new();
        for frame in 1..=205 {
            let start = Instant::now();
            for i in 0..1_500 {
                let slot = ((frame % 8) * 1_500 + i) * 32;
                holds.register(slot);
                queue.push(slot, frame);
                std::hint::black_box(holds.contains(slot));
            }
            queue.stamp(frame, frame, W);
            let ready = queue.detach(frame, || frame).0;
            holds.release(ready.into_iter().flatten());
            if frame > 5 {
                samples.push(start.elapsed());
            }
        }
        samples.sort_unstable();
        eprintln!("1,500 registrations, lookups, enqueues and returns: median {:?}, p99 {:?}",
            samples[100], samples[197]);
    }
}
