//! `LARP_HEAP_DIRECT` (automatic; LarpCity #5707, after Nipeno's
//! `RicerBoy/DropItLikeItsHot#289` design): the fed heap's card buffer in
//! card memory the CPU maps (GPU_UPLOAD, `Shadow::fed_copy`), and an
//! announcement written into it in place where that is as safe as the
//! queued copy it replaces.
//!
//! The queued copy (`Feed::queue`) puts the bytes up on the copy queue just
//! ahead of the next submission, and every submission waits for the copy
//! queue (`Host::behind_copies`): much of the graphics queue's idle a frame
//! is that wait. Written in place, the bytes need no copy and no wait.
//!
//! The cut. A queued copy goes with the first host submission that takes
//! the feed's copies after it was queued (`heapfeed::send`, inside
//! `Host::submit`, under the submission lock). Since submit-ahead the
//! title's `ExecuteCommandLists` usually returns before that: its calls wait
//! in submit-ahead's line or on a queue held at a wait for a memory value,
//! and `Host::submit` runs later on the submit thread. So the moment that
//! decides which submission sees a queued copy is the host submission's cut,
//! not the title's call. Writes in place are numbered by the same moment:
//! [`cut_locked`] is called in every `Host::submit` right after its last
//! take of the feed's copies, under the feed's lock, and it waits for the
//! bytes of every write in place decided before it. A write in place decided
//! before submission `n`'s cut is seen by `n` whole, exactly as a copy queued
//! then would be.
//!
//! Two marks, each a host submission number, over stripes of two sizes:
//! - `COPY`, per page with a bit per [`COPY_SPAN`]-byte stripe: the submission
//!   whose cut took the newest copy into the page, or [`PENDING`] while that copy waits
//!   for a cut. Its copy has run
//!   once that submission has finished (`crate::host::finished`). Until then
//!   a write in place could be overwritten by that older copy, so the stripe
//!   is queued.
//! - `DIRECT`, per [`SPAN`]-byte stripe: the first submission that can see
//!   the stripe's newest write in place: the one after the newest cut when the
//!   write was decided. While
//!   that submission is cut and not finished, a write in place could change
//!   bytes it reads, so the stripe is queued instead, as today: its copy goes
//!   with the next cut.
//!
//! Why two sizes (D-O12). A queued copy writes exactly the bytes it was
//! queued with (`Feed::push_queued` marks every byte of it, bridged gaps and
//! staging tails included), so `COPY` is about which bytes a copy not yet run
//! could overwrite. A page alone still makes a ~210-byte copy hold up to
//! 128 descriptors. Keep a mask of the touched cache lines with the page's
//! newest submission. Older unfinished copies contribute their bits too:
//! they may wait longer, but cannot be released early.
//!
//! A page touched on every submission can keep even a two-generation
//! mask alive indefinitely: while two cuts are outstanding, the older
//! union keeps being stamped with a newer number. Keep separate masks
//! for up to eight generations on these hot pages, folding only overflow
//! into the oldest retained generation. Every line is held at least until
//! its own copy has run. Cold pages never allocate the extra masks.
//! At 64 KiB, one ~210-byte queued copy held 2,048 neighbouring descriptors
//! queued until its submission finished, and every announcement into that
//! stripe meanwhile queued a copy of its own and re-armed it: a stripe the
//! title writes every frame never came back to writes in place (live Wave C
//! steady: 1,657 ranges of 0.34 MB a frame queued for a pending copy, sent as
//! 1,365 copies). `DIRECT` guesses which bytes a submission in flight reads,
//! and stays as coarse as before ([`SPAN`]): no finer page is ever used for
//! that guess, unless `LARP_HEAP_DIRECT_LINES` asks for it ([`by_lines`]).
//!
//! Title submissions waiting in submit-ahead's line (or held at a memory
//! wait) are not counted as in flight, on purpose: none of them is cut yet,
//! so a write in place before their cut reaches each of them whole, and the
//! queued copy that would replace it would be taken by the very same cut and
//! reach the same submission.
//!
//! Needs GPU upload heaps: Windows 11 24H2 or later with a large BAR (on
//! older releases the runtime has none, and the heap is fed through the copy
//! queue whatever the switch says).
//!
//! With LARP_HEAP_DIRECT_SHARDED, each range takes all its 64 KiB
//! stripes from low to high. A reservation names the drain that takes
//! it. Writers publish through their own counters before observing CUT.
//! The locked path remains available for diagnostics and page recovery.
//! Both paths drain write-combined stores before releasing the writer.

use std::sync::{Mutex, MutexGuard, OnceLock};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst, AtomicU64, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};

/// Bytes of a `DIRECT` stripe: the heap's title range is cut into stripes of
/// this size from address 0. Its size is the margin of the in-flight guess
/// (a submission in flight may read anywhere in a stripe it is the first to
/// see a write in place in), so it is never made finer (but see [`by_lines`]).
const SPAN: usize = 64 << 10;

/// Bytes of a `COPY` stripe (and of the scratch's [`Held`] stripes): a queued
/// copy's own bytes, rounded out to a cache line.
const COPY_SPAN: usize = 64;
const PAGE: usize = 64 * COPY_SPAN;
const _: () = assert!(SPAN.is_multiple_of(PAGE));

/// Lines touched on one intersecting page, including partial lines at both ends.
fn lines(page: usize, from: usize, to: usize) -> u64 {
    let base = page * PAGE;
    let first = from.saturating_sub(base) / COPY_SPAN;
    let last = ((to - 1 - base) / COPY_SPAN).min(63);
    (u64::MAX << first) & (u64::MAX >> (63 - last))
}

/// CPU-mapped card memory for the fed heap (`LARP_HEAP_DIRECT`; adapted from
/// VGLALALA/vodka-rdna#79, @ddxsuperman). On by default: across 25+
/// open-world runs 96-100% of announcements were written in place with no
/// issue, and the copy-queue wait it removes is most of the graphics queue's
/// idle a frame. `LARP_HEAP_DIRECT=0|off|false|no` keeps the parallel
/// `written_sharded` copy path (which measured better on some 6C/12T
/// CPU-bound city runs). Without GPU upload heaps the heap is fed through the
/// copy queue whatever this says ([`mapped_heap_allowed`]). Read once.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::var("LARP_HEAP_DIRECT").ok().as_deref()))
}

/// On unless `value` turns it off (`0`, `off`, `false`, `no`; any case).
/// `1`, `on`, `true` and `auto` (the old opt-in spellings) stay on.
fn requested(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        let v = v.trim();
        v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no")
    })
}

/// `LARP_HEAP_DIRECT_LINES` (off by default; `1`, `on`, `true` or `yes` turns
/// it on): the in-flight guess holds back the cache lines a submission in
/// flight is the first to see written ([`Marks::viewed`]), not their whole
/// stripes. The title hands out constants, draw records and transient memory
/// piece by piece, so each cut finds stripes half filled, and every further
/// piece in them was queued for bytes it does not touch. A line written again
/// is queued as before. The margin given up only put such a write off to the
/// next cut: the copy queue does not wait for submissions in flight either.
fn by_lines() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_off(&ON, "LARP_HEAP_DIRECT_LINES", "heap feed: in-flight guess by cache line")
}

/// Whether the fed heap may be made in CPU-mapped card memory: requires
/// D3D12 GPU upload heap support (`D3D12_FEATURE_D3D12_OPTIONS16::GPUUploadHeapSupported`).
pub(crate) fn mapped_heap_allowed(upload_heaps: bool) -> bool {
    upload_heaps
}

/// A stripe's `COPY` mark while its newest queued copy waits for a cut.
const PENDING: u64 = u64::MAX;

/// Whether a write in place is safe for a stripe whose marks are `copy` and
/// `direct`, with submissions up to `cut` cut and up to `finished` done.
pub(crate) fn may_write(copy: u64, direct: u64, finished: u64, cut: u64) -> bool {
    let copy_landed = copy <= finished;
    let seen_in_flight = direct > finished && direct <= cut;
    copy_landed && !seen_in_flight
}

/// Why a range may not be written in place ([`Marks::check`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    InPlace,
    /// A queued copy into a stripe has not run (or not been cut).
    CopyPending,
    /// A submission in flight is the first to see a stripe's newest write in place.
    InFlight,
}

/// One generation of a page's `COPY` mark: the newest submission whose cut
/// took a copy into `lines` (or [`PENDING`]).
///
/// Both fields are accessed together under FEED or the stripe lock. Atomics allow sharing
/// through MARKS, not independent publication of the mask and submission.
struct CopyGen {
    submission: AtomicU64,
    lines: AtomicU64,
}

impl CopyGen {
    fn new(submission: u64, lines: u64) -> CopyGen {
        CopyGen { submission: AtomicU64::new(submission), lines: AtomicU64::new(lines) }
    }

    /// Whether a copy not yet run (or not yet cut) may write any of `lines`.
    fn holds(&self, lines: u64, finished: u64) -> bool {
        self.lines.load(Relaxed) & lines != 0 && self.submission.load(Relaxed) > finished
    }
}

/// Descending submission numbers, with pending in the first slot only.
/// The first two slots cover cold pages and both drains of a single cut.
struct CopyPage {
    newest: CopyGen,
    older: CopyGen,
    history: OnceLock<Box<[CopyGen; 6]>>,
}

impl CopyPage {
    /// Whether a copy not yet run may write any of `lines`.
    fn holds(&self, lines: u64, finished: u64) -> bool {
        if self.newest.submission.load(Relaxed) <= finished {
            return false;
        }
        self.newest.lines.load(Relaxed) & lines != 0 || self.older.holds(lines, finished)
            || self.history.get().is_some_and(|tail| {
                tail.iter().take_while(|g| g.submission.load(Relaxed) > finished)
                    .any(|g| g.lines.load(Relaxed) & lines != 0)
            })
    }

    /// Exact unfinished COPY lines for peeling the ends of a large snapshot.
    fn busy_lines(&self, finished: u64) -> u64 {
        self.lines_up_to(finished, PENDING)
    }

    /// The lines of the generations above `finished` and up to `cut` (only
    /// the newest can be above it).
    fn lines_up_to(&self, finished: u64, cut: u64) -> u64 {
        let newest = self.newest.submission.load(Relaxed);
        if newest <= finished {
            return 0;
        }
        let mut mask = if newest <= cut { self.newest.lines.load(Relaxed) } else { 0 };
        if self.older.submission.load(Relaxed) > finished {
            mask |= self.older.lines.load(Relaxed);
            if let Some(tail) = self.history.get() {
                for g in tail.iter().take_while(|g| g.submission.load(Relaxed) > finished) {
                    mask |= g.lines.load(Relaxed);
                }
            }
        }
        mask
    }

    /// `lines` queued for a copy: pending until a cut takes it. A newest
    /// generation already cut moves into the older one (each dropped once
    /// its submission has finished).
    fn queued(&self, lines: u64, finished: u64) {
        let newest = self.newest.submission.load(Relaxed);
        if newest == PENDING {
            self.newest.lines.fetch_or(lines, Relaxed);
            return;
        }
        if newest > finished {
            let mut number = self.older.submission.load(Relaxed);
            let mut mask = self.newest.lines.load(Relaxed);
            if number == newest {
                // More than one drain of the same submission.
                mask |= self.older.lines.load(Relaxed);
            } else if number > finished {
                let tail = self.history.get_or_init(|| Box::new(std::array::from_fn(|_| CopyGen::new(0, 0))));
                let mut displaced = self.older.lines.load(Relaxed);
                for slot in tail.iter() {
                    let prior = slot.submission.load(Relaxed);
                    let old = slot.lines.load(Relaxed);
                    slot.submission.store(number, Relaxed);
                    slot.lines.store(displaced, Relaxed);
                    number = prior;
                    displaced = old;
                    if number <= finished {
                        break;
                    }
                }
                if number > finished {
                    // Backlog beyond the bounded history. Delay the
                    // displaced lines, never evict an unfinished copy.
                    tail[tail.len() - 1].lines.fetch_or(displaced, Relaxed);
                }
            }
            self.older.lines.store(mask, Relaxed);
            self.older.submission.store(newest, Relaxed);
        }
        self.newest.lines.store(lines, Relaxed);
        self.newest.submission.store(PENDING, Relaxed);
    }

    /// A cut by submission `number` took a copy into `lines`. The copy's
    /// own lines join the newest generation (so they are held to `number`
    /// even if their queued mark was already retired), and the newest
    /// generation is numbered `number`: every copy in it so far was cut by
    /// `number` or before.
    fn sent(&self, lines: u64, number: u64) {
        self.newest.lines.fetch_or(lines, Relaxed);
        self.newest.submission.store(number, Relaxed);
    }

    /// Keep older live generations separate: a replay may now share a
    /// page with an unfinished copy on a disjoint line. Never assign the
    /// replay that copy's earlier retirement number.
    fn recovered(&self, lines: u64, number: u64, finished: u64) {
        let newest = self.newest.submission.load(Relaxed);
        if newest >= number {
            self.newest.lines.fetch_or(lines, Relaxed);
        } else {
            self.queued(lines, finished);
            self.sent(lines, number);
        }
    }
}

struct Marks {
    copy: Box<[CopyPage]>,
    direct: Box<[AtomicU64]>,
    /// With [`by_lines`], else empty: the lines written in place by the first
    /// submission that can see them. Stripes written whole stay in `direct`.
    viewed: Box<[CopyPage]>,
}

/// The `span`-byte stripes heap offsets `[from, to)` (`from < to`) touch.
fn stripes_of(from: usize, to: usize, span: usize) -> std::ops::RangeInclusive<usize> {
    from / span..=(to - 1) / span
}

impl Marks {
    /// Keep one contiguous staged middle, even for scattered conflicts.
    /// Only COPY and scratch are line-granular. A live DIRECT viewer
    /// excludes every page in its entire 64 KiB stripe as before.
    fn conflict_span(
        &self, from: usize, to: usize, finished: u64, cut: u64, held: &Held,
    ) -> Option<std::ops::Range<usize>> {
        if to - from <= COPY_SPAN {
            return (held.holds(from, to) || self.check(from, to, finished, cut) != Verdict::InPlace)
                .then_some(from..to);
        }
        let (mut first, mut last) = (to, from);
        for p in stripes_of(from, to, PAGE) {
            let base = p * PAGE;
            let (Some(c), Some(d)) = (self.copy.get(p), self.direct.get(base / SPAN)) else {
                return Some(from..to);
            };
            let busy = if may_write(0, d.load(Relaxed), finished, cut) {
                c.busy_lines(finished) | held.words.get(p).copied().unwrap_or(0)
                    | self.viewed.get(p).map_or(0, |v| v.lines_up_to(finished, cut))
            } else {
                u64::MAX
            };
            let mask = busy & lines(p, from, to);
            if mask != 0 {
                first = first.min(base + mask.trailing_zeros() as usize * COPY_SPAN);
                last = base + PAGE - mask.leading_zeros() as usize * COPY_SPAN;
            }
        }
        (first < last).then_some(first.max(from)..last.min(to))
    }

    /// For a heap of `heap_len` bytes whose first fill is queued: every
    /// stripe waits for its cut.
    fn new(heap_len: usize) -> Marks {
        Marks::with(heap_len, by_lines() || crate::abtest::names("LARP_HEAP_DIRECT_LINES"))
    }

    fn with(heap_len: usize, by_lines: bool) -> Marks {
        Marks {
            copy: (0..heap_len.div_ceil(PAGE))
                .map(|_| CopyPage {
                    newest: CopyGen::new(PENDING, u64::MAX),
                    older: CopyGen::new(0, 0),
                    history: OnceLock::new(),
                })
                .collect(),
            direct: (0..heap_len.div_ceil(SPAN)).map(|_| AtomicU64::new(0)).collect(),
            viewed: (0..if by_lines { heap_len.div_ceil(PAGE) } else { 0 })
                .map(|_| CopyPage { newest: CopyGen::new(0, 0), older: CopyGen::new(0, 0), history: OnceLock::new() })
                .collect(),
        }
    }

    /// Heap offsets `[from, to)` (`from < to`) against submissions cut up to
    /// `cut` and finished up to `finished`: [`may_write`] over every stripe
    /// of either size they touch, a pending copy first.
    fn check(&self, from: usize, to: usize, finished: u64, cut: u64) -> Verdict {
        for s in stripes_of(from, to, PAGE) {
            let Some(c) = self.copy.get(s) else { return Verdict::CopyPending };
            if c.holds(lines(s, from, to), finished) {
                return Verdict::CopyPending;
            }
        }
        for s in stripes_of(from, to, SPAN) {
            let Some(d) = self.direct.get(s) else { return Verdict::CopyPending };
            if !may_write(0, d.load(Relaxed), finished, cut) {
                return Verdict::InFlight;
            }
        }
        let viewed = self.viewed.get(from / PAGE..).unwrap_or_default();
        if viewed
            .iter()
            .zip(stripes_of(from, to, PAGE))
            .any(|(v, p)| v.lines_up_to(finished, cut) & lines(p, from, to) != 0)
        {
            return Verdict::InFlight;
        }
        Verdict::InPlace
    }

    /// `[from, to)` written in place with submissions up to `cut` cut: the
    /// next one is the first to see it.
    fn wrote(&self, from: usize, to: usize, cut: u64) {
        self.wrote_after(from, to, finished(), cut);
    }

    fn wrote_after(&self, from: usize, to: usize, finished: u64, cut: u64) {
        for s in stripes_of(from, to, SPAN) {
            let (a, b) = (from.max(s * SPAN), to.min((s + 1) * SPAN));
            if !self.viewed.is_empty() && b - a < SPAN && crate::abtest::pick("LARP_HEAP_DIRECT_LINES", true) {
                for p in stripes_of(a, b, PAGE) {
                    if let Some(v) = self.viewed.get(p) {
                        v.recovered(lines(p, a, b), cut + 1, finished);
                    }
                }
            } else if let Some(d) = self.direct.get(s) {
                d.fetch_max(cut + 1, Relaxed);
            }
        }
    }

    /// `[from, to)` queued for a copy: pending until a cut takes it.
    fn queued(&self, from: usize, to: usize, finished: u64) {
        for s in stripes_of(from, to, PAGE) {
            if let Some(c) = self.copy.get(s) {
                c.queued(lines(s, from, to), finished);
            }
        }
    }

    /// Submission `number`'s cut took the queued copies into `[at, at + len)`
    /// of `ranges`. Keep the union of all masks, even across multiple
    /// drains for this submission. Any scratch left after a partial flush
    /// is still protected by Held or re-marked by send under the same lock.
    fn sent(&self, ranges: impl Iterator<Item = (u64, u64)>, number: u64) {
        for (at, len) in ranges.filter(|&(_, len)| len > 0) {
            let (from, to) = (at as usize, (at + len) as usize);
            for s in stripes_of(from, to, PAGE) {
                if let Some(c) = self.copy.get(s) {
                    c.sent(lines(s, from, to), number);
                }
            }
        }
    }
}

/// The stripes of the announcements captured in the feed's scratch and not
/// yet flushed into queued copies (`Feed::pending_small`), one bit each.
/// Under the feed's lock.
///
/// A pending scratch write has no `COPY` mark until its flush queues it
/// ([`queued`]). Before this, every in-place candidate flushed the whole
/// scratch first just to mark it, so the scratch was cut into one copy per
/// candidate and nothing in it merged (C-O12: 1,633 copies a frame, 4.8
/// sends). With the stripes held here, a candidate in a held stripe is
/// queued behind the scratch, exactly as the flush's `PENDING` mark would
/// have decided, and a candidate in no held stripe is written in place
/// with the scratch left whole, since it touches none of its bytes. The
/// scratch is flushed once, at the drain (or at its cap), and its touching
/// and overlapping writes go up as one copy. Same [`COPY_SPAN`] stripes as
/// the `COPY` marks; nothing here is finer than them.
pub(super) struct Held {
    words: Vec<u64>,
    /// Clear only touched pages even when scratch writes are far apart.
    dirty: Vec<usize>,
}

impl Held {
    pub(super) const fn new() -> Held {
        Held { words: Vec::new(), dirty: Vec::new() }
    }

    /// Heap offsets `[from, to)` (`from < to`) are in the scratch.
    pub(super) fn hold(&mut self, from: usize, to: usize) {
        let stripes = stripes_of(from, to, PAGE);
        let last = *stripes.end();
        if self.words.len() <= last {
            self.words.resize(last + 1, 0);
        }
        for s in stripes {
            if self.words[s] == 0 {
                self.dirty.push(s);
            }
            self.words[s] |= lines(s, from, to);
        }
    }

    /// Whether heap offsets `[from, to)` (`from < to`) share a stripe with
    /// the scratch.
    pub(super) fn holds(&self, from: usize, to: usize) -> bool {
        if self.dirty.is_empty() {
            return false;
        }
        stripes_of(from, to, PAGE).take_while(|&s| s < self.words.len()).any(|s| {
            let word = self.words[s];
            word != 0 && word & lines(s, from, to) != 0
        })
    }

    /// The scratch is empty.
    pub(super) fn clear(&mut self) {
        for s in self.dirty.drain(..) {
            self.words[s] = 0;
        }
    }

    /// Publish CPU replays together, under FEED, after the last verdict.
    /// Otherwise each replay looks like staged GPU work to later writes
    /// on its lines, even though the stores are in capture order.
    pub(super) fn publish_replays(&mut self, number: u64, finished: u64) {
        if let Some(marks) = MARKS.get() {
            for &page in &self.dirty {
                marks.copy[page].recovered(self.words[page], number, finished);
            }
        }
        self.clear();
    }
}

/// An in-place candidate `[from, to)` queued behind the feed's scratch
/// ([`Held`]): counted as a pending copy into its stripe, as the flush's
/// mark would have counted it.
pub(super) fn held_back(from: usize, to: usize) {
    COUNTS[2].fetch_add(1, Relaxed);
    COUNTS[3].fetch_add((to - from) as u64, Relaxed);
}

static MARKS: OnceLock<Marks> = OnceLock::new();

/// The newest host submission past its cut ([`cut_locked`]). Set under the
/// feed's lock.
static CUT: AtomicU64 = AtomicU64::new(0);

/// The newest host submission whose lists were handed to the card
/// ([`executed`], fired from `Host::submit` right after `send_groups` /
/// `send_lists`, on every path past the cut via a guard). P0 (#5707): a
/// write in place decided while `CUT > EXECUTED` would be stamped
/// `CUT + 1` ("first seen by N+1") yet land in card memory ahead of
/// submission N's GPU reads, tearing across them; while the window is open
/// every write falls back to its queued copy instead (but see
/// [`post_cut_by_marks`]).
static EXECUTED: AtomicU64 = AtomicU64::new(0);

// A successful three-queue probe at a drain proves GPU completion through
// the previous cut, even if the relay is still applying CPU readbacks.
// Only mapped-write guards may consume this. Never retire storage, signal
// the title, advance FINISHED or release the current drain's destinations.
static GPU_DONE: AtomicU64 = AtomicU64::new(0);
static PROBES: AtomicU64 = AtomicU64::new(0);
static AHEAD_OF_RELAY: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn finished() -> u64 {
    crate::host::finished().max(GPU_DONE.load(Acquire))
}

fn confirmed_cut(number: u64, cut: u64, executed: u64, idle: impl FnOnce() -> bool) -> Option<u64> {
    (cut < number && cut == executed && idle()).then_some(cut)
}

/// The submission lock serializes cuts, signals and the two drains.
pub(super) fn probe(number: u64, idle: impl FnOnce() -> bool) -> bool {
    let cut = CUT.load(Acquire);
    let done = confirmed_cut(number, cut, EXECUTED.load(Acquire), || {
        PROBES.fetch_add(1, Relaxed);
        idle()
    });
    if let Some(done) = done {
        if done > finished() {
            AHEAD_OF_RELAY.fetch_add(1, Relaxed);
        }
        GPU_DONE.fetch_max(done, Release);
        true
    } else {
        false
    }
}

/// Serializes the card-buffer memcpys of writes decided in place, in
/// announcement order. P1 (#5707): concurrent `written` calls otherwise race
/// each other's write-combining stores over overlapping ranges. Taken while
/// the feed's lock is still held (so memcpy order matches decision order)
/// and released after the bytes land and drain; never the reverse order
/// (the feed's lock is never acquired while this is held).
static WRITE_ORDER: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Raised at each cut, under the feed's lock; writes in place decided under
/// it are counted in [`WRITING`] by its parity until their bytes are written.
static EPOCH: AtomicU64 = AtomicU64::new(0);
static WRITING: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Writes in place and bytes; announcements queued instead because of a
/// mark (copy pending, submission in flight) and bytes; announcements queued
/// because a cut submission was not yet handed to the card ([`post_cut`])
/// and bytes; since the last line.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Whether writes in place are in use (the heap is in card memory the CPU
/// maps and was filled): one load.
pub(super) fn in_use() -> bool {
    MARKS.get().is_some()
}

/// Whether writes in place are decided on the shards' path:
/// on unless `LARP_HEAP_DIRECT_SHARDED=0`. Read once.
pub(super) fn sharded() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(feature = "diagnostics")]
    if super::check_on() {
        return false;
    }
    super::outside_lock() && super::parallel_direct() && !super::page_recovery()
        && *ON.get_or_init(|| sharded_setting(std::env::var("LARP_HEAP_DIRECT_SHARDED").ok().as_deref()))
}

fn sharded_setting(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}


// Sharded writers have their own epoch. Object-direct closes share EPOCH
// with the feed lock path and can advance it twice at one cut.
#[repr(align(64))]
struct Lane {
    writing: [AtomicUsize; 2],
    counts: [AtomicU64; 8],
}

impl Lane {
    /// Enters the epoch. Until the guard goes, a cut that ends this epoch
    /// waits; one that ended it before has its number in place already.
    fn enter(&self, epoch: &AtomicU64) -> Writing<'_> {
        loop {
            if let Some(entered) = self.enter_as(epoch, epoch.load(SeqCst)) {
                return entered;
            }
        }
    }

    /// `None` if the epoch is no longer `now`, as read before. Counted under
    /// it all the same, a writer could pass that cut's execute and still be
    /// writing at the next cut, which waits for the other parity.
    fn enter_as(&self, epoch: &AtomicU64, now: u64) -> Option<Writing<'_>> {
        let writing = &self.writing[(now & 1) as usize];
        writing.fetch_add(1, SeqCst);
        let entered = Writing(writing);
        (epoch.load(SeqCst) == now).then_some(entered)
    }

    /// As [`COUNTS`]: by verdict, or `post_cut`.
    fn count(&self, verdict: Verdict, post_cut: bool, bytes: usize) {
        let at = if post_cut { 6 } else { 2 * verdict as usize };
        self.counts[at].fetch_add(1, Relaxed);
        self.counts[at + 1].fetch_add(bytes as u64, Relaxed);
    }
}

/// A writer in its epoch. Its bytes are drained to the card before it leaves.
struct Writing<'a>(&'a AtomicUsize);

impl Drop for Writing<'_> {
    fn drop(&mut self) {
        drain();
        super::WRITER_WAITERS.finish(self.0, crate::fence::wake_address);
    }
}


// A writer locks its entire range in ascending address order. The current
// take and the next can reserve the very same lines independently. Retired
// copies still use CopyPage's full generation history, including both drains.
#[derive(Default)]
struct Reservations {
    pending: [[u64; SPAN / PAGE]; 2],
}

pub(super) struct Locked<'a> {
    first: usize,
    from: usize,
    to: usize,
    stripes: smallvec::SmallVec<[MutexGuard<'a, Reservations>; 4]>,
}

impl Locked<'_> {
    fn pending(&self) -> bool {
        stripes_of(self.from, self.to, PAGE).any(|p| {
            let pending = &self.stripes[p / (SPAN / PAGE) - self.first].pending;
            let i = p % (SPAN / PAGE);
            (pending[0][i] | pending[1][i]) & lines(p, self.from, self.to) != 0
        })
    }

    pub(super) fn queue(&mut self, generation: usize) {
        for p in stripes_of(self.from, self.to, PAGE) {
            let stripe = &mut self.stripes[p / (SPAN / PAGE) - self.first];
            stripe.pending[generation & 1][p % (SPAN / PAGE)] |= lines(p, self.from, self.to);
        }
    }

    fn release(&mut self, generation: usize) {
        for p in stripes_of(self.from, self.to, PAGE) {
            let stripe = &mut self.stripes[p / (SPAN / PAGE) - self.first];
            stripe.pending[generation & 1][p % (SPAN / PAGE)] &= !lines(p, self.from, self.to);
        }
    }
}

struct Sharded {
    map: usize,
    stripes: Box<[Mutex<Reservations>]>,
    lanes: [Lane; super::MAX_SHARDS],
    epoch: AtomicU64,
}

impl Sharded {
    fn new(len: usize, map: usize) -> Self {
        Self {
            map,
            stripes: (0..len.div_ceil(SPAN)).map(|_| Mutex::new(Reservations::default())).collect(),
            lanes: std::array::from_fn(|_| Lane {
                writing: [const { AtomicUsize::new(0) }; 2],
                counts: [const { AtomicU64::new(0) }; 8],
            }),
            epoch: AtomicU64::new(0),
        }
    }

    fn lock(&self, from: usize, to: usize) -> Locked<'_> {
        let stripes = self.stripes[stripes_of(from, to, SPAN)].iter()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner())).collect();
        Locked { first: from / SPAN, from, to, stripes }
    }

    fn wait(&self) {
        let parity = self.epoch.fetch_add(1, SeqCst) as usize & 1;
        for lane in &self.lanes {
            let count = &lane.writing[parity];
            if count.load(SeqCst) != 0 {
                super::WRITER_WAITERS.wait(count);
            }
        }
    }
}

static SHARDED: OnceLock<Sharded> = OnceLock::new();

pub(super) fn place<R>(
    index: usize, (from, to): (usize, usize),
    write: impl FnOnce(*mut u8) -> R, queue: impl FnOnce(&mut Locked<'_>) -> R,
) -> R {
    let state = SHARDED.get().expect("published mapped heap");
    let marks = MARKS.get().unwrap();
    let mut locked = state.lock(from, to);
    let lane = &state.lanes[index];
    let writing = lane.enter(&state.epoch);
    let cut = CUT.load(Acquire);
    let post_cut = EXECUTED.load(Acquire) != cut && !post_cut_by_marks();
    let verdict = if post_cut {
        Verdict::InFlight
    } else if locked.pending() {
        Verdict::CopyPending
    } else {
        marks.check(from, to, finished(), cut)
    };
    lane.count(verdict, post_cut, to - from);
    if verdict == Verdict::InPlace {
        marks.wrote(from, to, cut);
        return write((state.map + from) as *mut u8);
    }
    drop(writing);
    queue(&mut locked)
}

pub(super) fn wait_sharded() {
    if let Some(state) = SHARDED.get() {
        state.wait();
    }
}

/// Under FEED. The object writer epoch can advance independently of
/// this drain, so do not move it here.
pub(super) fn wait_locked_writes() {
    wait_written(EPOCH.load(Acquire));
}

/// Retry one snapshot in capture order. Keep any busy middle for the
/// copy queue. The reservation and the stripe locks exclude a concurrent
/// direct write until the replay's stores have drained and been marked.
pub(super) fn replay_sharded(
    from: usize, src: &[u8], held: &Held, done: u64, number: u64, generation: usize,
) -> Option<std::ops::Range<usize>> {
    let state = SHARDED.get().unwrap();
    let marks = MARKS.get().unwrap();
    let to = from + src.len();
    let mut locked = state.lock(from, to);
    let busy = marks.conflict_span(from, to, done, CUT.load(Acquire), held);
    let middle = busy.clone().unwrap_or(to..to);
    if middle == (from..to) {
        return busy;
    }
    for range in [from..middle.start, middle.end..to] {
        if !range.is_empty() {
            // SAFETY: clipped at capture to the mapping, exclusively
            // reserved, and disjoint from all still-live GPU copies.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().add(range.start - from), (state.map + range.start) as *mut u8, range.len(),
                );
            }
            for p in stripes_of(range.start, range.end, PAGE) {
                marks.copy[p].recovered(lines(p, range.start, range.end), number, done);
            }
        }
    }
    drain();
    locked.release(generation);
    if let Some(range) = &busy {
        locked.from = range.start;
        locked.to = range.end;
        locked.queue(generation);
    }
    busy
}

/// Advance only after staging. Failed cuts reserve the next take before
/// any successfully staged neighbor can release the same cache line.
pub(super) fn finish_sharded(
    queued: impl Iterator<Item = (u64, u64)>, lost: &[(u64, u64)],
    retried: &[(u64, u64)], number: u64, generation: usize,
) {
    let state = SHARDED.get().unwrap();
    let marks = MARKS.get().unwrap();
    let done = finished();
    for &(at, len) in lost {
        state.lock(at as usize, (at + len) as usize).queue(generation ^ 1);
    }
    for (at, len) in queued {
        let (from, to) = (at as usize, (at + len) as usize);
        let mut locked = state.lock(from, to);
        for p in stripes_of(from, to, PAGE) {
            let page = &marks.copy[p];
            let mask = lines(p, from, to);
            if page.newest.submission.load(Relaxed) == PENDING {
                // The initial staged fill is the only unnumbered CopyPage.
                page.sent(mask, number);
            } else {
                page.recovered(mask, number, done);
            }
        }
        locked.release(generation);
    }
    for &(at, len) in lost.iter().chain(retried) {
        state.lock(at as usize, (at + len) as usize).release(generation);
    }
}

/// The heap's `heap_len` bytes went up whole by a queued copy (the first
/// fill): every stripe waits for its cut.
pub(super) fn start(heap_len: usize, map: usize) {
    if sharded() {
        let _ = SHARDED.set(Sharded::new(heap_len, map));
    }
    let _ = MARKS.set(Marks::new(heap_len));
}

/// `LARP_HEAP_DIRECT_POST_CUT` (off by default; `1`, `on`, `true` or `yes`
/// turns it on): a write between a submission's cut and its execute goes by
/// its marks, as the same write does right after the execute. They count the
/// submission as in flight from its cut on, so what it is the first to see and
/// what its copies still write is queued either way. Off, every write in that
/// window is queued for the next submission to copy: 5 to 20 % of a frame's
/// ranges and nine tenths of the queued megabytes (59 runs). The feed's locked
/// path keeps its rule.
fn post_cut_by_marks() -> bool {
    static CHOICE: OnceLock<crate::perf_flags::Explicit> = OnceLock::new();
    crate::perf_flags::opt_in(&CHOICE, "LARP_HEAP_DIRECT_POST_CUT", "heap feed: writes behind a cut by their marks")
}

/// Whether a cut submission has not been handed to the card yet (P0,
/// #5707): writes in place must fall back to their queued copies meanwhile
/// (but see [`post_cut_by_marks`]).
pub(super) fn post_cut() -> bool {
    CUT.load(Acquire) != EXECUTED.load(Acquire)
}

/// A buffered post-cut snapshot gets a second chance at the next drain.
/// Neither COPY nor DIRECT is a shader read set (bindless reads can name
/// bytes unchanged for many cuts). Even perfectly disjoint marks are not
/// sufficient until *every* cut through this point is finished. Once it
/// is, COPY still excludes staging in either drain of the new submission.
fn retired(cut: u64, executed: u64, finished: u64) -> bool {
    cut == executed && cut <= finished
}

/// After execute, normal captures can retry their original stripe tests.
/// No cut has intervened for that suffix: cut() protects all pending
/// scratch before advancing CUT. Only full retirement releases the prefix.
fn replay_prefix(cut: u64, executed: u64, finished: u64, protected: usize) -> usize {
    if retired(cut, executed, finished) { 0 } else { protected }
}

/// One completion snapshot under FEED and the submission lock.
pub(super) fn replay_window(protected: usize) -> (u64, usize) {
    let finished = finished();
    (finished, replay_prefix(CUT.load(Relaxed), EXECUTED.load(Acquire), finished, protected))
}

/// Validate a snapshot against all queued destinations including staging
/// already taken by this submission's first drain. Scratch overlap is
/// handled separately in capture order by the caller.
pub(super) fn conflicts(from: usize, to: usize, finished: u64, held: &Held) -> Option<std::ops::Range<usize>> {
    let Some(m) = MARKS.get() else { return Some(from..to) };
    m.conflict_span(from, to, finished, CUT.load(Relaxed), held)
}

/// Heap offsets `[from, to)` (`from < to`): whether they may be written in
/// place now. Under the feed's lock. Counted.
pub(super) fn may(from: usize, to: usize) -> bool {
    let Some(m) = MARKS.get() else { return false };
    // P0: decided after a cut but before its execute, a write stamped
    // `CUT + 1` would land ahead of that submission's GPU reads.
    if post_cut() {
        COUNTS[6].fetch_add(1, Relaxed);
        COUNTS[7].fetch_add((to - from) as u64, Relaxed);
        return false;
    }
    let verdict = m.check(from, to, finished(), CUT.load(Relaxed));
    let bytes = (to - from) as u64;
    match verdict {
        Verdict::InPlace => {}
        Verdict::CopyPending => {
            COUNTS[2].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(bytes, Relaxed);
        }
        Verdict::InFlight => {
            COUNTS[4].fetch_add(1, Relaxed);
            COUNTS[5].fetch_add(bytes, Relaxed);
        }
    }
    verdict == Verdict::InPlace
}

/// Heap offsets `[from, to)` are to be written in place: marked, under the
/// feed's lock.
pub(super) fn wrote(from: usize, to: usize) {
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add((to - from) as u64, Relaxed);
    if let Some(m) = MARKS.get() {
        m.wrote(from, to, CUT.load(Relaxed));
    }
}

/// Heap offsets `[from, to)` were queued for a copy. Under the feed's lock.
pub(super) fn queued(from: usize, to: usize) {
    if let Some(m) = MARKS.get() {
        m.queued(from, to, finished());
    }
}

/// Submission `number`'s take of the queued copies (heap-relative offsets).
/// Under the feed's lock.
pub(super) fn sent(ranges: impl Iterator<Item = (u64, u64)>, number: u64) {
    if let Some(m) = MARKS.get() {
        m.sent(ranges, number);
    }
}

/// `n` writes in place decided under the feed's lock (held): counted until
/// their bytes are written ([`written`]); the epoch to give it.
pub(super) fn writing(n: usize) -> u64 {
    let epoch = EPOCH.load(Relaxed);
    WRITING[(epoch & 1) as usize].fetch_add(n, Release);
    epoch
}

/// The `n` writes of `epoch` ([`writing`]) have their bytes in the card
/// buffer. The fence drains the processor's write-combining buffers first:
/// an `SFENCE` on x86-64 (cheaper than a full `SeqCst` fence, and enough:
/// only the CPU's WC stores must land before the GPU is told), a `SeqCst`
/// fence elsewhere.
pub(super) fn written(epoch: u64, n: usize) {
    drain();
    super::WRITER_WAITERS.finish_all(&WRITING[(epoch & 1) as usize], n, crate::fence::wake_address);
}

fn drain() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `SFENCE` only orders the CPU's own stores; no memory is
    // touched.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

/// Submission `number` is past its last take of the feed's copies, under the
/// feed's lock (held when the heap is written in place; with buffer objects'
/// writes in place alone, not needed: theirs are decided under their own
/// lock and written inside the close's call): from here on a write in place
/// is first seen by the next one. The epoch whose writes the cut waits for
/// ([`wait_written`]).
pub(super) fn cut_locked(number: u64) -> u64 {
    CUT.fetch_max(number, Release);
    EPOCH.fetch_add(1, Relaxed)
}

/// The newest host submission past its cut ([`cut_locked`]).
pub(super) fn cut_now() -> u64 {
    CUT.load(Relaxed)
}

/// Submission `number`'s lists were handed to the card: from here on a write
/// decided in place is first seen by a later submission, so the post-cut
/// window closes. Fired on every path past the cut (a guard in
/// `Host::submit`); `fetch_max` so a stale fire can never move it back.
pub(super) fn executed(number: u64) {
    EXECUTED.fetch_max(number, Release);
}

/// The cut's second epoch bump, for object-direct closes: call while holding
/// `OWNED_SENDS` (`crate::shadow`), after [`cut_locked`]. Closes enter their
/// write epoch under that same lock, so one is either counted in an epoch
/// the cut waits for or enters the next one (decided after the cut, hence
/// covered by the [`post_cut`] gate). Returns the waited epoch.
pub(super) fn bump_epoch_locked() -> u64 {
    EPOCH.fetch_add(1, Relaxed)
}

/// The card-buffer memcpy order of writes decided in place (P1, #5707):
/// take while the feed's lock is still held, hold across the bytes landing
/// and draining. Never acquire the feed's lock while this is held.
pub(super) fn write_order() -> std::sync::MutexGuard<'static, ()> {
    WRITE_ORDER.lock().unwrap_or_else(|e| e.into_inner())
}

/// `wait_written`'s busy budget before the submission sleeps.
const WAIT_SPINS: u32 = 256;
const WAIT_YIELDS: u32 = 16;

/// `LARP_CUT_WAKE` (default on; `0` / `off` / `false` / `no` turns it off): a
/// submission asleep in [`wait_written`] is woken by the last writer. Off, it
/// looks again every 1 ms, though a whole buffer object is written in
/// some ten microseconds.
fn cut_wake() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::abtest::pick("LARP_CUT_WAKE", *ON.get_or_init(|| crate::optimization("LARP_CUT_WAKE")))
}

/// Waits until the writes in place of `epoch` (decided before its cut) have
/// their bytes in the card buffer: a short spin, then yields, then asleep
/// ([`cut_wake`]) to avoid Windows priority-inversion starvation. The feed's
/// lock is not held. The spin and yield budgets stay short (a write in place is
/// a small memcpy) so a submit cut does not burn a P-core while a preempted
/// writer waits to get back on a core.
pub(super) fn wait_written(epoch: u64) {
    let writing = &WRITING[(epoch & 1) as usize];
    for _ in 0..WAIT_SPINS {
        if writing.load(Acquire) == 0 {
            return;
        }
        std::hint::spin_loop();
    }
    let mut yields = 0u32;
    while writing.load(Acquire) != 0 {
        if yields < WAIT_YIELDS {
            yields += 1;
            std::thread::yield_now();
        } else if cut_wake() {
            super::WRITER_WAITERS.wait(writing);
        } else {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// The meter's line (`heapfeed::line`), when in use.
pub(super) fn line(frames: f64) {
    if let Some(state) = SHARDED.get() {
        for lane in &state.lanes {
            for (total, count) in COUNTS.iter().zip(&lane.counts) {
                total.fetch_add(count.swap(0, Relaxed), Relaxed);
            }
        }
    }
    let c: [u64; 8] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    if MARKS.get().is_none() {
        return;
    }
    let all = c[0] + c[2] + c[4] + c[6];
    let probes = PROBES.swap(0, Relaxed);
    let ahead = AHEAD_OF_RELAY.swap(0, Relaxed);
    tracing::info!(
        "the fed graphics heap written in place (LARP_HEAP_DIRECT) per frame: {:.0} ranges ({:.2} MB); \
         queued instead, a copy into the stripe still pending {:.1} ({:.3} MB), \
         the stripe seen by a submission in flight {:.1} ({:.3} MB), \
         a cut submission not yet handed to the card {:.1} ({:.3} MB); {:.2} % in place; \
         {:.2} fence probes, {:.2} confirmed completion before relay",
        c[0] as f64 / frames,
        c[1] as f64 / 1e6 / frames,
        c[2] as f64 / frames,
        c[3] as f64 / 1e6 / frames,
        c[4] as f64 / frames,
        c[5] as f64 / 1e6 / frames,
        c[6] as f64 / frames,
        c[7] as f64 / 1e6 / frames,
        if all == 0 { 0.0 } else { 100.0 * c[0] as f64 / all as f64 },
        probes as f64 / frames,
        ahead as f64 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::{COPY_SPAN, Held, Marks, PAGE, PENDING, SPAN, Verdict, mapped_heap_allowed, may_write};

    #[test]
    fn idle_probe_never_releases_an_open_cut_or_either_drain_of_this_submission() {
        for (cut, executed) in [(8, 7), (9, 9), (10, 10)] {
            assert_eq!(super::confirmed_cut(9, cut, executed, || panic!("no probe")), None);
        }
        assert_eq!(super::confirmed_cut(9, 8, 8, || false), None);
        let done = super::confirmed_cut(9, 8, 8, || true).unwrap();
        assert_eq!(done, 8);
        assert!(super::may_write(8, 8, done, 8));
        assert!(!super::may_write(9, 8, done, 8));
        assert!(!super::may_write(super::PENDING, 8, done, 8));
    }

    #[test]
    fn partial_replay_keeps_unfinished_generations_held_lines_and_whole_viewer_stripes() {
        let m = Marks::new(3 * SPAN);
        m.sent([(0, (3 * SPAN) as u64)].into_iter(), 0);
        let mut held = Held::new();
        for n in 1..=10 {
            let a = n * 128;
            m.queued(a, a + 1, 0);
            m.sent([(a as u64, 1)].into_iter(), n as u64);
        }
        held.hold(PAGE + 10, PAGE + 11);
        m.wrote(SPAN + 1, SPAN + 2, 8);
        for done in 0..=10 {
            let end = 2 * SPAN + 9;
            let blocked = m.conflict_span(37, end, done, 10, &held).unwrap();
            assert_eq!(blocked.end, if done < 9 { 2 * SPAN } else { PAGE + COPY_SPAN });
            for at in (0..end).step_by(COPY_SPAN) {
                let a = at.max(37);
                let b = (at + COPY_SPAN).min(end);
                if m.check(a, b, done, 10) != Verdict::InPlace || held.holds(a, b) {
                    assert!(blocked.start <= a && b <= blocked.end);
                }
            }
        }
        held.clear();
        assert_eq!(m.conflict_span(3, 3 * SPAN, 10, 10, &held), None);
    }

    /// What [`super::post_cut_by_marks`] rests on: to the marks a submission is
    /// in flight from its cut, whether the card has it yet or not.
    #[test]
    fn a_submission_cut_and_not_executed_is_in_flight_to_the_marks() {
        let m = Marks::new(4 * SPAN);
        m.sent([(0, 4 * SPAN as u64)].into_iter(), 0);
        // For submission 4: written in place, and by a queued copy it takes.
        m.wrote(100, 192, 3);
        m.queued(SPAN, SPAN + 92, 3);
        m.sent([(SPAN as u64, 92)].into_iter(), 4);
        assert_eq!(m.check(100, 192, 3, 4), Verdict::InFlight);
        assert_eq!(m.check(SPAN, SPAN + 92, 3, 4), Verdict::CopyPending);
        // Written behind its cut: first seen by 5, and held back from 5's cut on.
        assert_eq!(m.check(2 * SPAN, 2 * SPAN + 92, 3, 4), Verdict::InPlace);
        m.wrote(2 * SPAN, 2 * SPAN + 92, 4);
        assert_eq!(m.check(2 * SPAN, 2 * SPAN + 92, 3, 4), Verdict::InPlace);
        assert_eq!(m.check(2 * SPAN, 2 * SPAN + 92, 4, 5), Verdict::InFlight);
        for s in 0..3 {
            assert_eq!(m.check(s * SPAN, s * SPAN + 192, 5, 5), Verdict::InPlace);
        }
    }

    #[test]
    fn by_lines_a_cut_holds_back_the_lines_written_and_not_the_rest_of_their_stripe() {
        let (stripes, lined) = (Marks::with(3 * SPAN, false), Marks::with(3 * SPAN, true));
        let held = Held::new();
        for m in [&stripes, &lined] {
            m.sent([(0, 3 * SPAN as u64)].into_iter(), 0);
            // Records of 92 bytes, 600 apart: submission 4 is the first to see them.
            for at in (0..SPAN / 2).step_by(600) {
                assert_eq!(m.check(at, at + 92, 0, 3), Verdict::InPlace);
                m.wrote_after(at, at + 92, 0, 3);
            }
            // Written again before the cut of 4, after it, and once 4 is done.
            assert_eq!(m.check(600, 692, 0, 3), Verdict::InPlace);
            assert_eq!(m.check(600, 692, 0, 4), Verdict::InFlight);
            assert_eq!(m.check(600, 692, 4, 4), Verdict::InPlace);
        }
        let queued = |m: &Marks| {
            (SPAN / 2..SPAN - 92).step_by(600).filter(|&at| m.check(at, at + 92, 0, 4) != Verdict::InPlace).count()
        };
        assert_eq!((queued(&stripes), queued(&lined)), (55, 0));
        // Bytes beside a record but on its line stay with it, the next line does not.
        assert_eq!(lined.check(600 + 92, 703, 0, 4), Verdict::InFlight);
        assert_eq!(lined.check(704, 720, 0, 4), Verdict::InPlace);
        assert_eq!(lined.conflict_span(500, 900, 0, 4, &held), Some(576..704));
        // Whole stripes and their partial ends.
        lined.wrote_after(SPAN - 64, 2 * SPAN + 100, 4, 4);
        assert_eq!(lined.check(SPAN + 9000, SPAN + 9001, 4, 5), Verdict::InFlight);
        assert_eq!(lined.check(SPAN - 1, SPAN, 4, 5), Verdict::InFlight);
        assert_eq!(lined.check(SPAN - 128, SPAN - 64, 4, 5), Verdict::InPlace);
        assert_eq!(lined.check(2 * SPAN + 127, 2 * SPAN + 128, 4, 5), Verdict::InFlight);
        assert_eq!(lined.check(2 * SPAN + 128, 3 * SPAN, 4, 5), Verdict::InPlace);
        assert_eq!(lined.check(0, 3 * SPAN, 5, 5), Verdict::InPlace);
    }

    /// Against the first viewer of every single line: a write is held back
    /// exactly when a submission in flight is the first to see one of its lines.
    #[test]
    fn by_lines_the_guess_is_exact_for_every_write_in_place() {
        let m = Marks::with(3 * SPAN, true);
        m.sent([(0, 3 * SPAN as u64)].into_iter(), 0);
        let mut viewer = vec![0u64; 3 * SPAN / COPY_SPAN];
        let mut seed = 0x51f1_5e2d_u32;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as usize % n
        };
        let (mut done, mut cut, mut placed, mut held_back) = (0u64, 0u64, 0, 0);
        for turn in 0..60_000 {
            if turn % 40 == 39 {
                cut += 1;
                // At most seven unfinished, as many as a page tells apart.
                done = done.max(cut.saturating_sub(1 + next(7) as u64));
            }
            let len = if next(500) == 0 { SPAN + next(SPAN) } else { 1 + next(400) };
            let at = next(3 * SPAN - len);
            let touched = at / COPY_SPAN..(at + len).div_ceil(COPY_SPAN);
            let busy = viewer[touched.clone()].iter().any(|&v| v > done && v <= cut);
            let expected = if busy { Verdict::InFlight } else { Verdict::InPlace };
            assert_eq!(m.check(at, at + len, done, cut), expected, "turn {turn}");
            if busy {
                held_back += 1;
            } else {
                placed += 1;
                m.wrote_after(at, at + len, done, cut);
                viewer[touched].fill(cut + 1);
            }
        }
        assert!(placed > 10_000 && held_back > 1_000, "{placed} {held_back}");
    }

    #[test]
    fn partial_replays_match_serial_captures_despite_deferred_overlapping_drains() {
        use super::super::{SmallWrite, recover_lines};
        let m = Marks::new(3 * SPAN);
        m.sent([(0, (3 * SPAN) as u64)].into_iter(), 0);
        m.wrote(SPAN, SPAN + 1, 4);
        let mut seed = 0x9135a83du32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as usize
        };
        let mut expected = vec![0; 3 * SPAN];
        let mut card = expected.clone();
        let mut scratch = Vec::new();
        let mut staged = Vec::new();
        let mut partial = 0;
        for _ in 0..2 {
            let mut pending = Vec::new();
            for _ in 0..400 {
                let len = 1 + next() % 1500;
                let at = next() % (card.len() - len);
                let offset = scratch.len();
                scratch.extend((0..len).map(|_| next() as u8));
                expected[at..at + len].copy_from_slice(&scratch[offset..]);
                pending.push(SmallWrite { at: at as u64, len: len as u32, scratch_off: offset as u32 });
            }
            let mut held = Held::new();
            recover_lines(&mut pending, &mut held, |w, held| {
                let a = w.at as usize;
                let b = a + w.len as usize;
                if next() % 10 == 0 {
                    return Some(a..b);
                }
                let busy = m.conflict_span(a, b, 4, 5, held);
                partial += usize::from(busy.as_ref().is_some_and(|r| r.len() < b - a));
                busy
            }, |w| {
                let n = w.len as usize;
                card[w.at as usize..][..n].copy_from_slice(&scratch[w.scratch_off as usize..][..n]);
            });
            for w in pending {
                m.queued(w.at as usize, w.at as usize + w.len as usize, 4);
                m.sent([(w.at, w.len as u64)].into_iter(), 6);
                staged.push(w);
            }
        }
        assert!(partial > 0);
        for w in staged {
            let n = w.len as usize;
            card[w.at as usize..][..n].copy_from_slice(&scratch[w.scratch_off as usize..][..n]);
        }
        assert!(card == expected);
    }

    #[test]
    fn hot_page_retires_each_cut_even_with_two_drains_and_constant_backlog() {
        let m = Marks::new(PAGE);
        m.sent([(0, PAGE as u64)].into_iter(), 0);
        for cut in 1..=128u64 {
            let done = cut.saturating_sub(6);
            for i in 0..2 {
                let line = (cut as usize * 2 + i) % 64;
                let from = line * COPY_SPAN;
                m.queued(from, from + 1, done);
                m.sent([(from as u64, 1)].into_iter(), cut);
            }
            for age in 0..cut.min(32) {
                let from = ((cut - age) as usize * 2 % 64) * COPY_SPAN;
                let want = if age >= 6 { Verdict::InPlace } else { Verdict::CopyPending };
                assert_eq!(m.check(from, from + 2 * COPY_SPAN, done, cut), want, "cut {cut}, age {age}");
            }
        }
    }

    #[test]
    fn overflowing_history_keeps_every_unfinished_line() {
        let m = Marks::new(PAGE);
        m.sent([(0, PAGE as u64)].into_iter(), 0);
        for n in 1..=64 {
            let at = (n - 1) * COPY_SPAN;
            m.queued(at, at + 1, 0);
            m.sent([(at as u64, 1)].into_iter(), n as u64);
        }
        for n in 1..=64 {
            let at = (n - 1) * COPY_SPAN;
            assert_eq!(m.check(at, at + 1, n as u64 - 1, 64), Verdict::CopyPending);
        }
        assert_eq!(m.check(0, PAGE, 64, 64), Verdict::InPlace);
    }

    #[test]
    fn recovery_drops_stale_fill_but_keeps_both_drains_and_pending_staging() {
        let m = Marks::new(PAGE);
        m.sent([(0, PAGE as u64)].into_iter(), 1);
        let p = &m.copy[0];
        p.recovered(1, 2, 1);
        p.recovered(2, 2, 1);
        assert!(!p.holds(4, 1));
        assert!(p.holds(1, 1) && p.holds(2, 1));
        p.queued(4, 1);
        p.recovered(8, 2, 1);
        assert!(p.holds(4, 2) && p.holds(8, 2));
        p.sent(4, 2);
        assert!(p.holds(8, 1) && !p.holds(u64::MAX, 2));
    }

    #[test]
    fn normal_suffix_can_retry_while_open_cut_snapshots_still_wait() {
        let m = Marks::new(SPAN * 2);
        m.sent([(0, (SPAN * 2) as u64)].into_iter(), 0);
        m.wrote(SPAN, SPAN + 92, 3);
        assert_eq!(m.check(SPAN, SPAN + 92, 3, 7), Verdict::InFlight);
        assert_eq!(super::replay_prefix(7, 7, 4, 92), 92);
        assert_eq!(m.check(SPAN, SPAN + 92, 4, 7), Verdict::InPlace);
        assert_eq!(super::replay_prefix(7, 6, 7, 92), 92);
        assert_eq!(super::replay_prefix(7, 7, 7, 92), 0);
    }

    #[test]
    fn replay_beside_a_live_copy_keeps_its_own_retirement_number() {
        let m = Marks::new(PAGE);
        m.sent([(0, PAGE as u64)].into_iter(), 0);
        m.queued(0, 1, 0);
        m.sent([(0, 1)].into_iter(), 5);
        m.copy[0].recovered(2, 8, 4);
        assert_eq!(m.check(0, 1, 4, 8), Verdict::CopyPending);
        assert_eq!(m.check(0, 1, 5, 8), Verdict::InPlace);
        assert_eq!(m.check(64, 65, 7, 8), Verdict::CopyPending);
        assert_eq!(m.check(64, 65, 8, 8), Verdict::InPlace);
    }

    #[test]
    fn disjoint_marks_never_justify_an_open_or_unfinished_cut() {
        let marks = Marks::new(3 * SPAN);
        marks.sent([(0, (3 * SPAN) as u64)].into_iter(), 0);
        marks.wrote(0, 64, 8);
        // An indirect bind reads a line that has not been written for
        // many submissions. Its stripes give no evidence of this read.
        let range = (SPAN + 64, SPAN + 128);
        assert_eq!(marks.check(range.0, range.1, 8, 9), Verdict::InPlace);
        assert!(!super::retired(9, 8, 8));
        assert!(!super::retired(9, 8, 9));
        assert!(!super::retired(9, 9, 8));
        assert!(super::retired(9, 9, 9));
        // A prior drain of submission 10 still owns both boundary lines.
        marks.queued(SPAN + 127, SPAN + 129, 9);
        marks.sent([((SPAN + 127) as u64, 2)].into_iter(), 10);
        assert_eq!(marks.check(range.0, range.1, 9, 9), Verdict::CopyPending);
        assert_eq!(marks.check(SPAN + 191, SPAN + 192, 9, 9), Verdict::CopyPending);
        assert_eq!(marks.check(SPAN + 192, SPAN + 193, 9, 9), Verdict::InPlace);
    }

    #[test]
    fn held_stripes_cover_every_stripe_a_scratch_write_touches() {
        let mut held = Held::new();
        assert!(!held.holds(0, 1), "empty holds nothing");
        held.hold(COPY_SPAN - 8, COPY_SPAN + 8);
        assert!(held.holds(0, 1) && held.holds(COPY_SPAN, COPY_SPAN + 1) && held.holds(2 * COPY_SPAN - 1, 2 * COPY_SPAN));
        assert!(!held.holds(2 * COPY_SPAN, 2 * COPY_SPAN + 4), "the next stripe is free");
        // Past 64 stripes (a second word), and a range over the word's edge.
        held.hold(64 * COPY_SPAN - 1, 64 * COPY_SPAN + 1);
        assert!(held.holds(63 * COPY_SPAN, 63 * COPY_SPAN + 1) && held.holds(64 * COPY_SPAN + 9, 64 * COPY_SPAN + 10));
        assert!(!held.holds(65 * COPY_SPAN, 65 * COPY_SPAN + 1));
        // Far past anything held: no word there, not held.
        assert!(!held.holds(1000 * COPY_SPAN, 1000 * COPY_SPAN + 1));
        // A candidate over several stripes is held by any of them.
        assert!(held.holds(10 * COPY_SPAN, 64 * COPY_SPAN));
        held.clear();
        for s in [0, 1, 63, 64, 65, 1000] {
            assert!(!held.holds(s * COPY_SPAN, s * COPY_SPAN + 1), "cleared stripe {s}");
        }
        // Reusable after a clear.
        held.hold(3 * COPY_SPAN, 3 * COPY_SPAN + 1);
        assert!(held.holds(3 * COPY_SPAN, 3 * COPY_SPAN + 1) && !held.holds(0, 1));
    }

    /// Two feeds over the same announcements, sends and finishes: the one
    /// before C-O12 flushed its scratch (marking every write in it queued)
    /// before testing an in-place candidate; the other holds the scratch's
    /// stripes ([`Held`]) and flushes it at the send alone. Every decision,
    /// in place or queued, is the same, and so are the marks at each send;
    /// the second cuts its scratch into far fewer flushes.
    #[test]
    fn holding_the_scratch_decides_as_flushing_it_before_every_candidate_did() {
        let heap = 6 * SPAN;
        let (old, new) = (Marks::new(heap), Marks::new(heap));
        old.sent([(0, heap as u64)].into_iter(), 0);
        new.sent([(0, heap as u64)].into_iter(), 0);
        let mut held = Held::new();
        let (mut old_pending, mut old_queued, mut new_pending) = (Vec::new(), Vec::new(), Vec::new());
        let (mut old_flushes, mut new_flushes, mut in_place, mut queued) = (0u32, 0u32, 0u32, 0u32);
        let (mut cut, mut finished) = (0u64, 0u64);
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..50_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match x % 32 {
                // A send: the scratch flushed, every queued copy taken by the cut.
                0 => {
                    cut += 1;
                    for &(a, b) in &old_pending {
                        old.queued(a, b, finished);
                    }
                    old_flushes += u32::from(!old_pending.is_empty());
                    old_queued.append(&mut old_pending);
                    old.sent(old_queued.iter().map(|&(a, b)| (a as u64, (b - a) as u64)), cut);
                    for &(a, b) in &new_pending {
                        new.queued(a, b, finished);
                    }
                    new_flushes += u32::from(!new_pending.is_empty());
                    new.sent(new_pending.iter().map(|&(a, b)| (a as u64, (b - a) as u64)), cut);
                    old_queued.clear();
                    new_pending.clear();
                    held.clear();
                    use std::sync::atomic::Ordering::Relaxed;
                    for (o, n) in old.copy.iter().zip(&new.copy) {
                        for (o, n) in [(&o.newest, &n.newest), (&o.older, &n.older)] {
                            assert_eq!(o.submission.load(Relaxed), n.submission.load(Relaxed));
                            assert_eq!(o.lines.load(Relaxed), n.lines.load(Relaxed));
                        }
                    }
                    for (o, n) in old.direct.iter().zip(&new.direct) {
                        assert_eq!(o.load(Relaxed), n.load(Relaxed));
                    }
                    // Compare flush policies with the same completion snapshot.
                    // A later flush can otherwise retire extra completed bits.
                    finished = finished.max(cut.saturating_sub((x >> 8) % 4));
                }
                _ => {
                    let len = 1 + (x >> 8) as usize % 4096;
                    let a = (x >> 24) as usize % (heap - len);
                    let b = a + len;
                    // Before: a candidate failing the test with a scratch is
                    // queued; otherwise the scratch is flushed, then tested.
                    let old_in_place = if !old_pending.is_empty() && old.check(a, b, finished, cut) != Verdict::InPlace {
                        false
                    } else {
                        if !old_pending.is_empty() {
                            for &(p, q) in &old_pending {
                                old.queued(p, q, finished);
                            }
                            old_flushes += 1;
                            old_queued.append(&mut old_pending);
                        }
                        old.check(a, b, finished, cut) == Verdict::InPlace
                    };
                    if old_in_place {
                        old.wrote(a, b, cut);
                    } else {
                        old_pending.push((a, b));
                    }
                    // Now: a held stripe queues it; else the same test.
                    let new_in_place = !held.holds(a, b) && new.check(a, b, finished, cut) == Verdict::InPlace;
                    if new_in_place {
                        new.wrote(a, b, cut);
                    } else {
                        new_pending.push((a, b));
                        held.hold(a, b);
                    }
                    assert_eq!(old_in_place, new_in_place, "announcement [{a:#x}, {b:#x}) at cut {cut}, finished {finished}");
                    if new_in_place {
                        in_place += 1;
                    } else {
                        queued += 1;
                    }
                }
            }
        }
        assert!(in_place > 1000 && queued > 1000, "both outcomes exercised: {in_place} in place, {queued} queued");
        assert!(new_flushes * 2 < old_flushes, "flushes: {new_flushes} now, {old_flushes} before");
    }

    #[test]
    fn overlapping_submissions_hold_each_generation_until_it_finishes() {
        let m = Marks::new(3 * PAGE);
        m.sent([(0, (3 * PAGE) as u64)].into_iter(), 1);
        m.queued(PAGE - 1, 2 * PAGE + 1, 1);
        m.sent([((PAGE - 1) as u64, (PAGE + 2) as u64)].into_iter(), 2);
        m.queued(0, 32, 1);
        assert_eq!(m.check(32, 64, 1, 2), Verdict::CopyPending);
        assert_eq!(m.check(64, PAGE - 64, 1, 2), Verdict::InPlace);
        assert_eq!(m.check(PAGE - 64, PAGE, 1, 2), Verdict::CopyPending);
        assert_eq!(m.check(PAGE, 2 * PAGE, 1, 2), Verdict::CopyPending);
        assert_eq!(m.check(2 * PAGE, 2 * PAGE + 1, 1, 2), Verdict::CopyPending);
        m.sent([(0, 32)].into_iter(), 3);
        assert_eq!(m.check(PAGE - 1, PAGE, 1, 3), Verdict::CopyPending);
        assert_eq!(m.check(0, 1, 2, 3), Verdict::CopyPending);
        // The older generation's copy (cut by 2) has run once 2 finished,
        // though the page's newest (3) has not: its line goes.
        assert_eq!(m.check(PAGE - 1, PAGE, 2, 3), Verdict::InPlace);
        assert_eq!(m.check(PAGE, 3 * PAGE, 2, 3), Verdict::InPlace);
        m.queued(128, 192, 3);
        assert_eq!(m.check(0, 128, 3, 3), Verdict::InPlace);
        assert_eq!(m.check(128, 192, 3, 3), Verdict::CopyPending);
        assert_eq!(m.check(192, PAGE, 3, 3), Verdict::InPlace);
    }

    #[test]
    fn scratch_reservation_survives_a_partial_drain_and_reuses_sparse_pages() {
        let mut held = Held::new();
        let m = Marks::new(2 * PAGE);
        m.sent([(0, (2 * PAGE) as u64)].into_iter(), 0);
        held.hold(0, 32);
        held.hold(128, 160);
        assert_eq!(held.dirty.len(), 1);
        assert!(!held.holds(64, 128));
        m.queued(0, 32, 0);
        m.queued(128, 160, 0);
        m.sent([(0, 32)].into_iter(), 1);
        held.clear();
        held.hold(128, 160);
        // Recovery re-reserves the unsent suffix before releasing FEED.
        m.queued(128, 160, 0);
        assert!(held.holds(128, 160));
        assert!(!held.holds(0, 32));
        assert_eq!(m.check(128, 160, 1, 1), Verdict::CopyPending);
        assert_eq!(m.check(64, 128, 1, 1), Verdict::InPlace);
        m.sent([(128, 32)].into_iter(), 2);
        assert_eq!(m.check(128, 160, 1, 2), Verdict::CopyPending);
        assert_eq!(m.check(128, 160, 2, 2), Verdict::InPlace);
    }

    #[test]
    fn extending_a_staged_copy_marks_the_next_stripe_until_completion() {
        let marks = Marks::new(2 * SPAN);
        marks.sent([(0, (2 * SPAN) as u64)].into_iter(), 0);
        let at = SPAN - 6;
        let mut len = 5u64;
        marks.queued(at, at + len as usize, 4);
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 4), Verdict::InPlace);
        let offset = super::super::extend_staged(at as u64, &mut len, 16, (SPAN - 2) as u64, 3, |a, b| marks.queued(a, b, 4));
        assert_eq!((offset, len), (Some(4), 7));
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 4), Verdict::CopyPending);
        marks.sent([(at as u64, len)].into_iter(), 5);
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 5), Verdict::CopyPending);
        assert_eq!(marks.check(SPAN, SPAN + 1, 5, 5), Verdict::InPlace);
    }

    #[test]
    fn a_small_copy_holds_only_its_lines_and_the_in_flight_guess_keeps_its_span() {
        let m = Marks::new(2 * SPAN);
        m.sent([(0, 2 * SPAN as u64)].into_iter(), 0);
        m.queued(100, 310, 4);
        assert_eq!(m.check(300, 320, 4, 4), Verdict::CopyPending, "a byte of the copy");
        assert_eq!(m.check(0, COPY_SPAN, 4, 4), Verdict::InPlace, "previous line");
        assert_eq!(m.check(310, 320, 4, 4), Verdict::CopyPending, "partial last line");
        assert_eq!(m.check(320, PAGE, 4, 4), Verdict::InPlace, "same page");
        assert_eq!(m.check(SPAN - 32, SPAN, 4, 4), Verdict::InPlace, "the rest of the old stripe");
        assert_eq!(m.check(COPY_SPAN - 8, COPY_SPAN + 8, 4, 4), Verdict::CopyPending, "over the line's edge");
        // Cut by 5: pending until 5 has finished.
        m.sent([(100, 210)].into_iter(), 5);
        assert_eq!(m.check(100, 310, 4, 5), Verdict::CopyPending);
        assert_eq!(m.check(100, 310, 5, 5), Verdict::InPlace);
        // A write in place first seen by 6, cut and running: its whole SPAN
        // stripe is guessed read, pages away included; the next stripe is not.
        m.wrote(100, 132, 5);
        assert_eq!(m.check(SPAN - 32, SPAN, 5, 6), Verdict::InFlight);
        assert_eq!(m.check(SPAN, SPAN + 32, 5, 6), Verdict::InPlace);
        assert_eq!(m.check(SPAN - 32, SPAN, 6, 6), Verdict::InPlace);
        // A pending copy still wins over the in-flight reason, page by page.
        m.queued(COPY_SPAN * 3, COPY_SPAN * 3 + 64, 5);
        assert_eq!(m.check(COPY_SPAN * 3, COPY_SPAN * 3 + 8, 5, 6), Verdict::CopyPending);
        assert_eq!(m.check(COPY_SPAN * 4, COPY_SPAN * 4 + 8, 5, 6), Verdict::InFlight);
    }

    /// D-O12: a title-like stream through the feed's decision exactly as
    /// `Feed::put_direct` makes it (a held stripe queues; else the marks
    /// decide), with the drain's flush (touching and overlapping writes
    /// merged, no gap bridged), sends, and a card a frame behind. Shaped
    /// after the live Wave C steady lines: large frame writes marching
    /// through three frame regions in turn (mostly written in place), and
    /// small (~210-byte) writes clustered in a table of long-lived slots
    /// (mostly queued). Compare the old 64 KiB and 4 KiB policies with
    /// cache lines. Every write in place is checked byte by byte against a model of
    /// the copies (no copy not yet run, or not yet cut, covers any of its
    /// bytes, so nothing can overwrite it with older bytes) and of the first
    /// viewers (no submission in flight is the first to see a write in place
    /// in its `SPAN` stripe: the in-flight guess is unchanged; with
    /// [`super::by_lines`], on its cache lines).
    #[test]
    fn line_copy_marks_queue_less_and_never_let_a_copy_overwrite_a_write_in_place() {
        const FRAME: usize = 16 * SPAN;
        const TABLE: usize = 3 * FRAME;
        const HEAP: usize = TABLE + 32 * SPAN;
        /// In place, queued for a pending copy, queued for a submission in
        /// flight, copies sent.
        fn run(unit: usize, by_lines: bool) -> [u32; 4] {
            let round = |a: usize, b: usize| (a / unit * unit, b.next_multiple_of(unit).min(HEAP));
            let view = if by_lines { COPY_SPAN } else { SPAN };
            let marks = Marks::with(HEAP, by_lines);
            marks.sent([(0, HEAP as u64)].into_iter(), 0);
            let mut held = Held::new();
            // The model: per byte, the submission whose cut took the newest
            // copy over it (`u32::MAX` before its cut); per `view` bytes, the
            // first submission to see their newest write in place.
            let mut copy_of = vec![0u32; HEAP];
            let mut viewer = vec![0u64; HEAP / view];
            let mut pending: Vec<(usize, usize)> = Vec::new();
            let (mut cut, mut finished) = (0u64, 0u64);
            let (mut cursor, mut near, mut burst) = (0usize, TABLE, 0u32);
            let mut counts = [0u32; 4];
            let mut x = 0x9E37_79B9_7F4A_7C15u64;
            for step in 1..=120_000u32 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                if step.is_multiple_of(100) {
                    cut += 1;
                    pending.sort_unstable();
                    let mut copies: Vec<(usize, usize)> = Vec::new();
                    for &(a, b) in &pending {
                        match copies.last_mut() {
                            Some(last) if a <= last.1 => last.1 = last.1.max(b),
                            _ => copies.push((a, b)),
                        }
                    }
                    counts[3] += copies.len() as u32;
                    for &(a, b) in &copies {
                        let (ra, rb) = round(a, b);
                        marks.queued(ra, rb, finished);
                        copy_of[a..b].fill(cut as u32);
                    }
                    marks.sent(copies.iter().map(|&(a, b)| round(a, b)).map(|(a, b)| (a as u64, (b - a) as u64)), cut);
                    pending.clear();
                    held.clear();
                    // Four sends a frame; the card about a frame behind.
                    finished = finished.max(cut.saturating_sub(4 + (x >> 40) % 2));
                    continue;
                }
                let (a, b) = if (x >> 20) % 10 < 7 {
                    // The frame's next allocation: 0.5 to 8 KiB.
                    let len = 512 * (1 + (x >> 8) as usize % 16);
                    let base = (cut / 4) as usize % 3 * FRAME;
                    if cursor < base || cursor + len > base + FRAME {
                        cursor = base;
                    }
                    let a = cursor;
                    cursor += len;
                    (a, a + len)
                } else {
                    // A long-lived slot: 32 to 416 bytes, in bursts near one
                    // another.
                    let len = 32 * (1 + (x >> 8) as usize % 13);
                    if burst == 0 {
                        near = TABLE + ((x >> 24) as usize % ((HEAP - TABLE - 2 * PAGE) / 32)) * 32;
                        burst = 1 + (x >> 50) as u32 % 6;
                    }
                    burst -= 1;
                    let a = near + ((x >> 32) as usize % 32) * 32;
                    (a, a + len)
                };
                let verdict = if held.holds(a, b) { Verdict::CopyPending } else { marks.check(a, b, finished, cut) };
                match verdict {
                    Verdict::InPlace => {
                        assert!(
                            copy_of[a..b].iter().all(|&c| u64::from(c) <= finished),
                            "[{a:#x}, {b:#x}) written in place under a copy not yet run (cut {cut}, finished {finished})"
                        );
                        for v in &mut viewer[a / view..=(b - 1) / view] {
                            assert!(!(*v > finished && *v <= cut), "[{a:#x}, {b:#x}) seen by submission {v} in flight");
                            *v = (*v).max(cut + 1);
                        }
                        marks.wrote_after(a, b, finished, cut);
                        counts[0] += 1;
                    }
                    queued => {
                        pending.push((a, b));
                        let (ra, rb) = round(a, b);
                        held.hold(ra, rb);
                        copy_of[a..b].fill(u32::MAX);
                        counts[if queued == Verdict::CopyPending { 1 } else { 2 }] += 1;
                    }
                }
            }
            counts
        }
        let coarse = run(SPAN, false);
        let before = run(PAGE, false);
        let now = run(COPY_SPAN, false);
        let viewed = run(COPY_SPAN, true);
        eprintln!("64 KiB {coarse:?}, page {before:?}, line {now:?}, viewers by line {viewed:?}");
        let queued = |c: [u32; 4]| c[1] + c[2];
        assert!(queued(viewed) * 2 < queued(now) && viewed[3] * 4 < now[3], "{viewed:?} by lines, {now:?} now");
        assert!(queued(before) * 3 < queued(coarse) * 2);
        assert!(before[3] * 10 < coarse[3] * 9);
        assert!(before[0] > 10_000 && queued(before) > 10_000, "both outcomes exercised before: {before:?}");
        assert!(queued(now) * 10 < queued(before) * 9, "queued: {now:?} now, {before:?} before");
        assert!(now[3] < before[3], "copies: {} now, {} before", now[3], before[3]);
    }

    /// The page mark before W3-O4: one mask with the newest submission.
    struct OnePage {
        submission: u64,
        lines: u64,
    }

    impl OnePage {
        fn queued(&mut self, lines: u64, finished: u64) {
            let prior = if self.submission > finished { self.lines } else { 0 };
            self.lines = prior | lines;
            self.submission = PENDING;
        }
    }

    /// W3-O4: a page the title writes into every submission, with the card
    /// a few submissions behind and partial drains (the rest re-marked, as
    /// `send`'s recovery does). Every candidate the two-generation marks
    /// let through is checked line by line against a model of the copies
    /// (no copy not yet run or not yet cut covers it); every candidate the
    /// old single mask let through is let through now too, and more are.
    #[test]
    fn two_generations_never_release_a_line_before_its_copy_has_run() {
        const PAGES: usize = 6;
        const HEAP: usize = PAGES * PAGE;
        let m = Marks::new(HEAP);
        m.sent([(0, HEAP as u64)].into_iter(), 0);
        let mut old: Vec<OnePage> = (0..PAGES).map(|_| OnePage { submission: 0, lines: u64::MAX }).collect();
        // Per line, the newest submission whose cut took a copy over it.
        let mut model = vec![0u64; HEAP / COPY_SPAN];
        let mut pending: Vec<(usize, usize)> = Vec::new();
        let (mut cut, mut finished) = (0u64, 0u64);
        let (mut now_in_place, mut old_in_place, mut queued) = (0u32, 0u32, 0u32);
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let queue = |a: usize, b: usize, finished: u64, old: &mut Vec<OnePage>, model: &mut Vec<u64>| {
            m.queued(a, b, finished);
            for s in super::stripes_of(a, b, PAGE) {
                old[s].queued(super::lines(s, a, b), finished);
            }
            model[a / COPY_SPAN..=(b - 1) / COPY_SPAN].fill(PENDING);
        };
        for step in 1..=200_000u32 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if step.is_multiple_of(40) {
                // A cut: a prefix of the pending copies taken, the rest
                // re-marked for the next one.
                cut += 1;
                let take = if x.is_multiple_of(3) { pending.len() / 2 } else { pending.len() };
                let rest = pending.split_off(take);
                m.sent(pending.iter().map(|&(a, b)| (a as u64, (b - a) as u64)), cut);
                for &(a, b) in &pending {
                    for s in super::stripes_of(a, b, PAGE) {
                        old[s].submission = cut;
                    }
                    model[a / COPY_SPAN..=(b - 1) / COPY_SPAN].fill(cut);
                }
                for &(a, b) in &rest {
                    queue(a, b, finished, &mut old, &mut model);
                }
                pending = rest;
                finished = finished.max(cut.saturating_sub(1 + (x >> 40) % 4));
                continue;
            }
            let len = 32 * (1 + (x >> 8) as usize % 13);
            let a = ((x >> 24) as usize % ((HEAP - len) / 32)) * 32;
            let b = a + len;
            // About one in four queued whatever the copy marks say (a
            // submission in flight, the post-cut window).
            let forced = (x >> 56) % 4 == 0;
            let now = !forced && m.check(a, b, finished, cut) == Verdict::InPlace;
            let was = !forced
                && super::stripes_of(a, b, PAGE)
                    .all(|s| !(old[s].submission > finished && old[s].lines & super::lines(s, a, b) != 0));
            assert!(!was || now, "[{a:#x}, {b:#x}) was written in place before, queued now");
            if now {
                assert!(
                    model[a / COPY_SPAN..=(b - 1) / COPY_SPAN].iter().all(|&c| c <= finished),
                    "[{a:#x}, {b:#x}) written in place under a copy not yet run (cut {cut}, finished {finished})"
                );
                now_in_place += 1;
                old_in_place += u32::from(was);
            } else {
                queue(a, b, finished, &mut old, &mut model);
                pending.push((a, b));
                queued += 1;
            }
        }
        eprintln!("in place: {now_in_place} now, {old_in_place} with one mask; {queued} queued");
        assert!(queued > 10_000 && now_in_place > 10_000, "both outcomes exercised");
        assert!(old_in_place * 20 < now_in_place * 19, "{now_in_place} now, {old_in_place} with one mask");
    }

    /// A copy whose queued mark was already retired (its page's newest
    /// generation finished before its cut) is still held by its own cut:
    /// `sent` puts its lines back in the newest generation.
    #[test]
    fn a_sent_copy_holds_its_own_lines_even_if_its_queued_mark_retired() {
        let m = Marks::new(PAGE);
        m.sent([(0, PAGE as u64)].into_iter(), 1);
        m.queued(0, 64, 1);
        m.sent([(0, 64)].into_iter(), 2);
        // A queue at finished 2 retires the line of 0..64.
        m.queued(256, 320, 2);
        assert_eq!(m.check(0, 64, 2, 2), Verdict::InPlace);
        // A later cut (3) takes a copy into 0..64 again (from the scratch, say).
        m.sent([(0, 64)].into_iter(), 3);
        assert_eq!(m.check(0, 64, 2, 3), Verdict::CopyPending);
        assert_eq!(m.check(256, 320, 2, 3), Verdict::CopyPending);
        assert_eq!(m.check(64, 256, 2, 3), Verdict::InPlace);
        assert_eq!(m.check(0, 320, 3, 3), Verdict::InPlace);
    }

    #[test]
    fn a_pending_copy_keeps_the_stripe_queued() {
        // Copy cut by submission 10; 9 finished: not yet run.
        assert!(!may_write(10, 0, 9, 9));
        assert!(!may_write(10, 0, 9, 12));
        // 10 finished: the copy has run.
        assert!(may_write(10, 0, 10, 12));
        // Not cut yet: never landed, whatever has finished.
        assert!(!may_write(PENDING, 0, u64::MAX - 1, u64::MAX - 1));
    }

    #[test]
    fn a_submission_in_flight_that_sees_the_stripe_keeps_it_queued() {
        // Written in place for submission 7, which is cut (7) and not finished (6).
        assert!(!may_write(0, 7, 6, 7));
        // Not yet cut (waiting in submit-ahead's line, say): more writes for it are fine.
        assert!(may_write(0, 7, 6, 6));
        // Finished: fine.
        assert!(may_write(0, 7, 7, 9));
    }

    #[test]
    fn untouched_stripes_are_written_in_place() {
        assert!(may_write(0, 0, 0, 0));
        assert!(may_write(3, 2, 5, 8));
    }

    #[test]
    fn a_copy_not_cut_yet_holds_past_finished_submissions() {
        let m = Marks::new(4 * SPAN);
        m.sent([(0, 4 * SPAN as u64)].into_iter(), 10);
        m.queued(SPAN + 5, SPAN + 9, 10);
        assert_eq!(m.check(SPAN, SPAN + 16, 11, 11), Verdict::CopyPending);
        assert_eq!(m.check(0, 16, 11, 11), Verdict::InPlace);
        m.sent([((SPAN + 5) as u64, 4)].into_iter(), 12);
        assert_eq!(m.check(SPAN, SPAN + 16, 11, 12), Verdict::CopyPending);
        assert_eq!(m.check(SPAN, SPAN + 16, 12, 12), Verdict::InPlace);
        // A range over two stripes is held by either.
        assert_eq!(m.check(SPAN - 4, SPAN + 4, 11, 12), Verdict::CopyPending);
    }

    #[test]
    fn the_first_fill_holds_every_stripe_until_it_has_run() {
        let m = Marks::new(3 * SPAN + 1);
        assert_eq!(m.check(0, 1, 50, 50), Verdict::CopyPending);
        assert_eq!(m.check(3 * SPAN, 3 * SPAN + 1, 50, 50), Verdict::CopyPending);
        m.sent([(0, (3 * SPAN + 1) as u64)].into_iter(), 51);
        assert_eq!(m.check(0, 3 * SPAN + 1, 50, 51), Verdict::CopyPending);
        assert_eq!(m.check(0, 3 * SPAN + 1, 51, 51), Verdict::InPlace);
        // Past the heap: not in place.
        assert_eq!(m.check(4 * SPAN, 4 * SPAN + 1, 51, 51), Verdict::CopyPending);
    }

    #[test]
    fn a_write_in_place_holds_its_stripe_while_its_first_viewer_runs() {
        let m = Marks::new(2 * SPAN);
        m.sent([(0, 2 * SPAN as u64)].into_iter(), 1);
        // Written with submissions cut up to 7: 8 sees it first.
        m.wrote(10, 20, 7);
        // 8 not cut (its call waits in submit-ahead's line): still in place.
        assert_eq!(m.check(0, 30, 7, 7), Verdict::InPlace);
        // 8 cut and running: queued.
        assert_eq!(m.check(0, 30, 7, 8), Verdict::InFlight);
        // The other stripe is free.
        assert_eq!(m.check(SPAN, SPAN + 30, 7, 8), Verdict::InPlace);
        // 8 finished.
        assert_eq!(m.check(0, 30, 8, 9), Verdict::InPlace);
        // A copy queued meanwhile wins over the in-flight reason.
        m.wrote(10, 20, 9);
        m.queued(0, 4, 9);
        assert_eq!(m.check(0, 30, 9, 10), Verdict::CopyPending);
    }

    #[test]
    fn the_first_viewer_is_the_queued_copys_submission_under_submit_ahead() {
        let m = Marks::new(SPAN);
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let (mut cut, mut calls) = (0u64, 0u64);
        let mut line: std::collections::VecDeque<u64> = std::collections::VecDeque::new();
        let mut waiting: Vec<(u64, Option<u64>)> = Vec::new();
        let mut seen_by_waiting_call = 0;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match x % 7 {
                0 | 1 => {
                    calls += 1;
                    line.push_back(calls);
                }
                2..=4 if !line.is_empty() || x.is_multiple_of(5) => {
                    let call = line.pop_front();
                    cut += 1;
                    for (marked, oldest) in waiting.drain(..) {
                        assert_eq!(marked, cut, "the queued copy would go with cut {cut}");
                        if oldest.is_some() {
                            assert_eq!(call, oldest, "a call made before the write gets its bytes");
                            seen_by_waiting_call += 1;
                        }
                    }
                }
                _ => {
                    m.wrote(0, 8, cut);
                    waiting.push((m.direct[0].load(std::sync::atomic::Ordering::Relaxed), line.front().copied()));
                }
            }
        }
        assert!(seen_by_waiting_call > 0);
    }

    #[test]
    fn direct_is_on_by_default_and_keeps_its_opt_out() {
        assert!(super::requested(None), "unset: on");
        for value in ["auto", "1", "on", " TRUE ", "yes"] {
            assert!(super::requested(Some(value)), "{value}");
        }
        for value in ["0", "off", " false ", "OFF", "no", " No "] {
            assert!(!super::requested(Some(value)), "{value}");
        }
    }

    #[test]
    fn direct_switch_follows_its_variable() {
        let asked = std::env::var("LARP_HEAP_DIRECT").ok();
        assert_eq!(super::wanted(), super::requested(asked.as_deref()));
    }

    #[test]
    fn no_upload_heaps_falls_back_to_the_copy_queue() {
        assert!(!mapped_heap_allowed(false));
        assert!(mapped_heap_allowed(true));
    }

    #[test]
    fn post_cut_window_and_epoch_wait() {
        use std::sync::atomic::Ordering::Relaxed;
        // P0: CUT past EXECUTED reads as post-cut until the execute fires.
        // (Kept in one test so no other test can interleave on the globals.)
        let cut = super::CUT.load(Relaxed).max(super::EXECUTED.load(Relaxed)) + 1;
        super::cut_locked(cut);
        assert!(super::post_cut(), "a cut without an execute must read as post-cut");
        super::executed(cut);
        assert!(!super::post_cut(), "the execute must close the window");
        // P2: the shared epoch carries an in-flight write past a cut: the
        // cut's waited epoch is the entered one, and its wait blocks until
        // the bytes land. (This is the exact pattern `objdirect::written`
        // and `heapfeed::cut` use.)
        let epoch = super::writing(1);
        let waited = super::cut_locked(super::CUT.load(Relaxed) + 1);
        assert_eq!(waited, epoch);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| super::wait_written(waited));
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!waiter.is_finished(), "the cut must wait for the entered write's bytes");
            super::written(epoch, 1);
            waiter.join().unwrap();
        });
        // Leave no trace: close the second cut's window again.
        super::executed(super::CUT.load(Relaxed));
        assert!(!super::post_cut());
    }
}

#[cfg(test)]
mod sharded_tests {
    use super::*;

    #[test]
    fn mapped_shards_default_on_and_allow_the_locked_path() {
        assert!(sharded_setting(None));
        for off in ["0", "off", " FALSE ", "No"] {
            assert!(!sharded_setting(Some(off)));
        }
        assert!(sharded_setting(Some("1")));
    }

    #[test]
    fn one_busy_line_blocks_the_whole_announcement_and_survives_the_earlier_take() {
        let state = Sharded::new(3 * SPAN, 0);
        state.lock(SPAN + 1, SPAN + 2).queue(0);
        let mut both = state.lock(SPAN - 32, SPAN + 2);
        assert!(both.pending());
        assert!(state.stripes[0].try_lock().is_err());
        assert!(state.stripes[1].try_lock().is_err());
        assert!(state.stripes[2].try_lock().is_ok());
        both.queue(1);
        both.release(0);
        drop(both);
        assert!(state.lock(SPAN - 1, SPAN).pending());
        assert!(state.lock(SPAN + 16, SPAN + 32).pending());
        assert!(!state.lock(SPAN + COPY_SPAN, SPAN + COPY_SPAN + 1).pending());
        state.lock(SPAN - 32, SPAN + 2).release(1);
        assert!(!state.lock(0, 3 * SPAN).pending());
    }

    #[test]
    fn failed_staging_moves_only_lost_lines_to_the_next_drain() {
        let state = Sharded::new(SPAN, 0);
        state.lock(0, PAGE).queue(0);
        state.lock(1, 16).queue(1);
        state.lock(PAGE - 1, PAGE).queue(1);
        state.lock(0, PAGE).release(0);
        assert!(state.lock(0, 1).pending());
        assert!(state.lock(PAGE - 1, PAGE).pending());
        assert!(!state.lock(COPY_SPAN, PAGE - COPY_SPAN).pending());
    }

    #[test]
    fn stale_epoch_entry_retries_and_cut_waits_only_for_the_old_lanes() {
        let state = Sharded::new(SPAN, 0);
        let writer = state.lanes[1].enter(&state.epoch);
        std::thread::scope(|scope| {
            let cut = scope.spawn(|| state.wait());
            while state.epoch.load(SeqCst) == 0 {
                std::thread::yield_now();
            }
            assert!(state.lanes[2].enter_as(&state.epoch, 0).is_none());
            assert_eq!(state.lanes[2].writing[0].load(SeqCst), 0);
            let later = state.lanes[0].enter(&state.epoch);
            assert!(!cut.is_finished());
            drop(writer);
            cut.join().unwrap();
            drop(later);
        });
    }
}
