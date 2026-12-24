//! Textures the GPU writes and the title's CPU reads.
//!
//! **Readback buffers** ([`buffers`]): one per texture the card writes and
//! the title's CPU reads, a readback buffer of the layer's that the title's
//! readers read directly, filled by a copy behind each submission that
//! wrote the texture ([`behind`]; an item's block, by its copy in the
//! title's list). The host keeps what it writes into a texture on the
//! host, so the texture's title memory holds what it held before; nothing
//! is landed there. The title reaches a buffer two ways:
//! - by address: the water's targets and the readback items over a texture
//!   the card writes, where the title took the texture's own memory (the
//!   front end replaces those functions);
//! - by a read Map ([`mapped`]): the textures the title Maps with a read
//!   lock (the exposure value targets, the trail map's byte grids, the 1k
//!   block), whose Map is answered with the buffer's address in place of
//!   the texture's memory.
//!
//! A read never waits for a copy. The title reads the Mapped targets a
//! frame after recording their write, with no fence (the exposure targets
//! and the byte grids alternate between two targets, so what it reads on
//! the console is the previous write of the same target), and a wait at
//! the Map would hold the recording thread until the card finished the
//! frame before.
//!
//! In diagnostics builds the title's read points
//! judge the buffer they read: a read Map, the water's samplers and the
//! query step, whether a copy into it had run, or one two frames old or
//! more is still in the air ([`check`], `buffers::judge_read`).
//!
//! **Readback objects** ([`Readback`]):
//! the buffers the title creates with the readback mark and a
//! GPU-write bind, in either heap (the readback rings of
//! `gbuf_readback_create`). Each is taken as the GPU's at its creation
//! (`crate::wcheap::registering`): one card buffer, never refreshed, asked
//! about, snapshotted or compared. The ranges a list declares written in
//! it (shader writes, copies into it: `crate::shadow::Shadow::gpu_writes`)
//! are copied behind the submission, in the same list as the textures', and
//! land at the title's address once it has run. The title's read lock
//! (`gbuf_readback_try_lock`, 2 to 3 frames after the mark, no fence) waits
//! for nothing: it finds the newest copy landed. A lock's close compares
//! title memory with what the layer last left there: a CPU write (the vfx
//! triangle collection's seed) goes up whole to the card.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
#[cfg(feature = "diagnostics")]
use std::sync::Mutex;
use std::sync::{Arc, OnceLock};

use crate::host::{Host, HostList, SubmissionTail};
use crate::resource::HostTexture;

pub mod buffers;
pub(crate) mod readbacks;
pub(crate) mod staged;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Whether host state `state` writes the texture: render target,
/// unordered access, depth write, copy or resolve destination.
pub(crate) fn writes(state: u32) -> bool {
    const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;
    state & WRITE_STATES != 0
}

/// A copy into a texture's readback buffer recorded behind a submission,
/// sent in that frame: counted once the submission has run ([`ran`]).
pub(crate) struct Back {
    buffer: Arc<buffers::Kept>,
    // An owed first copy need not be referenced by any title list.
    _source: Arc<HostTexture>,
    frame: u64,
}

// ----- Inline copies back (`LARP_COPYBACK_INLINE`) -----
//
// Ported in spirit from larp-more-better v0.6.3's tail recording
// (`crate::host` `SubmissionTail`, GPL-3.0-or-later): the copies back of a
// submission go at the tail of the submission's last title list while its
// native recording is still open, instead of in a list of their own behind
// it (`HostList::open_behind`, one more list, and for a list that ends at a
// value write one more `ExecuteCommandLists` and signal, a bubble on the
// card each).

/// `LARP_COPYBACK_INLINE` (default on; `0` / `off` turns it off): a
/// submission whose last sent title list is still parked open
/// (`LARP_DEFER_CLOSE`) but cannot take the submission's maintenance (it
/// ends at a bottom-of-pipe value write, so its fence mark follows it) keeps
/// that list open for the copies back and the card compare, which are
/// recorded at its tail when nothing else was put behind it. Off: such a
/// submission's copies back go in a list of their own ([`HostList::open_behind`]).
pub(crate) fn inline() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_COPYBACK_INLINE", "copies back at the tail of the last open title list")
}

/// Whether a title list just put in a submission may be kept open for the
/// submission's copies back ([`inline`] on, `on`): it was sent (`sent`), it
/// occurs once in the submission (`unique`, else its tail would run at its
/// first place too), it is not timed list by list (`separate`), and its
/// native recording is still open on its own allocator (`parked`; a closed
/// list cannot be appended to). Same queue and same allocator hold by
/// construction: the list is one of the submission's runs, and appending
/// records on the lease the list already has.
pub(crate) fn may_take_inline(on: bool, sent: bool, unique: bool, separate: bool, parked: bool) -> bool {
    on && sent && unique && !separate && parked
}

/// Whether a list kept by [`may_take_inline`] at place `at` (the length of
/// the submission's lists just after it) is still the end of the
/// submission when the copies back are recorded: no list went behind it
/// (`lists`), no maintenance is waiting to be recorded behind it
/// (`prelude_pending`), and no other tail was opened (`tail_open`).
/// Otherwise the copies back go where they went before and the list closes.
pub(crate) fn inline_still_last(at: usize, lists: usize, prelude_pending: bool, tail_open: bool) -> bool {
    !tail_open && !prelude_pending && at == lists
}

/// Whether the maintenance waiting to be recorded behind a list kept by
/// [`may_take_inline`] at place `at` goes at that list's tail
/// (`prelude_pending`: the preludes and folded barriers of later runs that
/// sent no list), so that it no longer keeps the copies back out of it
/// ([`inline_still_last`]): the list is still the end of the submission
/// (`lists`), and no title list was left open to take the maintenance
/// (`title_tail`). Recording it there is what a title tail does with it
/// (`can_append_prelude` in `crate::host`): same queue, same order, behind
/// the list's own commands. Of the list's value write only the fence mark it
/// counts from moves, to the submission's last signal, as it does for the
/// copies back.
pub(crate) fn absorbs_trailing(title_tail: bool, prelude_pending: bool, at: usize, lists: usize) -> bool {
    !title_tail && prelude_pending && at == lists
}

/// Where a submission's copies back were recorded: at the tail of a title
/// list, in a trailing maintenance list it shares, in a list of their own.
const TAIL_TITLE: usize = 0;
const TAIL_PRELUDE: usize = 1;
const TAIL_OWN: usize = 2;
/// Of [`TAIL_TITLE`], those kept open by [`inline`] alone.
const TAIL_INLINE: usize = 3;
/// Lists kept open by [`inline`] that took the trailing maintenance too
/// ([`absorbs_trailing`]).
const TAIL_ABSORBED: usize = 4;
const TAIL_KINDS: usize = 5;
static TAILS: [AtomicU64; TAIL_KINDS] = [const { AtomicU64::new(0) }; TAIL_KINDS];

/// A title list kept open by [`inline`] took a submission's tail.
pub(crate) fn inlined() {
    TAILS[TAIL_INLINE].fetch_add(1, Relaxed);
}

/// A title list kept open by [`inline`] took the trailing maintenance
/// ([`absorbs_trailing`]).
pub(crate) fn absorbed() {
    TAILS[TAIL_ABSORBED].fetch_add(1, Relaxed);
}

fn tail_kind(tail: &SubmissionTail<'_>) -> usize {
    match tail {
        SubmissionTail::Title(_) => TAIL_TITLE,
        SubmissionTail::Prelude(..) => TAIL_PRELUDE,
        SubmissionTail::CopyBack(..) => TAIL_OWN,
    }
}

// ----- Counts -----

/// Texture Maps seen ([`mapped`]): of a read lock of a texture the host
/// writes or wrote; of a read lock of one the title fills that the host
/// never wrote (left alone); of a lock that may write; whose out pointer is
/// not a lock of `tex_lock`'s for this resource (mode not known, left
/// alone).
const MAP_READ: usize = 0;
const MAP_READ_TITLE: usize = 1;
const MAP_WRITE: usize = 2;
const MAP_NO_LOCK: usize = 3;
/// Read Maps of a texture the host writes or wrote: answered with its
/// readback buffer; with title memory, as the buffer was refused, or as the
/// lock's offset of the subresource is not 0 (a premise).
const MAP_BUFFER: usize = 4;
const MAP_REFUSED: usize = 5;
const MAP_OFFSET: usize = 6;
/// The water samplers' calls the check saw (diagnostics), by set; of set
/// B's, those of a slot whose written flag is not set (the title reads
/// zeros by its own rule).
#[cfg(feature = "diagnostics")]
const WATER_READS: usize = 7; // + set
#[cfg(feature = "diagnostics")]
const WATER_UNWRITTEN: usize = 9;
const N: usize = 10;

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    EVER[i].fetch_add(n, Relaxed);
}

// ----- Read Maps -----

/// The mode of the title's lock this Map of texture `resource` serves, if
/// `out` is that lock. `tex_lock` 0x145121690 maps a texture with Map
/// (sub 0, the subresource's range, out = the lock itself: `r9 = rsi =
/// lock` at 0x145121863), so `out` is a `rage_tex_lock` whose +0x30 is the
/// title's texture, whose +0x20 is this resource, and whose +0x3C is the
/// mode the caller set (1 read, 2 write, 3 read-write, 4 discard, 5
/// no-overwrite) [V]. Anything else has no mode here (`None`).
fn lock_mode(resource: crate::object::This, out: *mut *mut u8) -> Option<u8> {
    let mut lock = [0u8; 64];
    if out.is_null() || !crate::host::read_title(out.cast_const().cast(), &mut lock) {
        return None;
    }
    let object = usize::from_le_bytes(lock[0x30..0x38].try_into().ok()?);
    if object == 0 {
        return None;
    }
    let mut d3d = [0u8; 8];
    if !crate::host::read_title(object.wrapping_add(0x20) as *const u8, &mut d3d)
        || usize::from_le_bytes(d3d) != resource as usize
    {
        return None;
    }
    Some(lock[0x3C])
}

/// A Map of texture `resource` with read range `read` and out pointer
/// `out` (`crate::resource` `map`): the address to hand the title in place
/// of the texture's memory, if any.
///
/// A read lock (mode 1) of a texture the host writes or wrote is the
/// title's statement that its CPU reads what the GPU wrote there: the
/// exposure value targets, the trail map's byte grids, the 1k block.
/// It is answered with the
/// texture's readback buffer (`buffers`, [`buffers::Case::ReadMap`]), made
/// at the first such Map and filled behind each submission that writes the
/// texture, once behind the next for a write sent before. `tex_lock` adds
/// the subresource's offset in its layout to the answer, the read range's
/// start (0 for these: one level, one slice); a buffer holds subresource 0
/// at its start, so a Map with another offset keeps title memory (counted,
/// said once). A texture `buffers` refuses keeps title memory too, with no
/// copies (counted, said once with the reason). Any other Map is answered
/// with the texture's memory.
pub(crate) fn mapped(
    resource: crate::object::This,
    read: *const std::ffi::c_void,
    out: *mut *mut u8,
) -> Option<*mut u8> {
    const READ: u8 = 1;
    match lock_mode(resource, out) {
        None => {
            add(MAP_NO_LOCK, 1);
            return None;
        }
        Some(READ) => {}
        Some(_) => {
            add(MAP_WRITE, 1);
            return None;
        }
    }
    if crate::resource::title_fills(resource) && !crate::resource::host_wrote(resource) {
        add(MAP_READ_TITLE, 1);
        return None;
    }
    add(MAP_READ, 1);
    // The read range's start (`D3D12_RANGE::Begin`): the offset the title
    // adds to the answer.
    let mut begin = [0u8; 8];
    let offset = if read.is_null() || !crate::host::read_title(read.cast(), &mut begin) {
        0
    } else {
        usize::from_le_bytes(begin)
    };
    if offset != 0 {
        add(MAP_OFFSET, 1);
        once!(
            resource = resource as usize,
            offset,
            "a read Map of a texture the card writes adds an offset to its answer: answered with title memory, \
             which holds no copy of the card's"
        );
        return None;
    }
    match buffers::texture_buffer(resource as usize, buffers::Case::ReadMap) {
        Ok(address) => {
            add(MAP_BUFFER, 1);
            #[cfg(feature = "diagnostics")]
            buffers::judge_read(address);
            Some(address as *mut u8)
        }
        Err(why) => {
            add(MAP_REFUSED, 1);
            once!(
                resource = resource as usize,
                why,
                "a read Map of a texture the card writes has no readback buffer: answered with title memory, which \
                 holds no copy of the card's"
            );
            None
        }
    }
}

// ----- The copies -----

/// Ranges in order, those that overlap or touch as one.
pub(crate) fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // Each list is sorted. Collapse runs that touch in either direction
    // before sorting. A descending start can bridge a gap to an earlier
    // interval, so recheck the remaining runs. Keep isolated point markers.
    let mut ordered = true;
    ranges.dedup_by(|next, last| {
        if next.0 < last.0 {
            ordered = false;
            if next.1 < last.0 {
                return false;
            }
            last.0 = next.0;
        } else if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
    if ordered || ranges.len() == 1 {
        return ranges;
    }
    ranges.sort_unstable_by_key(|r| r.0);
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
    ranges
}

/// Scan every list once for both types of copy. Retain the texture writers
/// in submission order for written(), falling back to all lists if the
/// inline storage fills. Even then we must finish collecting buffer writes.
fn scan_writers<'a, 's, T>(
    runs: &'s [&'a T],
    writers: &'s mut smallvec::SmallVec<[&'a T; 16]>,
    mut inspect: impl FnMut(&'a T) -> bool,
) -> &'s [&'a T] {
    for &run in runs {
        if inspect(run) && writers.len() < writers.capacity() {
            writers.push(run);
        }
    }
    if writers.len() == writers.capacity() { runs } else { writers }
}

/// Bracket each source once while retaining every distinct mapped destination.
/// Avoid hashing the common one- or two-source submission.
fn unique_sources<K, T>(work: &[(K, Arc<T>)]) -> impl Iterator<Item = &Arc<T>> {
    let mut seen = crate::host::FastSet::default();
    work.iter().enumerate().filter_map(move |(i, (_, copy))| {
        let first = if work.len() <= 8 {
            !work[..i].iter().any(|(_, prior)| Arc::ptr_eq(prior, copy))
        } else {
            seen.insert(Arc::as_ptr(copy) as usize)
        };
        first.then_some(copy)
    })
}

/// Records into the tail of submission `number` of `runs` to copy each texture
/// read through a readback buffer that their lists wrote (and each asked
/// for since the last submission) into its buffer (`buffers`), and the
/// readback objects' ranges they wrote (`readbacks`), leaving each texture
/// in the layouts it has. Called once the runs' layouts are applied
/// (`crate::host` `HostList::layouts_submitted`), so each host texture's
/// layouts are those the runs leave it in. The textures it takes to the
/// copy layout and back go into `moved` (by host copy), for the order
/// between the host queues. `ahead`: the host queue of a submission that is
/// not waited for, whose textures' copies may go by way of the card's memory
/// (`staged`): what comes back is then to be sent on behind its lists.
pub(crate) fn behind<'a>(
    host: &Host,
    runs: &[&'a HostList],
    number: u64,
    moved: &mut Vec<usize>,
    tail: &mut Option<SubmissionTail<'a>>,
    ahead: Option<usize>,
) -> Option<staged::Batch> {
    let &last = runs.last()?;
    // One list-lock pass for both kinds of work. A texture can be owed
    // its first copy even on an otherwise empty submission. will_copy
    // checks that debt too, including retries from a failed recording.
    let mut textures = smallvec::SmallVec::new();
    let mut texture_runs = smallvec::SmallVec::new();
    let mut writers = smallvec::SmallVec::<[&HostList; 8]>::new();
    let texture_writers = scan_writers(runs, &mut texture_runs, |run| {
        let before = textures.len();
        if run.copyback_candidates(&mut textures) {
            writers.push(run);
        }
        textures.len() != before
    });
    // written() takes the deferred lock again for each list it visits.
    // A list with no keys cannot supply a source, even for an owed copy.
    let kept = buffers::written(texture_writers, &textures);
    // readbacks::copies groups all lists by live object generation and
    // clips before joined(). Only the private staging buffer may receive
    // padding between rows. Guest landing always uses the exact intervals.
    // Diagnostics may have a pending verification without a writer.
    let buffer_copies = if writers.is_empty() && !cfg!(feature = "diagnostics") {
        Vec::new()
    } else {
        readbacks::copies(host, &writers, number)
    };
    if kept.is_empty() && buffer_copies.is_empty() {
        return None;
    }
    if tail.is_none() {
        *tail = last.open_behind();
    }
    let Some(tail) = tail else {
        buffers::not_recorded(&kept);
        readbacks::not_recorded(&buffer_copies);
        return None;
    };
    TAILS[tail_kind(tail)].fetch_add(1, Relaxed);
    let staged = ahead.and_then(|queue| staged::plan(host, queue, buffers::destinations(&kept)));
    let frame = crate::frame::current();
    // Behind the runs' lists each is in the layouts they leave it in
    // (`crate::host` applied them as it took the lists): taken to where a
    // copy reads it, where those do not hold that, and back.
    // One pair per submit thread. Take the vectors through recording so
    // reentrant work cannot see borrowed pointers or replay old brackets.
    thread_local! {
        static BRACKETS: std::cell::Cell<[Vec<crate::barriers::Texture>; 2]> =
            const { std::cell::Cell::new([Vec::new(), Vec::new()]) };
    }
    let [mut to, mut from] = BRACKETS.take();
    for copy in unique_sources(&kept) {
        let before = to.len();
        crate::barriers::append_scoped_bracket(copy, crate::barriers::ACCESS_COPY_SOURCE, &mut to, &mut from);
        if before != to.len() {
            moved.push(Arc::as_ptr(copy) as usize);
        }
    }
    tail.mark(if staged.is_none() {
        "layer: copies back behind the lists"
    } else {
        "layer: copies back, first into the card's memory"
    });
    let list = tail.list();
    // Publish both kinds of sources together. Finish the texture
    // brackets before staging independent card-buffer intervals.
    crate::barriers::record_copyback(list, &mut to, &mut from, buffer_copies.iter().map(readbacks::Back::source), || {
        buffers::record(list, &kept, staged.as_ref());
    });
    readbacks::record(list, &buffer_copies);
    tail.finish_mark();
    if to.capacity().max(from.capacity()) <= 256 {
        to.clear();
        from.clear();
        BRACKETS.set([to, from]);
    }
    readbacks::recorded(last, buffer_copies, frame);
    buffers::sent(&kept, frame);
    if !kept.is_empty() {
        last.defer_texture_backs(kept.into_iter().map(|(buffer, source)| Back { buffer, _source: source, frame }).collect());
    }
    staged
}

/// Accumulate locally so the relay updates shared counters once per batch.
#[derive(Default)]
struct Latency {
    total: u64,
    most: u64,
}

impl Latency {
    fn record(&mut self, now: u64, sent: u64) {
        let waited = now.saturating_sub(sent);
        self.total = self.total.wrapping_add(waited);
        self.most = self.most.max(waited);
    }
}

/// Keep both resources alive through completion, including owed first copies.
pub(crate) fn ran(backs: Vec<Back>) {
    let now = crate::frame::current();
    let mut latency = Latency::default();
    let count = backs.len() as u64;
    for back in backs {
        latency.record(now, back.frame);
        #[cfg(feature = "diagnostics")]
        buffers::ran(&back.buffer, back.frame);
        drop(back.buffer);
    }
    buffers::landed(count, latency);
}

// ----- The check -----

#[cfg(feature = "diagnostics")]
pub mod check {
    use super::{WATER_READS, WATER_UNWRITTEN, add, buffers};

    /// The title reads the readback buffer at `address` (`buffers`): the
    /// water query step's read of its target.
    pub fn read_buffer(address: usize) {
        buffers::judge_read(address);
    }

    /// `tex_water_region_map_sample_q(query, ..)` begins: the views' count
    /// is at query+12, their addresses at +24 and +120, 32 bytes apart;
    /// each a region map's readback buffer (`buffers`).
    pub fn read_views(query: usize) {
        if query == 0 {
            return;
        }
        // SAFETY: the title's query object, which the sampler reads.
        unsafe {
            let count = (query as *const u8).add(12).cast::<u32>().read_unaligned().min(3) as usize;
            for k in 0..count {
                for at in [24 + 32 * k, 120 + 32 * k] {
                    buffers::judge_read((query as *const u8).add(at).cast::<usize>().read_unaligned());
                }
            }
        }
    }

    /// Which water set a sampler reads.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum WaterSet {
        /// The shallow-water composite (`tex_water_query_sample_set_a_q`).
        A = 0,
        /// The compressed height fields' ring (`tex_water_set_b_sample_cpu`).
        B = 1,
    }

    /// A water sampler of the title's CPU reads the targets at `cpus` (one
    /// slot's: set B's ring slot it reads, set A's current and previous
    /// slots), each a readback buffer (`buffers`); `written` is set B's slot
    /// flag (record+0x30 == 1; `None` for set A). Each call is counted;
    /// each target judged (`buffers::judge_read`), unless the title reads
    /// zeros by its own rule.
    pub fn read_water(set: WaterSet, cpus: &[usize], written: Option<bool>) {
        add(WATER_READS + set as usize, 1);
        if written == Some(false) {
            add(WATER_UNWRITTEN, 1);
            return;
        }
        for &cpu in cpus {
            buffers::judge_read(cpu);
        }
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    tracing::debug!(
        "  texture Maps per frame: of a read lock of a texture the host writes or wrote {:.2}: answered with its \
         readback buffer {:.2}, with title memory as the buffer was refused {:.2}, as the lock's offset is not 0 \
         {:.2}; of a read lock of one the title fills and the host never wrote, left alone {:.2}; of a lock that may \
         write {:.2}; not through a lock of tex_lock's, mode not known {:.2}; since the start answered with the \
         buffer {}, refused {}, an offset {}; the Map waits for no copy (0 ms)",
        per(MAP_READ),
        per(MAP_BUFFER),
        per(MAP_REFUSED),
        per(MAP_OFFSET),
        per(MAP_READ_TITLE),
        per(MAP_WRITE),
        per(MAP_NO_LOCK),
        ever[MAP_BUFFER],
        ever[MAP_REFUSED],
        ever[MAP_OFFSET],
    );
    {
        static LAST_TAILS: Mutex<[u64; TAIL_KINDS]> = Mutex::new([0; TAIL_KINDS]);
        let now: [u64; TAIL_KINDS] = std::array::from_fn(|i| TAILS[i].load(Relaxed));
        let mut last = LAST_TAILS.lock().unwrap_or_else(|e| e.into_inner());
        let t: [f64; TAIL_KINDS] = std::array::from_fn(|i| (now[i] - last[i]) as f64 / frames);
        *last = now;
        tracing::debug!(
            "  copies back per frame: at the tail of a title list {:.2} (kept open for them, LARP_COPYBACK_INLINE {}: \
             {:.2}, of them taking the trailing maintenance too {:.2}), in a trailing maintenance list {:.2}, in a \
             list of their own {:.2}",
            t[TAIL_TITLE],
            if inline() { "on" } else { "off" },
            t[TAIL_INLINE],
            t[TAIL_ABSORBED],
            t[TAIL_PRELUDE],
            t[TAIL_OWN],
        );
    }
    staged::report(frames);
    buffers::report(frames);
    readbacks::report(frames);
    tracing::debug!(
        "  copies back checked, the CPU water query's samplers per frame: set B (the height fields' ring) {:.1}, \
         of them of a slot whose written flag is not set {:.2} (zeros by the title's rule); set A (the composite) \
         {:.1}; since the start {} / {}",
        per(WATER_READS + 1),
        per(WATER_UNWRITTEN),
        per(WATER_READS),
        ever[WATER_READS + 1],
        ever[WATER_READS],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copyback_latency_retains_the_oldest_flight_and_counts_each_copy() {
        let mut latency = super::Latency::default();
        for sent in [9, 6, 9, 11] {
            latency.record(10, sent);
        }
        assert_eq!((latency.total, latency.most), (6, 4));
    }

    #[test]
    fn copyback_scans_all_lists_but_revisits_only_texture_writers_within_capacity() {
        let ids: Vec<_> = (0..40).collect();
        let runs: Vec<_> = ids.iter().collect();
        for n in [0, 3, 15, 16, 20] {
            let mut visited = Vec::new();
            let mut scratch = smallvec::SmallVec::new();
            let selected = scan_writers(&runs, &mut scratch, |&id| {
                visited.push(id);
                id % 2 == 0 && id / 2 < n
            });
            assert_eq!(visited, ids);
            if n < 16 {
                assert!(selected.iter().copied().copied().eq((0..n).map(|i| i * 2)));
            } else {
                assert_eq!(selected, runs);
            }
            assert!(!scratch.spilled());
        }
    }

    #[test]
    fn copyback_joins_across_lists_in_place_and_preserves_single_byte_gaps() {
        let spans = vec![(20, 28), (8, 10), (10, 15), (8, 10), (16, 22), (9, 11)];
        let storage = spans.as_ptr();
        let merged = joined(spans);
        assert_eq!(merged.as_ptr(), storage);
        assert_eq!(merged, [(8, 15), (16, 28)]);
        assert!(joined(Vec::new()).is_empty());
    }

    #[test]
    fn joins_descending_bridges_without_losing_touch_markers_or_overflowing() {
        let top = usize::MAX;
        for ranges in [
            vec![(0, 1), (8, 12), (6, 8), (1, 6)],
            vec![(8, 12), (8, 10), (8, 9), (0, 8)],
            vec![(1, 6), (0, 1), (2, 12), (11, 12)],
        ] {
            assert_eq!(joined(ranges), [(0, 12)]);
        }
        assert_eq!(
            joined(vec![(top, top), (3, 3), (7, 9), (top - 2, top), (9, 9), (3, 3)]),
            [(3, 3), (7, 9), (top - 2, top)]
        );
    }

    #[test]
    fn copyback_coverage_matches_each_declared_byte() {
        for seed in 0..128usize {
            let ranges: Vec<_> = (0..32).map(|i| {
                let start = (seed * 37 + i * 19) % 240;
                (start, start + (seed ^ i) % 13)
            }).collect();
            let mut expected = [false; 256];
            for &(lo, hi) in &ranges {
                expected[lo..hi].fill(true);
            }
            let mut actual = [false; 256];
            for (lo, hi) in joined(ranges.into_iter().filter(|(lo, hi)| lo < hi).collect()) {
                assert!(lo < hi && !actual[lo..hi].contains(&true));
                actual[lo..hi].fill(true);
            }
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn copyback_inline_needs_a_sent_unique_untimed_open_list_and_the_switch() {
        assert!(may_take_inline(true, true, true, false, true));
        // Off: the list closes as before and the copies go in their own list.
        assert!(!may_take_inline(false, true, true, false, true));
        // A list left out of the submission has no place to append to.
        assert!(!may_take_inline(true, false, true, false, true));
        // A list that occurs twice would run its tail at its first place too.
        assert!(!may_take_inline(true, true, false, false, true));
        // Timed list by list (diagnostics): each list stays a group of its own.
        assert!(!may_take_inline(true, true, true, true, true));
        // Already closed (not parked, or closed by the close worker): fall back.
        assert!(!may_take_inline(true, true, true, false, false));
    }

    #[test]
    fn copyback_inline_falls_back_once_anything_follows_the_kept_list() {
        // Still the submission's end: the copies go at its tail.
        assert!(inline_still_last(5, 5, false, false));
        // A later list (or a maintenance list flushed behind it) was put in.
        assert!(!inline_still_last(5, 6, false, false));
        // Maintenance waits to be recorded behind it: it must come first.
        assert!(!inline_still_last(5, 5, true, false));
        // A shared trailing maintenance list already takes the copies.
        assert!(!inline_still_last(5, 5, false, true));
    }

    #[test]
    fn trailing_maintenance_joins_the_kept_list_only_while_it_is_the_end() {
        // Preludes of later runs that sent no list wait behind the kept list.
        assert!(absorbs_trailing(false, true, 5, 5));
        // Once they are taken the kept list is still last and takes the copies back.
        assert!(inline_still_last(5, 5, false, false));
        // Nothing waits: nothing to take; the copies go there as before.
        assert!(!absorbs_trailing(false, false, 5, 5));
        // A list was put in behind it: it is no longer the end.
        assert!(!absorbs_trailing(false, true, 5, 6));
        // A title list left open takes the maintenance itself.
        assert!(!absorbs_trailing(true, true, 5, 5));
    }

    #[test]
    fn an_inlined_value_write_list_ends_the_submission_in_one_group() {
        // The submission's group ends (`ends`) as `crate::host` keeps them:
        // a mark at the list's end is dropped when it is the last list.
        let groups = |lists: usize, ends: &[usize]| {
            let kept: Vec<usize> = ends.iter().copied().filter(|&e| e < lists).collect();
            kept.len() + 1
        };
        // Before: [title .. value write | copies back], two calls and signals.
        assert_eq!(groups(4, &[3]), 2);
        // Inline: the copies at the write list's tail, one call and signal.
        assert_eq!(groups(3, &[3]), 1);
    }

    #[test]
    fn copies_sharing_a_source_keep_all_destinations_and_one_bracket() {
        let a = Arc::new(1);
        let b = Arc::new(1);
        for n in [2, 8, 9, 64] {
            let work: Vec<_> = (0..n).map(|i| (i, if i == 1 { b.clone() } else { a.clone() })).collect();
            let sources: Vec<_> = unique_sources(&work).collect();
            assert_eq!(sources.len(), 2);
            assert!(Arc::ptr_eq(sources[0], &a) && Arc::ptr_eq(sources[1], &b));
            assert_eq!(work.len(), n);
        }
    }
}
