//! `LARP_OBJECT_DIRECT` (on by default, `0|off|false|no` turns it off;
//! verified with no issue across 25+ open-world runs; LarpCity #5707, after Nipeno's
//! `RicerBoy/DropItLikeItsHot#289` design): a buffer object's copy in card
//! memory the CPU maps (`Shadow::uploaded_copy`), and the whole object
//! written there in place at first use and at a write lock's close, where
//! that is as safe as the queued upload it replaces. First use adapted from
//! ka1qux/clancy-larp b7352bf0, retaining the cut and copy guards here.
//!
//! The rule is the fed heap's (`crate::heapfeed::direct_may_write`), with
//! the object as its one stripe: the newest submission whose take of the
//! queued uploads (`owned_sends`) took an upload of the copy, or pending
//! while one waits for a take; and the first submission that can see the
//! newest write in place, numbered by the host submissions' cut
//! (`crate::heapfeed::direct_cut`). A close's upload is queued as before
//! while a queued upload of the copy has not run, while a submission in
//! flight is the first to see the copy's newest write in place, or while a
//! cut submission has not been handed to the card yet (`post_cut`). The
//! decision is made under `OWNED_SENDS` (so in order with the uploads queued
//! around it); each write enters the shared epoch under it too, and the
//! bytes are written under the copy's own lock with `OWNED_SENDS` let go,
//! before returning from the first lookup or close. `heapfeed::cut` waits
//! for the epoch, bumping it under the same lock, so it cannot miss an
//! in-flight write.
//!
//! A full-object close may replace the same object's untaken snapshot.
//! Both are ahead of exactly the same lists. If all earlier cuts and the
//! previous copy have retired, remove that snapshot and reserve the newer
//! write in place. Otherwise overwrite only its private staging slice.
//! Large blocked closes keep bounded CPU snapshots to trim identical
//! tails, never narrowing the object's reader or prior-copy exclusion.
//! The take waits for those stores outside the global send lock.
//!
//! PCIe safety: the copy's mapping is write-combined card memory. It is only
//! ever written (title memory is read beside it, never the card back, not
//! even by diagnostics: [`check`] excludes direct objects from every
//! read-back path). The write-combining drain after the bytes land is an
//! `SFENCE` on x86-64 (cheaper than a full `SeqCst` fence); other
//! architectures keep the `SeqCst` fence.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

use super::{OWNED_SENDS, Sends, Shadow};

/// `LARP_OBJECT_WATCH`: under an open write lock only what was written is read.
mod watched;

/// A copy's mark while an upload of it waits for a take.
const PENDING: u64 = u64::MAX;

/// What a buffer object's copy in card memory the CPU maps has.
pub(super) struct Direct {
    /// Where the CPU maps the copy's buffer (`len` bytes at least).
    map: usize,
    /// The newest submission whose take took an upload of the copy
    /// ([`PENDING`] while one waits), and the first one that can see its
    /// newest write in place.
    marks: [AtomicU64; 2],
    /// Held while bytes are written in place (and by the check), so two
    /// closes write in turn. Acquire OWNED_SENDS first. A writer that
    /// already holds this lock may only try OWNED_SENDS without waiting.
    lock: Mutex<Staged>,
    #[cfg(feature = "diagnostics")]
    watched: std::sync::atomic::AtomicBool,
}

/// Data and prior are valid only while COPY is PENDING. The queued
/// OwnedSend owns the mapping and the take waits for the writer lock.
#[derive(Default)]
struct Staged {
    data: usize,
    prior: u64,
    snapshots: Option<Snapshots>,
    /// Back off on streaming objects where even the last page changes.
    misses: u8,
    /// The write watch's asking the snapshot holds all writes up to
    /// ([`watched`]).
    asked: u64,
}

// Only large objects with a fallback history pay for a comparison. Both buffers are
// ordinary RAM, charged together, reused under the writer lock. No reads
// from either the upload slice or the BAR, even on an allocation miss.
const LARGE: u64 = 256 << 10;
const CACHE_LIMIT: u64 = 64 << 20;
static CACHE_BYTES: AtomicU64 = AtomicU64::new(0);

/// `LARP_OBJECT_BLOCKS` (default on; `0` / `off` / `false` / `no` turns it off):
/// title memory is compared with the snapshot where it lies, one [`BLOCK`]
/// after the other ([`Snapshots::look`]), not first copied beside it whole.
/// The rings the title keeps locked are captured at each submission that uses
/// them, and nearly all their bytes are the same each time.
fn by_blocks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_OBJECT_BLOCKS"))
}

/// Where a block changed or cannot be compared in place, its copy, its title
/// memory and its part of the snapshot fit a first level cache together.
const BLOCK: usize = 16 << 10;

struct Snapshots {
    previous: Box<[u8]>,
    /// The whole object, or one block of it ([`by_blocks`]).
    next: Box<[u8]>,
    valid: bool,
    /// Where the object lies in title memory; 0 before a capture.
    title: usize,
}

impl Snapshots {
    fn new(len: u64) -> Option<Self> {
        Self::with(len, if by_blocks() { BLOCK as u64 } else { len })
    }

    fn with(len: u64, beside: u64) -> Option<Self> {
        if !(LARGE..=8 << 20).contains(&len) {
            return None;
        }
        let both = len + beside;
        CACHE_BYTES.fetch_update(Relaxed, Relaxed, |n| (n + both <= CACHE_LIMIT).then_some(n + both)).ok()?;
        Some(Self {
            previous: vec![0; len as usize].into_boxed_slice(),
            next: vec![0; beside as usize].into_boxed_slice(),
            valid: false,
            title: 0,
        })
    }

    /// Brings `previous` up to title memory as it is now and returns the end
    /// of what changed. `read` reads at an offset, false if a page is not
    /// readable: the object is then zeros.
    fn update(&mut self, mut read: impl FnMut(usize, &mut [u8]) -> bool) -> usize {
        if self.next.len() == self.previous.len() {
            if !read(0, &mut self.next) {
                self.next.fill(0);
            }
            return self.advance();
        }
        if self.valid && let Some(end) = self.look(&mut read) {
            return end;
        }
        if !read(0, &mut self.previous) {
            self.previous.fill(0);
        }
        self.valid = true;
        self.previous.len()
    }

    /// [`Self::advance`] block by block: an equal block is compared where it
    /// lies in title memory and copied nowhere. `None` where title memory is
    /// not readable.
    fn look(&mut self, read: &mut impl FnMut(usize, &mut [u8]) -> bool) -> Option<usize> {
        let mut end = self.previous.len();
        while end != 0 {
            let start = (end - 1) & !(BLOCK - 1);
            let before = &mut self.previous[start..end];
            if crate::safecopy::same((self.title + start) as *const u8, before) {
                BYTES[ALIKE].fetch_add(before.len() as u64, Relaxed);
                end = start;
                continue;
            }
            let now = &mut self.next[..end - start];
            if !read(start, now) {
                return None;
            }
            let mut changed = now.len();
            while changed != 0 {
                let page = (changed - 1) & !4095;
                if now[page..changed] != before[page..changed] {
                    before[..changed].copy_from_slice(&now[..changed]);
                    return read(0, &mut self.previous[..start]).then_some(start + changed);
                }
                changed = page;
            }
            end = start;
        }
        Some(0)
    }

    /// The host copies from offset zero. Compare from the high end and
    /// stop at the first differing block. Include the full block so the
    /// last partial cache line cannot be lost.
    fn advance(&mut self) -> usize {
        let mut end = self.next.len();
        if self.valid {
            while end != 0 {
                let start = (end - 1) & !4095;
                if self.next[start..end] != self.previous[start..end] {
                    break;
                }
                end = start;
            }
        }
        std::mem::swap(&mut self.previous, &mut self.next);
        self.valid = true;
        end
    }
}

impl Drop for Snapshots {
    fn drop(&mut self) {
        CACHE_BYTES.fetch_sub((self.previous.len() + self.next.len()) as u64, Relaxed);
    }
}

impl Staged {
    /// Repeatedly missing on streaming data should not permanently take
    /// the cache budget away from sparse updates. Skip the next 32 closes.
    fn cache(&mut self, len: u64) -> bool {
        if self.misses >= 4 {
            self.misses += 1;
            if self.misses == 36 {
                self.misses = 0;
            }
            return false;
        }
        if self.snapshots.is_none() {
            self.snapshots = Snapshots::new(len);
        }
        self.snapshots.is_some()
    }

    fn capture(&mut self, object: &crate::bufobj::Object, why: crate::bufobj::Sent) -> usize {
        let cache = self.snapshots.as_mut().unwrap();
        cache.title = object.start;
        let valid = cache.valid;
        let len = cache.previous.len();
        let end = cache.update(|at, into| {
            let read = crate::host::read_title((object.start + at) as *const u8, into);
            // (A block that cannot be read has the whole object read again.)
            if !read && into.len() == len {
                super::unreadable(object.start as u64, len as u64);
            }
            read
        });
        // Ordinary cached memory. Diagnostics can hash this exact snapshot.
        crate::bufobj::sent(object, why, &cache.previous);
        if end < object.len {
            self.misses = 0;
        } else if valid {
            self.misses += 1;
        }
        end
    }

    fn release_streaming(&mut self) {
        if self.misses >= 4 {
            self.snapshots = None;
        }
    }
}

impl Direct {
    /// Pending cannot change while the caller holds OWNED_SENDS.
    #[inline]
    fn pending(&self) -> bool {
        self.marks[0].load(Relaxed) == PENDING
    }

    pub(super) fn new(map: *mut u8) -> Direct {
        Direct {
            map: map as usize,
            marks: [AtomicU64::new(0), AtomicU64::new(0)],
            lock: Mutex::new(Staged::default()),
            #[cfg(feature = "diagnostics")]
            watched: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Contended writers and the drain wait only with OWNED_SENDS released.
    fn lock(&self) -> MutexGuard<'_, Staged> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    // Never wait for title reads while holding up unrelated sends or a cut.
    // A busy writer has not granted us a reservation or an epoch yet.
    fn try_write(&self) -> Option<MutexGuard<'_, Staged>> {
        match self.lock.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Under OWNED_SENDS and the writer lock. Execution and completion
    /// can advance independently, but all mark changes require OWNED_SENDS.
    /// Give a transient collision one fresh snapshot before staging. A
    /// pending copy cannot be taken while we hold the lock.
    fn reserve_now(&self, mut snapshot: impl FnMut() -> (u64, u64, bool)) -> bool {
        let copy = self.marks[0].load(Relaxed);
        if copy == PENDING {
            return false;
        }
        let direct = self.marks[1].load(Relaxed);
        for _ in 0..2 {
            let (finished, cut, post_cut) = snapshot();
            if !post_cut && crate::heapfeed::direct_may_write(copy, direct, finished, cut) {
                if direct <= cut {
                    self.marks[1].store(cut + 1, Relaxed);
                }
                return true;
            }
        }
        false
    }

    // Only a whole-object replacement can cancel an untaken send. Even
    // with all previous cuts retired, an earlier drain of this submission
    // may already have taken a copy. Its mark must also have landed.
    fn replace_now(&self, staged: &Staged, (finished, cut, post_cut): (u64, u64, bool)) -> bool {
        if !self.pending() || post_cut || cut > finished
            || !crate::heapfeed::direct_may_write(staged.prior, self.marks[1].load(Relaxed), finished, cut)
        {
            return false;
        }
        self.marks[0].store(staged.prior, Relaxed);
        self.marks[1].store(cut + 1, Relaxed);
        true
    }
}

/// `LARP_OBJECT_DIRECT`: since the last line, closes written in place
/// (count, bytes), and queued instead because the marks did not allow it
/// (count, bytes), then earlier snapshots superseded before the take.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

// Exclusive reasons at the last failed reservation, in priority order.
const PENDING_SEND: usize = 0;
const POST_CUT: usize = 1;
const COPY_BUSY: usize = 2;
const DIRECT_BUSY: usize = 3;
const RECOVERED: usize = 4;
const SENT: usize = 5;
const TRIMMED: usize = 6;
/// Unchanged, seen in title memory ([`Snapshots::look`]).
const ALIKE: usize = 7;
static BYTES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn snapshot() -> (u64, u64, bool) {
    let cut = crate::heapfeed::direct_cut();
    let post_cut = crate::heapfeed::post_cut();
    (crate::heapfeed::direct_finished(), cut, post_cut)
}

/// Submission `number` took the queued uploads, `shadow`'s among them
/// (under `OWNED_SENDS`; a take empties the list).
pub(super) fn taken(send: &super::OwnedSend, number: u64) {
    if let Some(d) = &send.copy.object_direct {
        // Even an entirely identical snapshot holds the reader mark.
        d.marks[0].store(number, Relaxed);
        BYTES[SENT].fetch_add(send.len, Relaxed);
        if send.len < send.copy.len {
            BYTES[TRIMMED].fetch_add(send.copy.len - send.len, Relaxed);
        }
    }
}

/// Under OWNED_SENDS the take has already marked this object taken.
/// The writer can finish independently, with no need for OWNED_SENDS.
pub(super) fn wait_staged(shadow: &Shadow) {
    if let Some(d) = &shadow.object_direct {
        drop(d.lock());
    }
}

/// A write reserved before the table publishes a new copy, or at close.
/// A cut cannot pass the reservation until the mapped stores have drained.
pub(super) struct Write<'a> {
    shadow: &'a Arc<Shadow>,
    object: &'a crate::bufobj::Object,
    direct: &'a Direct,
    why: crate::bufobj::Sent,
    writing: MutexGuard<'a, Staged>,
    epoch: u64,
}

/// First use reserves before publication. Drop the guard on refusal:
/// lookup must revalidate the table entry before it can stage the bytes.
pub(super) fn first(shadow: &Arc<Shadow>) -> Option<Write<'_>> {
    reserve(shadow, shadow.object_direct.as_deref()?, crate::bufobj::Sent::First).ok()
}

/// With private allocation outside both locks, retry every guard after
/// allocation. A take, a close or GPU progress may have intervened.
pub(super) fn close(shadow: &Arc<Shadow>, direct: &Direct) {
    let mut made = None;
    loop {
        let (mut sends, writing, reason) = match reserve(shadow, direct, crate::bufobj::Sent::Close) {
            Ok(write) => return write.finish(),
            Err(held) => held,
        };
        let piece = if reason == PENDING_SEND {
            None
        } else {
            match sends.staging.cut_from(shadow.len, &mut made) {
                Ok(piece) => Some(piece),
                Err(want) => {
                    drop(writing);
                    drop(sends);
                    drop(made.take());
                    let Some(buffer) = want.make_for_close() else { return super::no_upload(shadow) };
                    made = Some(buffer);
                    continue;
                }
            }
        };
        if stage(shadow, direct, sends, writing, piece, crate::bufobj::Sent::Close) {
            COUNTS[2].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(shadow.len, Relaxed);
            BYTES[reason].fetch_add(shadow.len, Relaxed);
        }
        return;
    }
}

/// The send lock was acquired before publishing this new copy. No other
/// writer can have acquired the private lock yet.
pub(super) fn stage_first(
    shadow: &Arc<Shadow>, direct: &Direct, sends: MutexGuard<'static, Sends>, piece: crate::staging::Piece,
) {
    let writing = direct.try_write().expect("unpublished mapped copy");
    stage(shadow, direct, sends, writing, Some(piece), crate::bufobj::Sent::First);
}

fn coalesced(len: u64) {
    COUNTS[4].fetch_add(1, Relaxed);
    COUNTS[5].fetch_add(len, Relaxed);
}

fn pending_index(sends: &Sends, shadow: &Arc<Shadow>) -> usize {
    sends.sends.iter().rposition(|s| Arc::ptr_eq(&s.copy, shadow)).expect("pending upload")
}

fn cancel(sends: &mut Sends, shadow: &Arc<Shadow>) -> super::OwnedSend {
    let index = pending_index(sends, shadow);
    let send = sends.sends.remove(index);
    sends.staging.taken(send.arena, 0);
    super::OWNED_WAITING.store(!sends.sends.is_empty(), std::sync::atomic::Ordering::Release);
    send
}

fn stage(
    shadow: &Arc<Shadow>, direct: &Direct, mut sends: MutexGuard<'static, Sends>,
    mut writing: MutexGuard<'_, Staged>, piece: Option<crate::staging::Piece>, why: crate::bufobj::Sent,
) -> bool {
    let len = shadow.len;
    let mut prefix = 0;
    if let Some(crate::staging::Piece { buffer: upload, offset, data, arena }) = piece {
        debug_assert!(!direct.pending());
        sends.sends.push(super::OwnedSend { copy: shadow.clone(), upload, offset, len, arena });
        writing.data = data as usize;
        writing.prior = direct.marks[0].swap(PENDING, Relaxed);
        super::OWNED_WAITING.store(true, std::sync::atomic::Ordering::Release);
    } else {
        debug_assert!(direct.pending());
        coalesced(len);
        if len >= LARGE {
            // Until the new comparison commits, a concurrent take must
            // see a full send and the writer must initialize it whole.
            let index = pending_index(&sends, shadow);
            prefix = std::mem::replace(&mut sends.sends[index].len, len);
        }
    }
    drop(sends);
    let object = shadow.uploaded.as_deref().unwrap();
    if len >= LARGE && matches!(why, crate::bufobj::Sent::Close) && object.in_class() && writing.cache(len) {
        // Replace the old spin retry with useful work. The take can
        // proceed during the title read, but waits before submitting.
        let changed = writing.capture_watched(object, why) as u64;
        let mut bytes = len;
        // Never block in reverse lock order. If the take won, finish
        // the original full upload. No other close can have restaged
        // the object while we own its writer lock.
        if let Ok(mut sends) = OWNED_SENDS.try_lock() && direct.pending() {
            if direct.replace_now(&writing, snapshot()) {
                let cancelled = cancel(&mut sends, shadow);
                let epoch = crate::heapfeed::direct_write_enter(1);
                drop(sends);
                drop(cancelled);
                let write = Write { shadow, object, direct, why, writing, epoch };
                write.finish_captured();
                return false;
            }
            // A replacement must preserve the previous pending
            // prefix, including a full first upload. The remainder
            // matches the last ordered send byte for byte.
            if changed < len && object.in_class() {
                let index = pending_index(&sends, shadow);
                sends.sends[index].len = prefix.max(changed);
                bytes = changed;
            }
        }
        // SAFETY: this is the full private piece even when its send
        // was shortened. A take waits for the writer before reuse.
        let src = &writing.snapshots.as_ref().unwrap().previous;
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), writing.data as *mut u8, bytes as usize) };
        drain_stores();
        writing.release_streaming();
        return true;
    }
    if let Some(cache) = &mut writing.snapshots {
        cache.valid = false;
    }
    // SAFETY: the pending full-size slice is unique to this object. Its
    // writer lock excludes replacement and the take waits on that lock
    // before submitting or releasing the piece.
    let into = unsafe { std::slice::from_raw_parts_mut(writing.data as *mut u8, len as usize) };
    super::write_object(object, why, into);
    drain_stores();
    true
}

fn drain_stores() {
    // Drain WC stores before a different CPU can reuse or submit this slice.
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SFENCE only orders this processor's stores.
    unsafe { std::arch::x86_64::_mm_sfence() };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

fn reserve<'a>(
    shadow: &'a Arc<Shadow>, direct: &'a Direct, why: crate::bufobj::Sent,
) -> Result<Write<'a>, (MutexGuard<'static, Sends>, MutexGuard<'a, Staged>, usize)> {
    let object = shadow.uploaded.as_deref().expect("direct buffer object");
    loop {
        let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut writing) = direct.try_write() else {
            drop(sends);
            // Never wait for a writer while blocking a cut. Revalidate
            // both marks after reacquiring the locks in their usual order.
            drop(direct.lock());
            continue;
        };
        let mut cancelled = None;
        let mut last = (0, 0, false);
        if direct.pending() {
            if !direct.replace_now(&writing, snapshot()) {
                return Err((sends, writing, PENDING_SEND));
            }
            // Exactly one pending send per mapped object. Preserve the
            // order of every other send and drop the buffer unlocked.
            let send = cancel(&mut sends, shadow);
            // The reference includes pending bytes that may never reach
            // the mapping. The next capture must initialize it whole.
            if let Some(cache) = &mut writing.snapshots {
                cache.valid = false;
            }
            coalesced(shadow.len);
            cancelled = Some(send);
        } else if !direct.reserve_now(|| {
            last = snapshot();
            last
        }) {
            let reason = if last.2 {
                POST_CUT
            } else if direct.marks[0].load(Relaxed) > last.0 {
                COPY_BUSY
            } else {
                DIRECT_BUSY
            };
            return Err((sends, writing, reason));
        }
        let epoch = crate::heapfeed::direct_write_enter(1);
        drop(sends);
        drop(cancelled);
        return Ok(Write { shadow, object, direct, why, writing, epoch });
    }
}

impl Write<'_> {
    fn finish_captured(self) {
        BYTES[RECOVERED].fetch_add(self.shadow.len, Relaxed);
        // A cancelled pending prefix may not have reached the card yet.
        self.store(true);
    }

    /// No table or send lock is held over the title read.
    pub(super) fn finish(self) {
        self.store(false);
    }

    fn store(mut self, captured: bool) {
        #[cfg(feature = "diagnostics")]
        if !self.direct.watched.load(Relaxed) {
            check::written(self.shadow);
            self.direct.watched.store(true, Relaxed);
        }
        // SAFETY: the copy is mapped whole and held alive by shadow.
        // The per-copy lock excludes any overlapping writes.
        let into = unsafe { std::slice::from_raw_parts_mut(self.direct.map as *mut u8, self.shadow.len as usize) };
        if self.writing.snapshots.is_some() {
            // A fresh reservation proved the previous upload landed.
            // Cancellation invalidates the reference above or arrives
            // with an already captured snapshot that must land whole.
            let end = if captured {
                into.len()
            } else {
                let changed = self.writing.capture_watched(self.object, self.why);
                if self.object.in_class() { changed } else { into.len() }
            };
            into[..end].copy_from_slice(&self.writing.snapshots.as_ref().unwrap().previous[..end]);
            self.writing.release_streaming();
        } else {
            debug_assert!(!captured);
            super::write_object(self.object, self.why, into);
        }
        if matches!(self.why, crate::bufobj::Sent::Close) {
            COUNTS[0].fetch_add(1, Relaxed);
            COUNTS[1].fetch_add(self.shadow.len, Relaxed);
        }
    }
}

impl Drop for Write<'_> {
    fn drop(&mut self) {
        // Drain write-combined stores before letting the next writer in.
        crate::heapfeed::direct_write_done(self.epoch, 1);
    }
}

/// Diagnostics, `LARP_OBJECT_DIRECT`: buffer objects' copies written in
/// place. Never reads the card back: the copies sit in write-combined card
/// memory, and a CPU read of them would crawl over PCIe, so direct objects
/// are excluded from every read-back and only their guard conditions are
/// re-checked here. Up to [`check::EACH`] copies a submission, in turn.
#[cfg(feature = "diagnostics")]
pub(crate) mod check {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Mutex, Weak};

    use super::Shadow;

    /// Copies written in place checked a submission at most.
    pub(crate) const EACH: usize = 16;

    /// Registered once per mapping under its writer lock.
    static COPIES: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());
    static NEXT: AtomicU64 = AtomicU64::new(0);
    /// Since the last line: re-checked, passed over (a lock open, left, or an
    /// upload pending); direct copies are never read back over PCIe.
    static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    /// `shadow` was written in place: watched from now on.
    pub(super) fn written(shadow: &Arc<Shadow>) {
        let mut copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
        if copies.len() == copies.capacity() {
            copies.retain(|w| w.strong_count() > 0);
        }
        copies.push(Arc::downgrade(shadow));
    }

    /// At a submission: the next copies' guard conditions re-checked. The
    /// card's bytes are deliberately NOT read: write-combined card memory
    /// must never be read back over PCIe ([`super`]).
    pub(crate) fn sweep() {
        let picked: smallvec::SmallVec<[Arc<Shadow>; EACH]> = {
            // A registration may be pruning the list. Retry next sweep.
            let copies = match COPIES.try_lock() {
                Ok(copies) => copies,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return,
            };
            if copies.is_empty() {
                return;
            }
            let from = NEXT.fetch_add(EACH as u64, Relaxed) as usize;
            (0..EACH.min(copies.len())).filter_map(|k| copies[(from + k) % copies.len()].upgrade()).collect()
        };
        let finished = crate::host::finished();
        for copy in picked {
            let (Some(object), Some(d)) = (&copy.uploaded, &copy.object_direct) else { continue };
            let Some(_writing) = d.try_write() else {
                COUNTS[1].fetch_add(1, Relaxed);
                continue;
            };
            let pending = d.marks[0].load(Relaxed) > finished;
            // Under its lock, so a close writing in place meanwhile is
            // ordered against this look: the guards it decided by still hold.
            if object.lock_open() || !object.in_class() || pending {
                COUNTS[1].fetch_add(1, Relaxed);
                continue;
            }
            COUNTS[0].fetch_add(1, Relaxed);
        }
    }

    /// The line, since the last one.
    pub(super) fn line() {
        let [checked, passed] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
        if checked + passed > 0 {
            tracing::debug!(
                "buffer objects' copies written in place (LARP_OBJECT_DIRECT): {checked} re-checked, \
                 {passed} passed over (busy, a lock open, left the class or an upload pending); never read back over PCIe"
            );
        }
    }
}

/// `LARP_OBJECT_DIRECT`'s line with the frame line, when in use.
pub(crate) fn line(frames: f64) {
    if !crate::bufobj::direct_wanted() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    check::line();
    watched::line(frames);
    let c: [u64; 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let all = c[0] + c[2];
    let mb = BYTES.each_ref().map(|b| b.swap(0, Relaxed) as f64 / 1e6 / frames);
    tracing::info!(
        "buffer objects written in place at their closes (LARP_OBJECT_DIRECT) per frame: {:.1} ({:.2} MB); queued \
         instead, an upload pending or a submission in flight saw it {:.1} ({:.2} MB); {:.1} % in place; \
         superseded before submission {:.1} ({:.2} MB); queued MB by guard: pending {:.2}, post-cut {:.2}, \
         copy {:.2}, direct {:.2}; direct after large retry {:.2} MB; actual sends including first use {:.2} MB, \
         identical tails omitted {:.2} MB; unchanged, seen in title memory (LARP_OBJECT_BLOCKS) {:.2} MB",
        c[0] as f64 / frames,
        c[1] as f64 / 1e6 / frames,
        c[2] as f64 / frames,
        c[3] as f64 / 1e6 / frames,
        if all == 0 { 0.0 } else { 100.0 * c[0] as f64 / all as f64 },
        c[4] as f64 / frames,
        c[5] as f64 / 1e6 / frames,
        mb[PENDING_SEND], mb[POST_CUT], mb[COPY_BUSY], mb[DIRECT_BUSY], mb[RECOVERED],
        mb[SENT], mb[TRIMMED], mb[ALIKE],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_tails_require_exact_equality_and_a_valid_predecessor() {
        assert!(Snapshots::new(LARGE - 1).is_none());
        assert!(Snapshots::new((8 << 20) + 1).is_none());
        let n = LARGE as usize + 7;
        let mut cache = Snapshots::with(n as u64, n as u64).unwrap();
        assert_eq!(cache.advance(), n);
        assert_eq!(cache.advance(), 0);
        for (at, end) in [(4095, 4096), (4096, 8192), (n - 1, n)] {
            cache.next.copy_from_slice(&cache.previous);
            cache.next[at] ^= 1;
            assert_eq!(cache.advance(), end);
        }
        cache.valid = false;
        cache.next.copy_from_slice(&cache.previous);
        assert_eq!(cache.advance(), n);
    }

    #[test]
    fn streaming_misses_release_the_cache_and_back_off_before_retrying() {
        let n = LARGE as usize;
        let mut title = vec![0u8; n];
        let object = crate::bufobj::Object::new(
            title.as_ptr() as usize, n, 0, 0, crate::bufobj::Heap::Coherent, false, false,
        );
        let mut staged = Staged::default();
        for i in 0..=4 {
            assert!(staged.cache(LARGE));
            title[n - 1] = i;
            assert_eq!(staged.capture(&object, crate::bufobj::Sent::Close), n);
            assert_eq!(staged.snapshots.as_ref().unwrap().previous.as_ref(), title);
            staged.release_streaming();
        }
        assert!(staged.snapshots.is_none());
        for _ in 0..32 {
            assert!(!staged.cache(LARGE));
        }
        assert!(staged.cache(LARGE));
        assert_eq!(staged.capture(&object, crate::bufobj::Sent::Close), n);
        assert_eq!(staged.capture(&object, crate::bufobj::Sent::Close), 0);
    }

    #[test]
    fn pending_prefix_accumulates_changes_across_replacements_and_two_drains() {
        let n = LARGE as usize;
        for beside in [n, BLOCK] {
            let mut cache = Snapshots::with(n as u64, beside as u64).unwrap();
            let mut card = vec![0; n];
            let mut title = vec![37; n];
            for changes in [vec![0], vec![16384, 7, 7], vec![2, 3, n - 1], vec![]] {
                let mut upload = vec![0xee; n];
                let mut prefix = 0;
                for at in changes.into_iter().map(Some).chain([None]) {
                    if let Some(i) = at { title[i] ^= 1; }
                    let changed = cache.update(from(&title));
                    upload[..changed].copy_from_slice(&cache.previous[..changed]);
                    prefix = prefix.max(changed);
                }
                card[..prefix].copy_from_slice(&upload[..prefix]);
                assert_eq!(card, title);
            }
        }
    }

    /// Title memory with every page readable, for [`Snapshots::update`].
    fn from(title: &[u8]) -> impl FnMut(usize, &mut [u8]) -> bool + '_ {
        |at, into| {
            into.copy_from_slice(&title[at..at + into.len()]);
            true
        }
    }

    /// Block by block, a capture finds the same end and leaves the same
    /// bytes as with the whole object copied beside, wherever bytes change.
    #[test]
    fn blocks_find_what_the_whole_copy_finds() {
        let n = LARGE as usize + 5000;
        let mut whole = Snapshots::with(n as u64, n as u64).unwrap();
        let mut blocks = Snapshots::with(n as u64, BLOCK as u64).unwrap();
        let mut title = vec![0u8; n];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |below: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below as u64) as usize
        };
        let edges = [0, 4095, 4096, BLOCK - 1, BLOCK, n - 5000, n - 5001, n / BLOCK * BLOCK, n / 4096 * 4096, n - 1];
        for turn in 0..400 {
            // No change, one of the edges, or some bytes anywhere.
            match turn % 4 {
                0 => {}
                1 => title[edges[random(edges.len())]] ^= 1,
                _ => {
                    for _ in 0..=random(3) {
                        title[random(n)] ^= 1 << random(8);
                    }
                }
            }
            if turn % 50 == 49 {
                whole.valid = false;
                blocks.valid = false;
            }
            assert_eq!(whole.update(from(&title)), blocks.update(from(&title)), "turn {turn}");
            assert!(*whole.previous == *title && *blocks.previous == *title, "turn {turn}");
        }
    }

    /// The same in memory that can be compared where it lies.
    #[test]
    fn blocks_compared_in_title_memory_find_the_same() {
        let n = LARGE as usize + 5000;
        // Never given back: such a heap is known for the rest of the run.
        let title: &'static mut [u8] = vec![7u8; n].leak();
        crate::regions::reserved(title.as_ptr() as usize, n, 0x3000, 0x183, 0x22004, false);
        let mut cache = Snapshots::with(n as u64, BLOCK as u64).unwrap();
        cache.title = title.as_ptr() as usize;
        assert_eq!(cache.update(from(title)), n);
        for at in [None, Some(0), Some(4095), Some(BLOCK), Some(n - 5000), Some(n - 1), None] {
            if let Some(at) = at {
                title[at] ^= 1;
            }
            let mut reads = 0;
            let end = cache.update(|start, into| {
                reads += 1;
                from(title)(start, into)
            });
            assert_eq!(end, at.map_or(0, |at| ((at & !4095) + 4096).min(n)), "{at:?}");
            assert!(*cache.previous == *title, "{at:?}");
            if at.is_none() && std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(reads, 0);
            }
        }
    }

    /// A page that cannot be read makes the object zeros and sends it whole,
    /// wherever the page lies and whatever changed above it.
    #[test]
    fn blocks_read_an_unreadable_object_as_zeros() {
        let n = LARGE as usize;
        for bad in [0, 5 * BLOCK + 9, n - 1] {
            for touched in [None, Some(6 * BLOCK), Some(n - 1)] {
                let mut title = vec![7u8; n];
                let mut cache = Snapshots::with(n as u64, BLOCK as u64).unwrap();
                assert_eq!(cache.update(from(&title)), n);
                assert_eq!(cache.update(from(&title)), 0);
                if let Some(at) = touched {
                    title[at] ^= 1;
                }
                let end = cache.update(|at, into| {
                    into.copy_from_slice(&title[at..at + into.len()]);
                    !(at..at + into.len()).contains(&bad)
                });
                assert_eq!(end, n);
                assert!(cache.previous.iter().all(|&b| b == 0));
                assert_eq!(cache.update(from(&title)), n);
                assert!(*cache.previous == *title);
            }
        }
    }

    #[test]
    fn replacement_needs_the_untaken_snapshot_and_all_prior_work_retired() {
        let mut byte = 0u8;
        let direct = Direct::new(&raw mut byte);
        let mut staged = direct.lock();
        staged.prior = 9;
        direct.marks[0].store(PENDING, Relaxed);
        direct.marks[1].store(8, Relaxed);
        for state in [(9, 9, true), (9, 10, false), (8, 8, false), (7, 8, false)] {
            assert!(!direct.replace_now(&staged, state));
            assert!(direct.pending());
            assert_eq!(direct.marks[1].load(Relaxed), 8);
        }
        assert!(direct.replace_now(&staged, (9, 9, false)));
        assert_eq!(direct.marks[0].load(Relaxed), 9);
        assert_eq!(direct.marks[1].load(Relaxed), 10);
        assert!(!direct.replace_now(&staged, (10, 10, false)));
        assert!(!direct.reserve_now(|| (9, 10, false)));
    }

    #[test]
    fn take_while_staging_blocks_replacement_even_after_writer_unlocks() {
        let mut byte = 0u8;
        let direct = Direct::new(&raw mut byte);
        let mut staged = direct.lock();
        staged.prior = 4;
        direct.marks[0].store(PENDING, Relaxed);
        std::thread::scope(|scope| {
            let drain = scope.spawn(|| {
                direct.marks[0].store(6, Relaxed);
                assert!(direct.try_write().is_none());
            });
            drain.join().unwrap();
        });
        drop(staged);
        let writer = direct.lock();
        assert!(!direct.replace_now(&writer, (5, 5, false)));
        assert!(!direct.reserve_now(|| (5, 5, false)));
        assert!(direct.reserve_now(|| (6, 6, false)));
    }

    /// On by default, off by name (`crate::bufobj::direct_wanted`, which
    /// gates every object's mapped copy and this module's line).
    #[test]
    fn object_direct_is_on_by_default_and_keeps_its_opt_out() {
        let asked = std::env::var("LARP_OBJECT_DIRECT").ok();
        let off = asked
            .as_deref()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        assert_eq!(crate::bufobj::direct_wanted(), !off);
        if asked.is_none() {
            assert!(crate::bufobj::direct_wanted(), "unset: on");
        }
    }

    #[test]
    fn pending_hint_never_grants_a_write_after_a_take() {
        let mut byte = 0u8;
        let direct = Direct::new(&raw mut byte);
        assert!(!direct.pending());
        direct.marks[0].store(PENDING, Relaxed);
        assert!(direct.pending());
        direct.marks[0].store(17, Relaxed);
        assert!(!direct.pending());
        let _writer = direct.try_write().unwrap();
        assert!(!direct.reserve_now(|| (16, 17, false)));
        assert!(!direct.reserve_now(|| (17, 17, true)));
        assert!(direct.reserve_now(|| (17, 17, false)));
    }

    #[test]
    fn mapped_first_write_serializes_closes_and_marks_the_next_cut() {
        let mut byte = 0u8;
        let direct = Direct::new(&raw mut byte);
        let first = direct.try_write().unwrap();
        assert!(direct.reserve_now(|| (8, 10, false)));
        assert_eq!(direct.marks[1].load(Relaxed), 11);
        assert!(direct.try_write().is_none());
        drop(first);
        // A later close before the cut can replace the same bytes. Once
        // the cut has seen them, the GPU must finish before the next one.
        let _writer = direct.try_write().unwrap();
        assert!(direct.reserve_now(|| (8, 10, false)));
        assert!(!direct.reserve_now(|| (10, 11, false)));
        assert!(direct.reserve_now(|| (11, 11, false)));
        assert_eq!(direct.marks[1].load(Relaxed), 12);
    }

    #[test]
    fn contended_writer_cannot_reuse_a_pre_cut_decision() {
        let mut byte = 0u8;
        let direct = Direct::new(&raw mut byte);
        let first = direct.try_write().unwrap();
        assert!(direct.reserve_now(|| (5, 5, false)));
        let busy = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(direct.try_write().is_none());
                busy.wait();
                drop(direct.lock());
                let _writer = direct.try_write().unwrap();
                assert!(!direct.reserve_now(|| (5, 6, false)));
                assert_eq!(direct.marks[1].load(Relaxed), 6);
            });
            busy.wait();
            drop(first);
        });
    }

    #[test]
    fn a_queued_copy_cannot_be_overtaken_when_the_writer_lock_opens() {
        let mut byte = 0u8;
        let direct = Direct::new(&raw mut byte);
        let gate = std::sync::Barrier::new(2);
        let first = direct.lock();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(direct.try_write().is_none());
                gate.wait();
                let _guard = direct.lock();
                assert!(!direct.reserve_now(|| unreachable!("a queued copy blocks the write")));
                assert_eq!(direct.marks[1].load(Relaxed), 0);
            });
            gate.wait();
            direct.marks[0].store(PENDING, Relaxed);
            drop(first);
        });
        direct.marks[0].store(9, Relaxed);
        let _guard = direct.lock();
        assert!(!direct.reserve_now(|| (8, 9, false)));
        assert!(direct.reserve_now(|| (9, 9, false)));
    }

    #[test]
    fn transient_collision_rechecks_every_guard_before_writing() {
        let mut byte = 0u8;
        let direct = Direct::new(&raw mut byte);
        let _writer = direct.try_write().unwrap();
        direct.marks[0].store(PENDING, Relaxed);
        assert!(!direct.reserve_now(|| unreachable!("pending under the send lock")));
        direct.marks[0].store(7, Relaxed);
        let mut progress = [(6, 7, false), (7, 7, false)].into_iter();
        assert!(direct.reserve_now(|| progress.next().unwrap()));
        assert_eq!(direct.marks[1].load(Relaxed), 8);
        for second in [(7, 8, false), (8, 9, true)] {
            let mut progress = [(7, 8, true), second].into_iter();
            assert!(!direct.reserve_now(|| progress.next().unwrap()));
            assert_eq!(direct.marks[1].load(Relaxed), 8);
        }
        let mut progress = [(8, 9, true), (8, 9, false)].into_iter();
        assert!(direct.reserve_now(|| progress.next().unwrap()));
        assert_eq!(direct.marks[1].load(Relaxed), 10);
    }

    #[test]
    fn mapped_first_write_falls_back_across_a_cut_or_queued_copy() {
        let mut byte = 0u8;
        let direct = Direct::new(&raw mut byte);
        let _writer = direct.try_write().unwrap();
        assert!(!direct.reserve_now(|| (4, 5, true)));
        direct.marks[0].store(PENDING, Relaxed);
        assert!(!direct.reserve_now(|| (5, 5, false)));
        direct.marks[0].store(6, Relaxed);
        assert!(!direct.reserve_now(|| (5, 6, false)));
        assert_eq!(direct.marks[1].load(Relaxed), 0);
        assert!(direct.reserve_now(|| (6, 6, false)));
    }
}
