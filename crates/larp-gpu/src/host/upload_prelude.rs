//! Uploads ahead of a submission's lists in its own `ExecuteCommandLists`
//! call, on the graphics queue, in place of lists on the copy queue
//! (`LARP_PRELUDE_UPLOADS`).
//!
//! On NVIDIA the copy queue and the graphics queue share one hardware queue.
//! A copy list then runs behind the graphics work already queued, not beside
//! it, and the submission behind the copies stands at its wait for them: in
//! the city on an RTX 4080 SUPER, a submission put behind the copy queue
//! began 0.25 ms after the list ahead of it had ended, one with no wait
//! 0.09 ms, 8 or 9 times a frame, though most had been sent 10 ms before.
//! Recorded here, the same copies run first in the call the submission makes
//! anyway, and nothing waits.
//!
//! What holds as on the copy queue:
//! - A drain's copies write disjoint bytes ([`copy_stream::prepare`]).
//! - A drain that writes bytes an earlier one wrote starts the next list, so
//!   the two are never copies of one list with no order between them.
//! - The lists go ahead of every other list of the call
//!   ([`PreludeSends::seal`]): a helper list that reads one of these buffers
//!   sees every upload of the submission, whichever was taken first.
//!
//! What is new: a destination's first copy promotes it from the common state
//! to the copy state, where it would stay to the end of the call. So each
//! drain ends by moving its destinations back, as the readback objects' list
//! does, and the lists behind promote them again for what they read. The
//! sources are upload memory, which has one state for good, and never a
//! destination.
//!
//! And a buffer written here may be written next by the copy queue (a drain
//! too large for this, a submission with no lists on the graphics queue).
//! The copy queue goes behind what was sent here first ([`UploadMark`]). The
//! other way nothing is needed: every graphics call goes behind the copy
//! queue's work ([`Host::behind_copies`]).
//!
//! Adapted from VODKA v0.9.0 (`8dfa9ed2`, `640814a3`, `6b7af0d6`,
//! GPL-3.0-or-later).

use super::*;

/// A drain of this much or more keeps the copy queue: a loading screen's or
/// a teleport's, not a frame of play's, and too long a stretch of copies for
/// the front of a submission's own call.
const BULK_BYTES: u64 = 32 << 20;

/// Whether uploads go ahead of the lists: `setting`
/// (`LARP_PRELUDE_UPLOADS`), else no.
fn asked(setting: Option<&str>) -> bool {
    setting.is_some_and(|v| ["1", "on", "true", "yes", "all"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)))
}

/// Whether a drain of `bytes` goes ahead of the lists. A bulk one keeps the
/// copy queue, but not once uploads that have not been sent are recorded
/// (`holds`): it may write bytes one of them wrote, and the copy queue would
/// run it first.
fn leads(holds: bool, bytes: u64) -> bool {
    holds || bytes < BULK_BYTES
}

/// Whether a graphics list can write a buffer in a heap of type `heap`
/// (`None`: a reserved buffer) and hand it on in the common state. Upload
/// and readback memory keep one state for good. A reserved buffer's
/// mappings go to the graphics queue when they are made and the list runs
/// there later, so the queue itself orders the two; not where the mappings
/// have to follow the copies (`tiles_after_copies`).
fn takes(heap: Option<D3D12_HEAP_TYPE>, tiles_after_copies: bool) -> bool {
    match heap {
        Some(D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK) => false,
        Some(_) => true,
        None => !tiles_after_copies,
    }
}

/// The type of the heap `buffer` lies in; `None` for a reserved buffer, for
/// which the query fails.
fn heap_type(buffer: &ID3D12Resource) -> Option<D3D12_HEAP_TYPE> {
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: a plain query of a live resource.
    unsafe { buffer.GetHeapProperties(Some(&mut heap), None) }.ok().map(|()| heap.Type)
}

/// What one list of an [`UploadPrelude`] holds, for the card's time by what
/// ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PreludeList {
    /// The fed heap's, buffer objects' and taken buffers' bytes.
    #[default]
    Uploads,
    /// Pieces' bytes ([`Host::pieces_send`]).
    Pieces,
}

/// The uploads recorded for one call (module comment).
pub(super) struct UploadPrelude<L = Small> {
    open: Option<L>,
    /// What the open list holds.
    kind: PreludeList,
    /// Lists ended at a drain that met their bytes, oldest first.
    ended: Vec<L>,
    /// Where the open list's copies write.
    written: copy_stream::Written,
    /// Per [`CopyClass`]: copies, bytes.
    counts: [u64; 2 * COPY_CLASSES],
}

impl<L> Default for UploadPrelude<L> {
    fn default() -> Self {
        Self {
            open: None,
            kind: PreludeList::default(),
            ended: Vec::new(),
            written: copy_stream::Written::default(),
            counts: [0; 2 * COPY_CLASSES],
        }
    }
}

impl<L> UploadPrelude<L> {
    /// Whether it holds a list not taken yet.
    pub(super) fn holds(&self) -> bool {
        self.open.is_some() || !self.ended.is_empty()
    }

    /// Records one drain of `n` uploads into a list of `kind`. `emit`
    /// records a copy (upload, destination offset, source offset, length)
    /// and says its class. `finish` ends the drain: it gets one upload per
    /// destination that was written.
    fn record_with(
        &mut self,
        kind: PreludeList,
        n: usize,
        upload: impl Fn(usize) -> copy_stream::Upload,
        open: impl FnOnce() -> L,
        mut emit: impl FnMut(&mut L, usize, u64, u64, u64) -> CopyClass,
        finish: impl FnOnce(&mut L, &[usize]),
    ) {
        let plan = copy_stream::prepare(n, &upload);
        if plan.is_empty() {
            return;
        }
        if self.open.is_some() && (self.kind != kind || self.written.meets(n, &upload)) {
            self.end_list();
        }
        self.kind = kind;
        let list = self.open.get_or_insert_with(open);
        // (destination, upload): a drain names few destinations, in runs.
        let mut written: smallvec::SmallVec<[(usize, usize); 8]> = smallvec::SmallVec::new();
        crate::submitzones::host(|| {
            plan.emit(&upload, |index, at, offset, len| {
                let class = emit(list, index, at, offset, len);
                self.counts[2 * class as usize] += 1;
                self.counts[2 * class as usize + 1] += len;
                let to = upload(index).to;
                if written.last().is_none_or(|&(last, _)| last != to) {
                    written.push((to, index));
                }
            });
            written.sort_unstable();
            written.dedup_by_key(|w| w.0);
            let uploads: smallvec::SmallVec<[usize; 8]> = written.iter().map(|w| w.1).collect();
            finish(list, &uploads);
        });
        self.written.add(n, upload);
    }

    fn end_list(&mut self) {
        self.ended.extend(self.open.take());
        self.written.clear();
    }

    /// The lists in the order they run, and what they hold. Holds nothing
    /// afterwards.
    fn take(&mut self) -> (Vec<L>, [u64; 2 * COPY_CLASSES]) {
        self.end_list();
        (std::mem::take(&mut self.ended), std::mem::take(&mut self.counts))
    }
}

impl UploadPrelude {
    /// The lists recorded, closed, in the order they run; kept until
    /// submission `number` has finished.
    pub(super) fn close(&mut self, number: u64) -> Vec<Option<ID3D12CommandList>> {
        let (lists, counts) = self.take();
        if lists.is_empty() {
            return Vec::new();
        }
        COUNTS[LISTS].fetch_add(lists.len() as u64, Ordering::Relaxed);
        for (counter, count) in COUNTS.iter().zip(counts) {
            if count != 0 {
                counter.fetch_add(count, Ordering::Relaxed);
            }
        }
        lists
            .into_iter()
            .map(|small| {
                let list = &small.1;
                crate::cardzones::layer_close(list);
                crate::cardzones::layer_prepend(list, crate::queues::GRAPHICS);
                // SAFETY: the submitter owns the only open recording on this lease.
                if let Err(e) = unsafe { crate::submitzones::host(|| list.Close()) } {
                    fail(format_args!("the uploads ahead of a submission's lists did not close ({e})"));
                }
                let closed = (**list).clone();
                keep_small(number, small, Vec::new());
                Some(closed)
            })
            .collect()
    }
}

/// The graphics fence value behind the uploads sent last, and the value the
/// copy queue was told to wait for (module comment).
struct UploadMark {
    sent: AtomicU64,
    waited: AtomicU64,
}

impl UploadMark {
    const fn new() -> Self {
        Self { sent: AtomicU64::new(0), waited: AtomicU64::new(0) }
    }

    fn sent(&self, graphics_mark: u64) {
        self.sent.fetch_max(graphics_mark, Ordering::Release);
    }

    /// Under the submission lock: `wait` for the mark sent last, unless the
    /// copy queue waits for it already or `completed` has reached it.
    fn wait(&self, completed: impl FnOnce() -> u64, wait: impl FnOnce(u64)) {
        wait_for_scatter(&self.waited, self.sent.load(Ordering::Acquire), completed, wait);
    }
}

static MARK: UploadMark = UploadMark::new();

/// A call holding uploads went to the graphics queue, `graphics_mark`
/// signalled behind it.
pub(super) fn sent(graphics_mark: u64) {
    MARK.sent(graphics_mark);
}

/// Since the last frame line: per [`CopyClass`], the copies recorded and
/// their bytes; then the lists that held them.
static COUNTS: [AtomicU64; 2 * COPY_CLASSES + 1] = [const { AtomicU64::new(0) }; 2 * COPY_CLASSES + 1];
const LISTS: usize = 2 * COPY_CLASSES;

/// The report's part of [`copy_line`]: `None` with nothing to say.
pub(super) fn line(frames: f64) -> Option<String> {
    let c: [u64; 2 * COPY_CLASSES + 1] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if c.iter().all(|&v| v == 0) {
        return None;
    }
    let n = |v: u64| v as f64 / frames;
    let class = |k: CopyClass| format!("{:.1} ({:.2})", n(c[2 * k as usize]), n(c[2 * k as usize + 1]) / 1e6);
    Some(format!(
        "uploads in the submissions' own calls per frame (LARP_PRELUDE_UPLOADS): copies (MB) of the fed graphics heap {}, \
         of buffer objects {}, of taken buffers {}, of pieces {}; {:.1} lists",
        class(CopyClass::Heap),
        class(CopyClass::Object),
        class(CopyClass::Taken),
        class(CopyClass::Pieces),
        n(c[LISTS]),
    ))
}

impl Host {
    /// Whether the uploads of a submission to the graphics queue go ahead of
    /// its lists (`LARP_PRELUDE_UPLOADS=1`). Off unless asked for, until
    /// measured. Asked once per submission, so that `LARP_AB` can turn it
    /// between two.
    pub(super) fn uploads_lead(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        crate::abtest::pick(
            "LARP_PRELUDE_UPLOADS",
            *ON.get_or_init(|| {
                let on = asked(std::env::var("LARP_PRELUDE_UPLOADS").ok().as_deref());
                tracing::info!(on, "host: uploads ahead of the lists in the submissions' own calls (LARP_PRELUDE_UPLOADS)");
                on
            }),
        )
    }

    /// Whether a list ahead of the lists can write `buffer` ([`takes`]). The
    /// answer is a buffer's for good, so its uploads keep their order
    /// whichever way others go.
    pub(super) fn upload_list_takes(&self, buffer: &ID3D12Resource) -> bool {
        takes(heap_type(buffer), self.tiles_after_copies())
    }

    /// Records `copies`, to buffers [`Host::upload_list_takes`], for the
    /// front of the call `prelude` belongs to, each destination moved back
    /// to the common state behind its copies. False, and nothing recorded,
    /// where they keep the copy queue. The caller keeps the buffers until
    /// the submission has finished, as for the copy queue. Every compute
    /// queue submission from here on goes behind them
    /// ([`Host::sends_signal`]).
    ///
    /// The fed heap's: the lists behind may read them through a buffer
    /// placed over the heap at another alignment ([`scatter_alias_barrier`]).
    pub(super) fn uploads_ahead<R: std::borrow::Borrow<ID3D12Resource>>(
        &self,
        kind: PreludeList,
        copies: &[CopyUp<R>],
        prelude: Option<&mut PreludeSends>,
    ) -> bool {
        let Some(prelude) = prelude.filter(|p| p.leads) else { return false };
        if !leads(prelude.holds_uploads(), copies.iter().map(|copy| copy.len).sum()) {
            return false;
        }
        let _zone = larp_tracy::zone!("uploads ahead of the lists");
        self.sends_made.store(true, Ordering::Relaxed);
        prelude.uploads.record_with(
            kind,
            copies.len(),
            |i| copies[i].upload(),
            || {
                let Some(small) = self.small_list() else {
                    fail(format_args!("no host list for the uploads ahead of a submission's lists"));
                };
                let name = match kind {
                    PreludeList::Uploads => "layer: uploads ahead of the lists",
                    PreludeList::Pieces => "layer: pieces up",
                };
                crate::cardzones::layer(&small.1, false, name);
                small
            },
            |(_, list), i, at, offset, len| {
                let copy = &copies[i];
                // SAFETY: the caller keeps both buffers until this submission
                // has finished; the list stays open until it is closed whole.
                unsafe { list.CopyBufferRegion(copy.to.borrow(), at, copy.from.borrow(), offset, len) };
                copy.class
            },
            |(_, list), written| {
                let mut barriers: smallvec::SmallVec<[D3D12_RESOURCE_BARRIER; 8]> = written
                    .iter()
                    .map(|&i| transition(copies[i].to.borrow(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON))
                    .collect();
                barriers.extend(
                    written.iter().filter(|&&i| copies[i].class == CopyClass::Heap).map(|&i| scatter_alias_barrier(copies[i].to.borrow())),
                );
                // SAFETY: live buffers, each promoted to the copy state by
                // the copies above and no further.
                unsafe { list.ResourceBarrier(&barriers) };
            },
        );
        true
    }

    /// The copy queue runs nothing sent to it from here on before the
    /// graphics queue has run the uploads sent so far ([`UploadMark`]).
    /// Under the submission lock.
    pub(super) fn copies_behind_uploads(&self) {
        let fence = &self.fences[crate::queues::GRAPHICS];
        MARK.wait(
            // SAFETY: a plain query of a live host fence.
            || unsafe { fence.GetCompletedValue() },
            |value| {
                // SAFETY: the mark's signal is on the graphics queue already.
                if let Err(e) = unsafe { self.copy_queue.Wait(fence, value) } {
                    fail(format_args!("the copy queue could not wait for a submission's uploads ({e})"));
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A recorded list: a copy is (destination, upload, offset, length), the
    /// end of a drain's writes to a destination (destination, `DONE`, 0, 0).
    type List = Vec<(usize, usize, u64, u64)>;
    const DONE: usize = usize::MAX;

    fn drain(
        prelude: &mut UploadPrelude<List>,
        opens: &Cell<usize>,
        (kind, class): (PreludeList, CopyClass),
        spans: &[(usize, u64, u64)],
    ) {
        prelude.record_with(
            kind,
            spans.len(),
            |i| copy_stream::Upload { to: spans[i].0, from: 100 + i, at: spans[i].1, offset: 0, len: spans[i].2, class: 0 },
            || {
                opens.set(opens.get() + 1);
                Vec::new()
            },
            |list, i, at, _, len| {
                list.push((spans[i].0, i, at, len));
                class
            },
            |list, written| list.extend(written.iter().map(|&i| (spans[i].0, DONE, 0, 0))),
        );
    }

    #[test]
    fn it_is_asked_for() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("no"), Some("2"), Some("all1")] {
            assert!(!asked(value), "{value:?}");
        }
        for value in ["1", " 1 ", "on", "ON", "true", "yes", "all"] {
            assert!(asked(Some(value)), "{value}");
        }
    }

    #[test]
    fn a_bulk_drain_keeps_the_copy_queue_unless_older_uploads_are_unsent() {
        for bytes in [0, 1, 4096, BULK_BYTES - 1] {
            assert!(leads(false, bytes) && leads(true, bytes), "{bytes}");
        }
        for bytes in [BULK_BYTES, u64::MAX] {
            assert!(!leads(false, bytes), "{bytes}");
            // The copy queue would run it ahead of older bytes it may write.
            assert!(leads(true, bytes), "{bytes}");
        }
    }

    #[test]
    fn memory_of_one_state_and_tiles_mapped_after_copies_are_not_taken() {
        for after in [false, true] {
            for heap in [D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_CUSTOM] {
                assert!(takes(Some(heap), after), "{heap:?}");
            }
            for heap in [D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_TYPE_READBACK] {
                assert!(!takes(Some(heap), after), "{heap:?}");
            }
            assert_eq!(takes(None, after), !after);
        }
    }

    #[test]
    fn drains_share_a_list_until_one_meets_earlier_bytes() {
        let mut prelude = UploadPrelude::default();
        let opens = Cell::new(0);
        let [heap, object, taken] =
            [CopyClass::Heap, CopyClass::Object, CopyClass::Taken].map(|class| (PreludeList::Uploads, class));
        drain(&mut prelude, &opens, heap, &[]);
        drain(&mut prelude, &opens, heap, &[(1, 0, 0)]);
        assert!(!prelude.holds());
        assert_eq!(opens.get(), 0);
        drain(&mut prelude, &opens, heap, &[(1, 0, 16), (1, 32, 16)]);
        drain(&mut prelude, &opens, object, &[(2, 0, 8)]);
        // Touching what was written is not meeting it.
        drain(&mut prelude, &opens, heap, &[(1, 16, 8)]);
        assert_eq!(opens.get(), 1);
        assert!(prelude.holds());
        // These bytes were written by the first drain: the next list.
        drain(&mut prelude, &opens, heap, &[(1, 40, 4)]);
        assert_eq!(opens.get(), 2);
        // What the first list wrote no longer counts against the second.
        drain(&mut prelude, &opens, taken, &[(1, 0, 4)]);
        assert_eq!(opens.get(), 2);
        let (lists, counts) = prelude.take();
        assert_eq!(lists, [
            vec![(1, 0, 0, 16), (1, 1, 32, 16), (1, DONE, 0, 0), (2, 0, 0, 8), (2, DONE, 0, 0), (1, 0, 16, 8), (1, DONE, 0, 0)],
            vec![(1, 0, 40, 4), (1, DONE, 0, 0), (1, 0, 0, 4), (1, DONE, 0, 0)],
        ]);
        assert_eq!(counts, [4, 44, 1, 8, 1, 4, 0, 0]);
        assert!(!prelude.holds());
        assert_eq!(prelude.take(), (Vec::new(), [0; 8]));
    }

    #[test]
    fn a_drain_returns_each_destination_it_wrote_once_behind_its_copies() {
        let mut prelude = UploadPrelude::default();
        // Out of order, one destination twice over the same bytes (the last
        // upload wins), and an upload of nothing to a destination of its own.
        let spans = [(5, 0, 4), (6, 0, 4), (5, 8, 4), (5, 0, 4), (7, 0, 0)];
        drain(&mut prelude, &Cell::new(0), (PreludeList::Uploads, CopyClass::Object), &spans);
        let (lists, counts) = prelude.take();
        let [list] = lists.try_into().unwrap();
        let (mut copies, ends): (List, List) = list.iter().partition(|entry| entry.1 != DONE);
        copies.sort_unstable();
        assert_eq!(copies, [(5, 2, 8, 4), (5, 3, 0, 4), (6, 1, 0, 4)]);
        assert_eq!(ends, [(5, DONE, 0, 0), (6, DONE, 0, 0)]);
        assert!(list[..3].iter().all(|entry| entry.1 != DONE));
        assert_eq!(counts, [0, 0, 3, 12, 0, 0, 0, 0]);
    }

    #[test]
    fn pieces_get_lists_of_their_own_in_the_order_they_were_taken() {
        let mut prelude = UploadPrelude::default();
        let opens = Cell::new(0);
        let (uploads, pieces) =
            ((PreludeList::Uploads, CopyClass::Object), (PreludeList::Pieces, CopyClass::Pieces));
        drain(&mut prelude, &opens, uploads, &[(1, 0, 8)]);
        drain(&mut prelude, &opens, pieces, &[(50, 0, 8)]);
        drain(&mut prelude, &opens, pieces, &[(50, 8, 8), (51, 0, 8)]);
        drain(&mut prelude, &opens, pieces, &[(51, 4, 8)]);
        drain(&mut prelude, &opens, uploads, &[(2, 0, 8)]);
        drain(&mut prelude, &opens, uploads, &[(3, 0, 8)]);
        let (lists, counts) = prelude.take();
        let to = |list: &List| list.iter().filter(|e| e.1 != DONE).map(|e| e.0).collect::<Vec<_>>();
        assert_eq!(lists.iter().map(to).collect::<Vec<_>>(), [vec![1], vec![50, 50, 51], vec![51], vec![2, 3]]);
        assert_eq!(counts, [0, 0, 3, 24, 0, 0, 4, 32]);
    }

    #[test]
    fn the_copy_queue_waits_once_for_an_unfinished_upload_mark() {
        let mark = UploadMark::new();
        let mut waits = Vec::new();
        mark.wait(|| panic!("no uploads were sent"), |v| waits.push(v));
        mark.sent(7);
        mark.wait(|| 6, |v| waits.push(v));
        mark.wait(|| panic!("already behind it"), |v| waits.push(v));
        // An older mark does not move it back.
        mark.sent(5);
        mark.wait(|| panic!("already behind it"), |v| waits.push(v));
        // One the graphics queue has reached needs no wait.
        mark.sent(9);
        mark.wait(|| 9, |v| waits.push(v));
        mark.wait(|| panic!("already behind it"), |v| waits.push(v));
        assert_eq!(waits, [7]);
    }

    /// On the card, for both memories the fed heap is made in: an upload
    /// ahead of the lists, a second one over some of its bytes, and bytes
    /// the CPU writes in place beside them, are read by the next list of the
    /// same call through the heap's buffer and through one placed over it,
    /// and by the copy queue behind them, with nothing said by the debug
    /// layer.
    #[test]
    #[ignore = "run alone on a hardware adapter with LARP_D3D12_DEBUG=1"]
    fn uploads_reach_the_next_list_in_default_and_cpu_mapped_heaps() {
        const LINE: u64 = 1 << 16;
        const LEN: u64 = 4096;
        let host = host().expect("D3D12 host");
        let messages = host.messages.as_ref().expect("enable the D3D12 debug layer");
        let mut submitted = host.submitted.lock().unwrap();
        assert_eq!(started(), finished(), "run this test alone");
        // SAFETY: the queue lives as long as the host.
        unsafe { messages.ClearStoredMessages() };
        let (default, default_heap) = host.uav_buffer_in_heap(Pool::FedHeap, 0, 3 * LINE).unwrap();
        assert_eq!(heap_type(&default), Some(D3D12_HEAP_TYPE_DEFAULT));
        let mut heaps = vec![(default, default_heap, None)];
        if let Some((mapped, heap, data)) = host.uav_buffer_in_mapped_heap(Pool::FedHeap, 0, 3 * LINE) {
            assert_eq!(heap_type(&mapped), Some(D3D12_HEAP_TYPE_GPU_UPLOAD));
            heaps.push((mapped, heap, Some(data)));
        }
        println!("memories tested: {}", heaps.len());
        let (src, data) = host.upload_buffer(Pool::Upload, LINE).unwrap();
        let readback = host.read_back_buffer(Pool::ReadBack, 4 * LEN).unwrap();
        for (round, (dst, heap, mapped)) in heaps.iter().cycle().take(6).enumerate() {
            assert!(host.upload_list_takes(dst));
            let alias = host.uav_buffer_from(heap, LINE, 2 * LINE).unwrap();
            let number = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
            let bytes = |salt: usize| (0..LEN as usize).map(|i| (i * 7 + salt + round * 31) as u8).collect::<Vec<u8>>();
            let (first, second, third, written) = (bytes(1), bytes(50), bytes(77), bytes(100));
            // SAFETY: both mappings hold the ranges, and nothing is in flight.
            unsafe {
                for (i, from) in [&first, &second, &third].into_iter().enumerate() {
                    std::ptr::copy_nonoverlapping(from.as_ptr(), data.add(i * LEN as usize), from.len());
                }
                if let Some(map) = mapped {
                    std::ptr::copy_nonoverlapping(written.as_ptr(), map.add(2 * LINE as usize), written.len());
                }
            }
            let copy = |at, offset, len| CopyUp { class: CopyClass::Heap, to: dst, from: &src, at, offset, len };
            let mut prelude = PreludeSends { number, leads: true, ..Default::default() };
            assert!(host.uploads_ahead(PreludeList::Uploads, &[copy(LINE, 0, LEN)], Some(&mut prelude)));
            assert!(host.uploads_ahead(PreludeList::Uploads, &[copy(LINE, LEN, LEN / 2)], Some(&mut prelude)));
            assert_eq!(prelude.uploads.ended.len(), 1, "the second drain meets the first one's bytes");
            let expected = [&second[..LEN as usize / 2], &first[LEN as usize / 2..]].concat();
            let small = host.upload_list(Some(&mut prelude)).unwrap();
            let list = small.1.clone();
            // SAFETY: live buffers that hold the ranges; waited for below.
            let result = unsafe {
                list.CopyBufferRegion(&readback, 0, &alias, 0, LEN);
                list.ResourceBarrier(&[scatter_alias_barrier(&alias)]);
                list.CopyBufferRegion(&readback, LEN, dst, LINE, LEN);
                list.CopyBufferRegion(&readback, 2 * LEN, dst, 2 * LINE, LEN);
                host.finish_upload(number, small, Some(&mut prelude));
                host.flush_prelude_sends(&mut submitted, &mut prelude);
                assert!(prelude.is_empty() && !prelude.holds_uploads());
                // The copy queue's newer bytes over the same place, behind
                // the call above, and read by the next graphics call.
                host.copy_send(number, &[copy(LINE, 2 * LEN, LEN)]);
                host.behind_copies(crate::queues::GRAPHICS);
                let small = host.small_list().unwrap();
                small.1.CopyBufferRegion(&readback, 3 * LEN, dst, LINE, LEN);
                host.finish_upload(number, small, None);
                let mark = host.signal(&mut submitted, crate::queues::GRAPHICS).unwrap();
                host.fences[crate::queues::GRAPHICS].SetEventOnCompletion(mark, HANDLE::default()).unwrap();
                host.device.GetDeviceRemovedReason().unwrap();
                let mut at = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut at)).unwrap();
                let result = std::slice::from_raw_parts(at.cast::<u8>(), 4 * LEN as usize).to_vec();
                readback.Unmap(0, Some(&D3D12_RANGE::default()));
                result
            };
            let [by_alias, by_heap, in_place, by_copy_queue] =
                std::array::from_fn(|i| &result[i * LEN as usize..][..LEN as usize]);
            assert!(by_alias == expected && by_heap == expected, "round {round}: the uploads");
            assert!(mapped.is_none() || in_place == written, "round {round}: the write in place");
            assert!(by_copy_queue == third, "round {round}: the copy queue behind them");
            FINISHED.store(number, Ordering::Release);
            bury(number);
        }
        // SAFETY: each message buffer is sized by the debug queue.
        unsafe {
            for i in 0..messages.GetNumStoredMessages() {
                let mut size = 0;
                messages.GetMessage(i, None, &mut size).unwrap();
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                messages.GetMessage(i, Some(message), &mut size).unwrap();
                let said = std::slice::from_raw_parts((*message).pDescription, (*message).DescriptionByteLength);
                assert!((*message).Severity.0 > D3D12_MESSAGE_SEVERITY_WARNING.0, "{}", String::from_utf8_lossy(said));
            }
        }
    }
}
