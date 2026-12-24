//! Fills of table constant views done at the list's close, on the thread
//! that records it, instead of by the submitting thread at submission.
//! A fill the close does not take stays a step of the submission.
//!
//! A table's constant view reads its bytes from the list's scratch memory,
//! filled from title memory (`draw.rs` `table_constants`). A fill whose
//! source lies in the transient pool, the one reservation labelled GPU
//! execute-read (`crate::regions::in_execute_read`), is done when the
//! title closes the list (`HostList::close`, at the title's Close or at a
//! cut): the GPU never writes that memory, so no title copy, shader or
//! flight changes it and no step of a submission orders against it; its
//! pages are reused only once the GPU passed the submission that released
//! them; the title's upload functions write a range before they bind it;
//! and what the title hands its callers to write is written by the
//! recording context before it closes the list (the premise; the check
//! below counts it).

#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Since the last report: fills done at a close and their bytes, their
/// microseconds summed over threads, the closes that did any; fills left
/// to the submission with the source outside the transient pool, and the
/// bytes of those left; fills held for a
/// close that the submission did (no close came); the check's fills
/// compared, different and their bytes that differ.
#[cfg(feature = "diagnostics")]
static COUNTS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

#[cfg(feature = "diagnostics")]
mod at {
    pub(super) const DONE: usize = 0;
    pub(super) const DONE_BYTES: usize = 1;
    pub(super) const DONE_US: usize = 2;
    pub(super) const CLOSES: usize = 3;
    pub(super) const LEFT_ELSEWHERE: usize = 4;
    pub(super) const LEFT: usize = 5;
    pub(super) const LEFT_BYTES: usize = 6;
    pub(super) const UNCLOSED: usize = 7;
    pub(super) const COMPARED: usize = 8;
    pub(super) const DIFFERENT: usize = 9;
    pub(super) const DIFFERENT_BYTES: usize = 10;
}

#[cfg(feature = "diagnostics")]
fn add(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

type Fill = (usize, usize, usize);

// Adapted from SnakeD's larpcity/larp #5409 (07309a08, GPL-3.0-or-later).
// Unrelated views and alignment padding can separate fills on the same
// page. Bridge gaps only when both bordering bytes share a 4 KiB page:
// the proof covers no extra pages. Never copy the gap or reorder writes.
#[cfg(any(not(feature = "diagnostics"), test))]
#[inline]
fn separated(end: usize, next: usize) -> bool {
    next > end && (end - 1) >> 12 != next >> 12
}

#[cfg(any(not(feature = "diagnostics"), test))]
fn copy_fills<G>(
    mut fills: &[Fill],
    mut readable: impl FnMut(usize, usize) -> Option<G>,
    mut direct: impl FnMut(Fill) -> bool,
    mut mapped: impl FnMut(Fill),
) {
    while let Some(&(_, mut start, len)) = fills.first() {
        if fills.len() == 1 {
            mapped(fills[0]);
            return;
        }
        let mut n = 1;
        let mut copied = 0;
        if len != 0 && let Some(mut end) = start.checked_add(len) {
            for &(_, src, bytes) in &fills[1..] {
                let Some(stop) = src.checked_add(bytes) else { break };
                if bytes == 0 || separated(end, src) || separated(stop, start) {
                    break;
                }
                start = start.min(src);
                end = end.max(stop);
                n += 1;
            }
            if n > 1 && let Some(_held) = readable(start, end - start) {
                while copied < n {
                    let (dst, src, mut bytes) = fills[copied];
                    let mut next = copied + 1;
                    // Only combine exact forward adjacency on both sides.
                    // A failed read can have written a partial prefix, so
                    // commit progress only after the entire copy succeeds.
                    while next < n {
                        let (to, from, len) = fills[next];
                        if src + bytes != from || dst.checked_add(bytes) != Some(to) {
                            break;
                        }
                        bytes += len;
                        next += 1;
                    }
                    if !direct((dst, src, bytes)) {
                        break;
                    }
                    copied = next;
                }
            }
        }
        // The mapping guard is non-reentrant. Release it before retrying a
        // partial copy and the rest of its run through the usual path.
        for &fill in &fills[copied..n] {
            mapped(fill);
        }
        fills = &fills[n..];
    }
}

#[cfg(not(feature = "diagnostics"))]
enum Readable {
    Committed,
    Views { _held: crate::watch::Reading },
}

/// The two whole-range proofs used by safecopy::read. If neither succeeds,
/// leave the individual read-only checks and kernel fallback to copy_mapped.
#[cfg(not(feature = "diagnostics"))]
fn readable(start: usize, len: usize) -> Option<Readable> {
    if crate::regions::touches_taken(start, len) {
        return None;
    }
    if crate::regions::in_committed_heap(start, len) {
        return Some(Readable::Committed);
    }
    let held = crate::watch::title_memory_reading_now(start, len)?;
    crate::titleviews::shown(start, len).then_some(Readable::Views { _held: held })
}

/// A list's fills held for its close: (destination in its scratch memory,
/// source in title memory, bytes); with the check, the bytes each copied
/// and where they are kept.
#[derive(Default)]
pub(crate) struct AtClose {
    fills: Vec<Fill>,
    #[cfg(feature = "diagnostics")]
    kept: Vec<u8>,
    /// (source, bytes, offset in `kept`).
    #[cfg(feature = "diagnostics")]
    copied: Vec<(usize, usize, usize)>,
}

impl AtClose {
    /// Whether a fill of `len` bytes from `src` (made by `from`) is held for
    /// the close, then held; else it stays a step of the submission.
    pub(crate) fn hold(&mut self, dst: usize, src: usize, len: usize, from: crate::host::StepFrom) -> bool {
        if from != crate::host::StepFrom::FillTable {
            return false;
        }
        if !crate::regions::in_execute_read(src, len) {
            #[cfg(feature = "diagnostics")]
            {
                add(at::LEFT_ELSEWHERE, 1);
                add(at::LEFT, 1);
                add(at::LEFT_BYTES, len as u64);
            }
            return false;
        }
        self.fills.push((dst, src, len));
        true
    }

    /// The held fills, done now on this thread: at the list's close, or
    /// (`closed` false) by the submission for a list that came to it
    /// without one.
    #[inline]
    pub(crate) fn run(&mut self, closed: bool) {
        if !self.fills.is_empty() {
            self.run_pending(closed);
        }
    }

    fn run_pending(&mut self, closed: bool) {
        let _zone = larp_tracy::zone!("list: fills of table constant views at the close");
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = self.kept.len();
        #[cfg(feature = "diagnostics")]
        self.copied.reserve(self.fills.len());
        #[cfg(feature = "diagnostics")]
        for &(dst, src, len) in &self.fills {
            // Its source in place where views the runtime mapped show it
            // (`crate::safecopy::read`), as the step at submission reads it.
            let read = crate::safecopy::step();
            // With the check, the bytes are kept for [`Self::check`].
            {
                let offset = self.kept.len();
                self.kept.resize(offset + len, 0);
                crate::host::copy_mapped(self.kept[offset..].as_mut_ptr(), src as *const u8, len, false);
                // SAFETY: `dst` is `len` bytes of the list's scratch memory,
                // which it holds until its reset; `kept` is ours.
                unsafe { std::ptr::copy_nonoverlapping(self.kept[offset..].as_ptr(), dst as *mut u8, len) };
                self.copied.push((src, len, offset));
            }
            crate::safecopy::count_step(crate::host::StepFrom::FillTable, read.how(), len);
            drop(read);
        }
        #[cfg(feature = "diagnostics")]
        {
            let n = self.fills.len() as u64;
            add(if closed { at::DONE_BYTES } else { at::LEFT_BYTES }, (self.kept.len() - before) as u64);
            if closed {
                add(at::DONE, n);
                add(at::CLOSES, 1);
                add(at::DONE_US, started.elapsed().as_micros() as u64);
            } else {
                add(at::UNCLOSED, n);
                add(at::LEFT, n);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            let _ = closed;
            copy_fills(
                &self.fills,
                readable,
                |(dst, src, len)| crate::safecopy::copy_known(src as *const u8, dst as *mut u8, len),
                |(dst, src, len)| {
                    crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
                },
            );
        }
        self.fills.clear();
    }

    /// Diagnostics builds, at the list's submission: each fill's bytes, kept
    /// at the close, against its source now, which the fill at submission
    /// would copy.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn check(&mut self) {
        if self.copied.is_empty() {
            return;
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        // Use the tail of the retained allocation as comparison scratch.
        let kept_len = self.kept.len();
        for &(src, len, offset) in &self.copied {
            self.kept.truncate(kept_len);
            self.kept.resize(kept_len + len, 0);
            let (kept, now) = self.kept.split_at_mut(kept_len);
            // Read as the fill at submission reads it.
            let read = crate::safecopy::step();
            crate::host::copy_mapped(now.as_mut_ptr(), src as *const u8, len, false);
            drop(read);
            let then = &kept[offset..offset + len];
            if then != now {
                let differ = then.iter().zip(now.iter()).filter(|(a, b)| a != b).count();
                let first = then.iter().zip(now.iter()).position(|(a, b)| a != b).unwrap_or(0);
                add(at::DIFFERENT, 1);
                add(at::DIFFERENT_BYTES, differ as u64);
                if SAID.fetch_add(1, Relaxed) < 16 {
                    tracing::warn!(
                        "fills of table constant views: one filled at its list's close differs from its source at \
                         submission: {src:#x}+{len:#x}, {differ} bytes, the first at +{first:#x} ({}) (the first 16)",
                        crate::regions::describe(crate::regions::base_of(src))
                    );
                }
            }
        }
        add(at::COMPARED, self.copied.len() as u64);
        self.kept.clear();
        self.copied.clear();
    }

    /// Whether no fill is held.
    pub(crate) fn is_empty(&self) -> bool {
        self.fills.is_empty()
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.fills.reuse();
        #[cfg(feature = "diagnostics")]
        {
            self.kept.reuse();
            self.copied.reuse();
        }
    }
}

/// Diagnostics: the report's line, per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    let c: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
    let f = |i: usize| c[i] / frames;
    if f(at::DONE) + f(at::LEFT) == 0.0 {
        return;
    }
    let check = format!(
        "; check: {:.0} compared with their source at submission, {:.1} different ({:.0} bytes)",
        f(at::COMPARED),
        f(at::DIFFERENT),
        f(at::DIFFERENT_BYTES)
    );
    tracing::debug!(
        "  fills of table constant views per frame: {:.0} done at their list's close ({:.2} MB, {:.2} ms summed over the \
         recording threads, at {:.0} closes); {:.0} left to the submission ({:.2} MB): {:.0} with the source \
         outside the transient pool, {:.0} held for a close that did not come{check}",
        f(at::DONE),
        f(at::DONE_BYTES) / 1e6,
        f(at::DONE_US) / 1e3,
        f(at::CLOSES),
        f(at::LEFT),
        f(at::LEFT_BYTES) / 1e6,
        f(at::LEFT_ELSEWHERE),
        f(at::UNCLOSED),
    );
}

#[cfg(test)]
mod tests {
    use super::copy_fills;
    use std::cell::{Cell, RefCell};

    #[test]
    fn empty_closes_leave_storage_untouched() {
        let mut close = super::AtClose::default();
        for _ in 0..200 {
            close.run(true);
            close.run(false);
        }
        assert_eq!(close.fills.capacity(), 0);
        close.fills.reserve(16);
        let capacity = close.fills.capacity();
        close.run(true);
        assert_eq!(close.fills.capacity(), capacity);
    }

    #[test]
    fn lone_fill_uses_one_mapped_read_without_a_range_proof() {
        let fill = (32, 128, 16);
        let mut copied = Vec::new();
        copy_fills::<()>(&[fill], |_, _| unreachable!(), |_| unreachable!(), |f| copied.push(f));
        assert_eq!(copied, [fill]);
    }

    #[test]
    fn aligned_padding_shares_a_check_but_never_crosses_a_page_gap() {
        let fills = [(0, 512, 48), (1, 256, 80), (2, 768, 32), (3, 3840, 80), (4, 4096, 32)];
        for allow in [true, false] {
            let mut checks = Vec::new();
            let mut copied = Vec::new();
            let mut mapped = Vec::new();
            copy_fills(&fills, |start, len| {
                checks.push((start, len));
                allow.then_some(())
            }, |fill| {
                copied.push(fill);
                true
            }, |fill| mapped.push(fill));
            // Include the distant fourth view on this page, but the
            // padding before 4096 must still terminate the run.
            assert_eq!(checks, [(256, 3664)]);
            let n = if allow { 4 } else { 0 };
            assert_eq!(copied, fills[..n]);
            assert_eq!(mapped, fills[n..]);
        }
    }

    #[test]
    fn sparse_page_shares_one_proof_without_copying_holes() {
        let fills = [(1, 4031, 17), (2, 1, 4), (3, 1883, 20), (4, 4097, 4)];
        let mut checks = Vec::new();
        let mut copied = Vec::new();
        let mut mapped = Vec::new();
        copy_fills(&fills, |at, n| {
            checks.push((at, n));
            Some(())
        }, |fill| {
            copied.push(fill);
            true
        }, |fill| mapped.push(fill));
        assert_eq!(checks, [(1, 4047)]);
        assert_eq!(copied, fills[..3]);
        assert_eq!(mapped, fills[3..]);
        assert!(super::separated(4096, 4097));
        assert!(!super::separated(4096, 4096));
    }

    #[test]
    fn batches_match_scalar_copies_even_after_a_partial_read_or_refused_span() {
        struct Held<'a>(&'a Cell<bool>);
        impl Drop for Held<'_> {
            fn drop(&mut self) {
                assert!(self.0.replace(false));
            }
        }

        // Touching sources in reverse order, an overlap, a gap and a single
        // fill. Overlapping destinations make out-of-order retries observable.
        let fills = [(0, 8, 4), (2, 4, 4), (4, 10, 6), (8, 4100, 3), (10, 4102, 4), (13, 8193, 1)];
        let src: [u8; 8194] = std::array::from_fn(|i| i as u8);
        let mut expected = [0; 16];
        for (dst, at, n) in fills {
            expected[dst..dst + n].copy_from_slice(&src[at..at + n]);
        }
        for allow in [true, false] {
            for fault in [None, Some(0), Some(2), Some(4), Some(8), Some(10)] {
                let mut checks = Vec::new();
                let held = Cell::new(false);
                let out = RefCell::new([0; 16]);
                let mut fallback = Vec::new();
                copy_fills(
                    &fills,
                    |start, len| {
                        checks.push((start, len));
                        allow.then(|| {
                            assert!(!held.replace(true));
                            Held(&held)
                        })
                    },
                    |(dst, at, n)| {
                        assert!(held.get());
                        let failed = fault == Some(dst);
                        let bytes = if failed { 1 } else { n };
                        out.borrow_mut()[dst..dst + bytes].copy_from_slice(&src[at..at + bytes]);
                        !failed
                    },
                    |(dst, at, n)| {
                        assert!(!held.get());
                        fallback.push(dst);
                        out.borrow_mut()[dst..dst + n].copy_from_slice(&src[at..at + n]);
                    },
                );
                assert_eq!(checks, [(4, 12), (4100, 6)]);
                assert_eq!(out.into_inner(), expected);
                assert!(!held.get());
                if !allow {
                    assert_eq!(fallback, [0, 2, 4, 8, 10, 13]);
                } else if fault.is_none() {
                    assert_eq!(fallback, [13]);
                } else {
                    assert_eq!(fallback.first().copied(), fault);
                }
            }
        }
    }

    #[test]
    fn contiguous_runs_merge_only_after_proof_and_retry_from_the_first_failed_fill() {
        let fills = [(100, 10, 4), (104, 14, 4), (108, 18, 2), (112, 20, 2), (114, 24, 2)];
        for allow in [false, true] {
            for fail in [false, true] {
                let mut direct = Vec::new();
                let mut mapped = Vec::new();
                copy_fills(
                    &fills,
                    |start, bytes| {
                        assert_eq!((start, bytes), (10, 16));
                        allow.then_some(())
                    },
                    |fill| {
                        direct.push(fill);
                        !fail
                    },
                    |fill| mapped.push(fill),
                );
                if !allow {
                    assert!(direct.is_empty());
                } else if fail {
                    assert_eq!(direct, [(100, 10, 10)]);
                } else {
                    assert_eq!(direct, [(100, 10, 10), fills[3], fills[4]]);
                }
                if fail || !allow {
                    assert_eq!(mapped, fills);
                } else {
                    assert!(mapped.is_empty());
                }
            }
        }
    }

    #[test]
    fn empty_and_overflowing_sources_never_enter_a_batch() {
        let fills = [
            (0, usize::MAX - 8, 4),
            (1, usize::MAX - 4, 8),
            (2, 0, 0),
            (3, usize::MAX - 4, 2),
            (4, usize::MAX - 2, 2),
        ];
        let mut checks = Vec::new();
        let mut direct = Vec::new();
        let mut mapped = Vec::new();
        copy_fills(
            &fills,
            |start, len| {
                checks.push((start, len));
                Some(())
            },
            |(dst, _, _)| {
                direct.push(dst);
                true
            },
            |(dst, _, _)| mapped.push(dst),
        );
        assert_eq!(checks, [(usize::MAX - 4, 4)]);
        assert_eq!(direct, [3, 4]);
        assert_eq!(mapped, [0, 1, 2]);
    }
}
