//! `LARP_OBJECT_WATCH` (off by default: `1` turns it on, `check` also reads
//! the object whole and says what the watch did not name): a list uses a
//! buffer object under an open write lock, and at each submission of such
//! lists the object goes up as it is then
//! ([`crate::shadow::object_written`]). The title keeps its rings locked, so
//! that was megabytes of title memory read and compared a frame, to find the
//! few pages written since. The write watch knows them
//! ([`crate::watch::written_since`]): only they are read and compared.
//!
//! The asking comes before the reading: what the title writes in between is
//! named by the next asking as well. The object is still read whole at its
//! lock's close, whatever the watch says, at the first capture and after a
//! cancelled send, where half of it or more was written, and in memory the
//! watch does not keep.
//!
//! After larp-more-better v0.8.0 (b72e757, GPL-3.0-or-later), whose uploads
//! of buffer objects ask the watch (`LARP_BUFOBJ_DIRTY_UPLOAD`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Snapshots, Staged};
use crate::bufobj::{Object, Sent};

/// The unit compared, as in [`Snapshots::advance`].
const PAGE: usize = 4096;

/// [`Staged::asked`] of an object in memory the watch does not keep.
const UNWATCHED: u64 = u64::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    On,
    Check,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("LARP_OBJECT_WATCH").ok().as_deref().map(str::trim) {
            Some("1" | "on" | "true" | "yes") => Mode::On,
            Some("check") => Mode::Check,
            _ => Mode::Off,
        };
        tracing::info!(?mode, "locked buffer objects read by the write watch (LARP_OBJECT_WATCH, default off)");
        mode
    })
}

/// Since the last line: captures by the watch, the bytes of their objects
/// and those read for them; captures under an open lock read whole all the
/// same; pages written that the watch did not name (`check`).
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

impl Staged {
    /// [`Self::capture`], under an open write lock from the written pages
    /// alone.
    pub(super) fn capture_watched(&mut self, object: &Object, why: Sent) -> usize {
        if mode() == Mode::Off {
            return self.capture(object, why);
        }
        // Only where every byte can always be read: the zeros that stand for
        // memory that cannot would never be looked at again.
        if !crate::regions::in_committed_heap(object.start, object.len) {
            COUNTS[3].fetch_add(u64::from(object.lock_open()), Relaxed);
            return self.capture(object, why);
        }
        self.capture_written(object, why, mode() == Mode::Check)
    }

    fn capture_written(&mut self, object: &Object, why: Sent, check: bool) -> usize {
        if object.lock_open() {
            if self.asked != UNWATCHED && let Some(end) = self.written(object, check) {
                crate::bufobj::sent(object, why, &self.snapshots.as_ref().unwrap().previous);
                if end < object.len {
                    self.misses = 0;
                } else {
                    self.misses += 1;
                }
                return end;
            }
            COUNTS[3].fetch_add(1, Relaxed);
        }
        if self.asked != UNWATCHED {
            // Before the reading: a write after it is noted with a higher
            // number, whoever asks first.
            self.asked = crate::watch::asking();
        }
        self.capture(object, why)
    }

    /// Brings the snapshot up to title memory where it was written since the
    /// last capture, and returns the end of what differed. `None`: the object
    /// has to be read whole.
    fn written(&mut self, object: &Object, check: bool) -> Option<usize> {
        thread_local! {
            static WRITTEN: std::cell::Cell<Vec<(usize, usize)>> = const { std::cell::Cell::new(Vec::new()) };
        }
        let cache = self.snapshots.as_mut().filter(|cache| cache.valid)?;
        let (start, end) = (object.start, object.start + object.len);
        let mut written = WRITTEN.take();
        let now = crate::watch::written_since(start, end, self.asked, &mut written);
        let bytes: usize = written.iter().map(|w| w.1 - w.0).sum();
        let read = |at: usize, into: &mut [u8]| crate::host::read_title((start + at) as *const u8, into);
        let changed = match now {
            None => {
                self.asked = UNWATCHED;
                None
            }
            Some(_) if bytes >= object.len / 2 => None,
            Some(now) => {
                self.asked = now;
                let mut changed = cache.patch(&written, read);
                if check && changed.is_some() {
                    let missed = cache.differing(read);
                    // What was written since the asking, the next one names.
                    if !missed.is_empty() && crate::watch::written_since(start, end, now, &mut written).is_some() {
                        let named = |at: usize| written.iter().any(|w| w.0 < at + PAGE && at < w.1);
                        let missed: Vec<_> = missed.into_iter().filter(|&at| !named(at)).collect();
                        if let Some(first) = missed.first() {
                            COUNTS[4].fetch_add(missed.len() as u64, Relaxed);
                            tracing::error!(
                                "LARP_OBJECT_WATCH: {} pages of the buffer object at {start:#x} (+{:#x}) were written \
                                 and the write watch did not name them, the first at +{first:#x}",
                                missed.len(),
                                object.len
                            );
                            changed = None;
                        }
                    }
                }
                if changed.is_none() {
                    // Some pages of the snapshot are new and were not sent.
                    cache.valid = false;
                }
                changed
            }
        };
        WRITTEN.set(written);
        if changed.is_some() {
            for (count, n) in COUNTS.iter().zip([1, object.len, bytes]) {
                count.fetch_add(n as u64, Relaxed);
            }
        }
        changed
    }
}

impl Snapshots {
    /// Title memory in `written` into `previous`; the end of the last page
    /// that differed. `None` if one cannot be read.
    fn patch(
        &mut self, written: &[(usize, usize)], mut read: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Option<usize> {
        let mut page = [0; PAGE];
        let mut end = 0;
        for &(from, to) in written {
            for at in (from..to).step_by(PAGE) {
                let to = to.min(at + PAGE);
                let now = &mut page[..to - at];
                if !read(at, now) {
                    return None;
                }
                let before = &mut self.previous[at..to];
                if *before != *now {
                    before.copy_from_slice(now);
                    end = to;
                }
            }
        }
        Some(end)
    }

    /// Where title memory differs from `previous`, by [`PAGE`].
    fn differing(&self, mut read: impl FnMut(usize, &mut [u8]) -> bool) -> Vec<usize> {
        let mut page = [0; PAGE];
        let len = self.previous.len();
        let differs = |&at: &usize| {
            let to = len.min(at + PAGE);
            let now = &mut page[..to - at];
            read(at, now) && self.previous[at..to] != *now
        };
        (0..len).step_by(PAGE).filter(differs).collect()
    }
}

/// The line, since the last one.
pub(super) fn line(frames: f64) {
    let [n, all, read, whole, missed] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64);
    if n + whole > 0.0 {
        tracing::info!(
            "buffer objects under an open write lock read by the write watch (LARP_OBJECT_WATCH) per frame: {:.1} \
             ({:.2} MB), of which written and read {:.3} MB; read whole all the same {:.1}; written pages the watch did \
             not name {missed} in all{}",
            n / frames,
            all / 1e6 / frames,
            read / 1e6 / frames,
            whole / frames,
            if mode() == Mode::Check { "" } else { " (not checked)" },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::LARGE;
    use super::*;
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        VirtualProtect,
    };

    /// Title memory: write-watched like the runtime's reservations, or not.
    struct Title(usize);

    impl Title {
        fn new(len: usize, watched: bool) -> Title {
            let kind = MEM_RESERVE | MEM_COMMIT | if watched { 0x20_0000 } else { 0 };
            // SAFETY: a reservation of its own, released with it.
            let base = unsafe { VirtualAlloc(std::ptr::null(), len, kind, PAGE_READWRITE) };
            assert!(!base.is_null());
            Title(base as usize)
        }

        fn write(&self, at: usize, bytes: &[u8]) {
            // SAFETY: inside the reservation, which only this test uses.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.0 + at) as *mut u8, bytes.len()) };
        }

        /// A write whose page the journal never hears of.
        fn write_untold(&self, at: usize, bytes: &[u8]) {
            self.write(at, bytes);
            let (mut page, mut count, mut unit) = (std::ptr::null_mut(), 1, 0);
            let from = (self.0 + at / PAGE * PAGE) as *const _;
            // SAFETY: one page of the reservation, room for one answer.
            assert_eq!(unsafe { GetWriteWatch(1, from, PAGE, &mut page, &mut count, &mut unit) }, 0);
            assert_eq!(count, 1);
        }

        fn protect(&self, at: usize, len: usize, protection: u32) {
            let mut old = 0;
            // SAFETY: whole pages of the reservation.
            assert_ne!(unsafe { VirtualProtect((self.0 + at) as *const _, len, protection, &mut old) }, 0);
        }
    }

    impl Drop for Title {
        fn drop(&mut self) {
            // SAFETY: the whole reservation.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }

    fn object(title: &Title, at: usize, len: usize) -> std::sync::Arc<Object> {
        Object::new(title.0 + at, len, 0, 0, crate::bufobj::Heap::Coherent, false, false)
    }

    fn previous(staged: &Staged) -> &[u8] {
        &staged.snapshots.as_ref().unwrap().previous
    }

    /// Whatever is written, whoever else asks in between, and with closes in
    /// between: the copy gets every byte.
    #[test]
    fn no_write_is_missed() {
        // The object neither starts nor ends with a page.
        let (at, n) = (3 * PAGE + 256, LARGE as usize + 5000);
        for watched in [true, false] {
            let title = Title::new(at + n + (128 << 10), watched);
            let object = object(&title, at, n);
            let mut staged = Staged::default();
            assert!(staged.cache(n as u64));
            crate::bufobj::lock_opened(&object);
            let (mut now, mut card) = (vec![0u8; n], vec![0xee; n]);
            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            let mut random = |below: usize| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % below as u64) as usize
            };
            for turn in 0..500 {
                for _ in 0..random(4) {
                    let len = 1 + random(if turn % 9 == 0 { n / 2 } else { 6000 });
                    let from = random(n - len);
                    now[from..from + len].fill(random(256) as u8);
                    title.write(at + from, &now[from..from + len]);
                    if random(3) == 0 {
                        // Another copy's asking resets the pages.
                        let from = title.0 + random(n);
                        crate::watch::written_since(from, from + 70_000, 0, &mut Vec::new());
                    }
                }
                let close = turn % 13 == 12;
                if close {
                    assert!(crate::bufobj::lock_closing(&object));
                }
                staged.misses = 0;
                let end = staged.capture_written(&object, Sent::Close, turn % 2 == 0);
                card[..end].copy_from_slice(&previous(&staged)[..end]);
                assert!(*previous(&staged) == *now && card == now, "turn {turn}, watched {watched}");
                assert_eq!(staged.asked == UNWATCHED, !watched && turn > 0);
                if close {
                    crate::bufobj::lock_opened(&object);
                }
            }
        }
    }

    /// Pages that were not written are not touched while the lock is open:
    /// here they cannot be read. A close reads them.
    #[test]
    fn only_written_pages_are_read_under_an_open_lock() {
        let n = LARGE as usize;
        let title = Title::new(n, true);
        title.write(0, &vec![7; n]);
        let object = object(&title, 0, n);
        let mut staged = Staged::default();
        assert!(staged.cache(n as u64));
        crate::bufobj::lock_opened(&object);
        assert_eq!(staged.capture_written(&object, Sent::Close, false), n);
        assert_eq!(staged.capture_written(&object, Sent::Close, false), 0);
        title.write(9 * PAGE - 1, &[1, 2]);
        title.protect(10 * PAGE, n - 10 * PAGE, PAGE_NOACCESS);
        assert_eq!(staged.capture_written(&object, Sent::Close, false), 10 * PAGE);
        assert_eq!(previous(&staged)[9 * PAGE - 1..9 * PAGE + 2], [1, 2, 7]);
        assert_eq!(previous(&staged)[n - 1], 7);
        // The same bytes written again: read, and nothing to send.
        title.write(5, &[7]);
        assert_eq!(staged.capture_written(&object, Sent::Close, false), 0);
        title.protect(10 * PAGE, n - 10 * PAGE, PAGE_READWRITE);
        assert!(crate::bufobj::lock_closing(&object));
        title.write(n - 1, &[9]);
        assert_eq!(staged.capture_written(&object, Sent::Close, false), n);
        assert_eq!(previous(&staged)[n - 1], 9);
    }

    /// A written page the watch does not name: the check finds it and has
    /// the object go up whole. The lock's close finds it without the check.
    #[test]
    fn the_check_and_the_close_find_a_write_that_is_not_named() {
        let n = LARGE as usize;
        let title = Title::new(n, true);
        title.write(0, &vec![7; n]);
        let object = object(&title, 0, n);
        let mut staged = Staged::default();
        assert!(staged.cache(n as u64));
        crate::bufobj::lock_opened(&object);
        assert_eq!(staged.capture_written(&object, Sent::Close, true), n);
        assert_eq!(staged.capture_written(&object, Sent::Close, true), 0);
        title.write_untold(3 * PAGE, &[1]);
        title.write(30 * PAGE, &[1]);
        assert_eq!(staged.capture_written(&object, Sent::Close, true), n);
        assert_eq!([3, 30].map(|page| previous(&staged)[page * PAGE]), [1, 1]);
        title.write_untold(5 * PAGE, &[1]);
        assert_eq!(staged.capture_written(&object, Sent::Close, false), 0);
        assert!(crate::bufobj::lock_closing(&object));
        assert_eq!(staged.capture_written(&object, Sent::Close, false), 6 * PAGE);
        assert_eq!(previous(&staged)[5 * PAGE], 1);
    }

    /// A written page that cannot be read: the object is zeros and goes up
    /// whole, also the pages already taken into the snapshot.
    #[test]
    fn an_unreadable_page_sends_the_object_whole() {
        let n = LARGE as usize;
        let title = Title::new(n, true);
        title.write(0, &vec![7; n]);
        let object = object(&title, 0, n);
        let mut staged = Staged::default();
        assert!(staged.cache(n as u64));
        crate::bufobj::lock_opened(&object);
        assert_eq!(staged.capture_written(&object, Sent::Close, false), n);
        title.write(3 * PAGE, &[1]);
        title.write(30 * PAGE, &[1]);
        title.protect(30 * PAGE, PAGE, PAGE_NOACCESS);
        assert_eq!(staged.capture_written(&object, Sent::Close, false), n);
        assert!(previous(&staged).iter().all(|&b| b == 0));
    }
}
