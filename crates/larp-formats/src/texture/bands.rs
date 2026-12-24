// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
// Adapted from larp-more-better v0.6.3, GPL-3.0-or-later.
use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

use super::DETILE_HELPERS;

type Work<'a> = dyn Fn(usize) + Sync + 'a;

struct Job {
    next: AtomicUsize,
    count: usize,
    done: Mutex<usize>,
    panics: Mutex<Vec<Box<dyn Any + Send>>>,
    finished: Condvar,
    work: *const Work<'static>,
}

// SAFETY: `work` is `Sync` and is only called for a claimed band, while its caller waits in
// `run` for every claimed band to be done.
unsafe impl Send for Job {}
// SAFETY: as above.
unsafe impl Sync for Job {}

impl Job {
    fn claim(&self) -> Option<usize> {
        self.next
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < self.count).then_some(n + 1)
            })
            .ok()
    }

    fn run_claimed(&self) {
        while let Some(i) = self.claim() {
            // SAFETY: band `i` is claimed and not yet done, so `run` has not returned.
            let work = unsafe { &*self.work };
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(i)))
            {
                self.panics
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(payload);
            }
            let mut done = self.done.lock().unwrap_or_else(PoisonError::into_inner);
            *done += 1;
            if *done == self.count {
                self.finished.notify_one();
            }
        }
    }
}

struct Queue {
    jobs: Mutex<VecDeque<Arc<Job>>>,
    ready: Condvar,
}

fn queue() -> Option<&'static Queue> {
    static QUEUE: OnceLock<Option<&'static Queue>> = OnceLock::new();
    *QUEUE.get_or_init(|| {
        let queue: &'static Queue = Box::leak(Box::new(Queue {
            jobs: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
        }));
        let started = (0..DETILE_HELPERS)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("larp-detile-band-{i}"))
                    .spawn(move || serve(queue))
                    .is_ok()
            })
            .count();
        (started > 0).then_some(queue)
    })
}

fn serve(queue: &'static Queue) {
    below_normal();
    loop {
        let job = {
            let mut jobs = queue.jobs.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if let Some(job) = jobs.pop_front() {
                    break job;
                }
                jobs = queue
                    .ready
                    .wait(jobs)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };
        job.run_claimed();
    }
}

#[cfg(windows)]
fn below_normal() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(thread: isize, priority: i32) -> i32;
    }
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    // SAFETY: the calling thread's pseudo handle, and a valid priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
}

#[cfg(not(windows))]
fn below_normal() {}

pub(super) fn run(count: usize, work: &Work<'_>) {
    if count <= 1 {
        (0..count).for_each(work);
        return;
    }
    // SAFETY: only the lifetime is erased; `run` returns only once every claimed band is done,
    // and no band can be claimed after that.
    let work = unsafe { std::mem::transmute::<*const Work<'_>, *const Work<'static>>(work) };
    let job = Arc::new(Job {
        next: AtomicUsize::new(0),
        count,
        done: Mutex::new(0),
        panics: Mutex::new(Vec::new()),
        finished: Condvar::new(),
        work,
    });
    if let Some(queue) = queue() {
        let mut jobs = queue.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        for _ in 1..count.min(DETILE_HELPERS + 1) {
            jobs.push_back(job.clone());
        }
        drop(jobs);
        queue.ready.notify_all();
    }
    job.run_claimed();
    // Use our own condition variable so a detile never consumes an
    // unrelated park/unpark token from the calling thread.
    let done = job.done.lock().unwrap_or_else(PoisonError::into_inner);
    drop(
        job.finished
            .wait_while(done, |n| *n < count)
            .unwrap_or_else(PoisonError::into_inner),
    );
    let mut panics =
        std::mem::take(&mut *job.panics.lock().unwrap_or_else(PoisonError::into_inner));
    if !panics.is_empty() {
        let first = panics.swap_remove(0);
        panics.into_iter().for_each(std::mem::forget);
        std::panic::resume_unwind(first);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_band_runs_once_on_the_pool_or_the_caller() {
        for count in [0, 1, 2, 3, 4, 9] {
            let mut out = vec![0u32; count];
            let slots: Vec<_> = out.iter_mut().map(|v| Mutex::new(Some(v))).collect();
            let names = Mutex::new(Vec::new());
            run(count, &|i| {
                let v = slots[i].lock().unwrap().take().expect("one run per band");
                *v += i as u32 + 1;
                names
                    .lock()
                    .unwrap()
                    .push(std::thread::current().name().map(str::to_owned));
            });
            drop(slots);
            assert_eq!(out, (1..=count as u32).collect::<Vec<_>>());
            assert_eq!(names.lock().unwrap().len(), count);
        }
    }

    #[test]
    fn bands_from_many_callers_all_finish() {
        std::thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| {
                    for _ in 0..200 {
                        let hits = AtomicUsize::new(0);
                        run(4, &|_| {
                            hits.fetch_add(1, Ordering::Relaxed);
                        });
                        assert_eq!(hits.load(Ordering::Relaxed), 4);
                    }
                });
            }
        });
    }

    #[test]
    fn a_panicking_band_is_joined_then_raised() {
        let finished = AtomicUsize::new(0);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(4, &|i| {
                if i == 1 {
                    panic!("band");
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
                finished.fetch_add(1, Ordering::SeqCst);
            })
        }));
        assert!(caught.is_err());
        assert_eq!(finished.load(Ordering::SeqCst), 3);
    }

    struct LoudDrop;

    impl Drop for LoudDrop {
        fn drop(&mut self) {
            panic!("payload drop");
        }
    }

    #[test]
    fn a_payload_that_panics_when_dropped_still_joins_every_band() {
        for on_pool in [false, true] {
            let finished = AtomicUsize::new(0);
            let fired = std::sync::atomic::AtomicBool::new(false);
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run(8, &|_| {
                    let pooled = std::thread::current()
                        .name()
                        .is_some_and(|n| n.starts_with("larp-detile-band"));
                    if pooled == on_pool && !fired.swap(true, Ordering::SeqCst) {
                        std::panic::panic_any(LoudDrop);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    finished.fetch_add(1, Ordering::SeqCst);
                })
            }));
            assert!(fired.load(Ordering::SeqCst), "on_pool {on_pool}");
            let payload = caught.expect_err("the band's panic is raised on the caller");
            assert!(payload.is::<LoudDrop>());
            std::mem::forget(payload);
            assert_eq!(finished.load(Ordering::SeqCst), 7);
        }
    }
}
