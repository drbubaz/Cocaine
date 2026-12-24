//! Workers that take allocator leases off the submitting threads
//! (`LARP_OPT_RELEASE_HELD`, default on).
//!
//! Ported from larp-more-better v0.6.3 `crates/larp-gpu/src/host/submit_workers.rs`
//! (GPL-3.0-or-later). LMB's `Spare` (one upload arena made ahead) is left
//! out: Tequila's texture events already make their next arena in the
//! background (`LARP_UPLOAD_ARENA_AHEAD`, `crate::texevents`).
//!
//! A lease (`crate::allocators::Lease`) of a list sent ahead of a submission
//! gives its allocator back when it is dropped: the allocator's reset and
//! the free list's lock, on whichever thread drops it. [`Reaper`] drops the
//! leases of finished submissions on a `larp-submit-reap` thread instead of
//! the thread that is preparing the next submission. Its queue is bounded:
//! a full or gone worker hands the lease back to the caller, which drops it
//! as before, outside the list pool's lock.

use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread::{Builder, JoinHandle};

/// Leases queued for the worker at most.
const REAP_QUEUE: usize = 32;

/// Each message owns one completed lease. A full or failed worker falls back
/// to the caller, outside the list-pool mutex.
pub(super) struct Reaper<T> {
    send: Option<SyncSender<T>>,
    worker: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> Reaper<T> {
    pub(super) fn start() -> Option<Self> {
        let (send, receive) = sync_channel(REAP_QUEUE);
        let worker = Builder::new()
            .name("larp-submit-reap".into())
            .spawn(move || {
                crate::allocators::on_a_reaper();
                for item in receive {
                    drop(item);
                }
            })
            .inspect_err(|error| tracing::warn!(%error, "submit: allocator reaper unavailable"))
            .ok()?;
        Some(Self { send: Some(send), worker: Some(worker) })
    }

    /// `item` is dropped by the worker, or here if its queue is full or it
    /// is gone.
    pub(super) fn defer(&self, item: T) {
        // TrySendError owns the lease on failure, so dropping the result
        // takes the same synchronous path as a submission with offload off.
        if let Some(send) = &self.send {
            drop(send.try_send(item));
        }
    }
}

impl<T> Drop for Reaper<T> {
    fn drop(&mut self) {
        drop(self.send.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// The lease of a pool entry whose submission `at` has finished
/// (`finished`), taken out once.
pub(super) fn take_completed<T>(at: u64, finished: u64, slot: &mut Option<T>) -> Option<T> {
    if at <= finished { slot.take() } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::Receiver;

    const WAIT: std::time::Duration = std::time::Duration::from_secs(5);

    #[test]
    fn only_the_completed_prefix_can_leave_a_pool() {
        let mut slots = [Some(1), Some(2), Some(3)];
        assert_eq!(take_completed(4, 3, &mut slots[0]), None);
        assert_eq!(take_completed(3, 3, &mut slots[1]), Some(2));
        assert_eq!(take_completed(2, 3, &mut slots[2]), Some(3));
        assert_eq!(take_completed(3, 3, &mut slots[1]), None);
        assert_eq!(take_completed(4, 4, &mut slots[0]), Some(1));
    }

    struct DropNotice(usize, std::sync::mpsc::Sender<(usize, std::thread::ThreadId)>, Option<Receiver<()>>);

    impl Drop for DropNotice {
        fn drop(&mut self) {
            let _ = self.1.send((self.0, std::thread::current().id()));
            if let Some(release) = self.2.take() {
                let _ = release.recv_timeout(WAIT);
            }
        }
    }

    #[test]
    fn queue_caps_at_thirty_two_with_one_active_and_drains_on_drop() {
        let reaper = Reaper::start().unwrap();
        let (completed, drops) = std::sync::mpsc::channel();
        let (unblock, blocked) = sync_channel(1);
        reaper.defer(DropNotice(0, completed.clone(), Some(blocked)));
        let (first, worker) = drops.recv_timeout(WAIT).unwrap();
        assert_eq!(first, 0);
        let caller = std::thread::current().id();
        assert_ne!(worker, caller);
        for i in 1..=32 {
            reaper.defer(DropNotice(i, completed.clone(), None));
        }
        reaper.defer(DropNotice(33, completed, None));
        assert_eq!(drops.recv_timeout(WAIT).unwrap(), (33, caller));
        assert!(drops.try_recv().is_err());
        unblock.send(()).unwrap();
        drop(reaper);
        assert_eq!(drops.into_iter().collect::<Vec<_>>(), (1..=32).map(|i| (i, worker)).collect::<Vec<_>>());
    }

    #[test]
    fn disconnected_reaper_drops_on_the_caller() {
        let (send, receive) = sync_channel(1);
        drop(receive);
        let reaper = Reaper { send: Some(send), worker: None };
        let (completed, drops) = std::sync::mpsc::channel();
        reaper.defer(DropNotice(7, completed, None));
        assert_eq!(drops.recv_timeout(WAIT).unwrap(), (7, std::thread::current().id()));
    }
}
