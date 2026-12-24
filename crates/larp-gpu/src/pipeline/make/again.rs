//! Pipelines let go as cold ([`super::evict`]), made again in the background.
//!
//! The driver puts a pipeline's shader code in the card's memory at its
//! first bind and keeps it there until the pipeline is destroyed. So one let
//! go is made again from its blob as soon as the old one is gone, and not
//! bound: it has nothing on the card, and its next draw finds it made. Not
//! sooner: the driver could give the new one the code it still holds for the
//! old.
//!
//! One worker makes them ([`worker`]), one every [`GAP`], while nothing is
//! queued, made or waited for. A draw that comes before it makes its own and
//! is never left out ([`Pending::evicted`]).

use super::*;

/// Between two: each is a read of its blob and a few milliseconds of the
/// driver's.
pub(super) const GAP: Duration = Duration::from_millis(8);
/// Before the next look while other pipelines are made or the PC has hardly
/// any memory left.
const RETRY: Duration = Duration::from_millis(500);

/// Those whose old host pipeline is gone, the longest gone first.
static GONE: Mutex<VecDeque<Arc<Pending>>> = Mutex::new(VecDeque::new());
/// How many [`GONE`] holds.
static LEFT: AtomicUsize = AtomicUsize::new(0);
/// When the next may be made (`crate::host::now_us`).
static NEXT_US: AtomicU64 = AtomicU64::new(0);
/// Made again by the worker, and by draws that came before it.
static MADE: AtomicU64 = AtomicU64::new(0);
static BY_DRAWS: AtomicU64 = AtomicU64::new(0);

/// The worker that makes them: the second, where there is one that works in
/// play (`cap` of `steady`); the first always drains the queue.
pub(super) fn worker(cap: usize, steady: usize) -> usize {
    usize::from(cap.min(steady) > 1)
}

/// How many wait to be made again.
pub(super) fn left() -> usize {
    LEFT.load(Ordering::Relaxed)
}

/// The old host pipelines of `gone` are destroyed: they are made again.
pub(super) fn add(gone: impl IntoIterator<Item = Arc<Pending>>) {
    let mut list = GONE.lock().unwrap_or_else(|e| e.into_inner());
    list.extend(gone);
    LEFT.store(list.len(), Ordering::Relaxed);
}

/// Wakes the worker if any is left.
pub(super) fn wake() {
    if left() == 0 {
        return;
    }
    // Past the queue's lock it either sees them or is asleep already.
    drop(QUEUE.lock().unwrap_or_else(|e| e.into_inner()));
    Work::Any.signal().notify_all();
}

/// Until the next is due; `None`: none is left.
pub(super) fn due() -> Option<Duration> {
    let next = NEXT_US.load(Ordering::Relaxed);
    (left() != 0).then(|| Duration::from_micros(next.saturating_sub(crate::host::now_us())))
}

/// The next one still missing, claimed (`MAKING`) under the queue's lock,
/// which the caller holds: a draw that asks meanwhile waits for this worker.
/// `None`: none now ([`due`]).
pub(super) fn claim() -> Option<Arc<Pending>> {
    let memory = avail_memory_headroom().is_none_or(|(commit, phys)| commit.min(phys) >= CRITICAL_BYTES);
    let now = hydrate::idle() && memory;
    let wait = if now { GAP } else { RETRY };
    NEXT_US.store(crate::host::now_us() + wait.as_micros() as u64, Ordering::Relaxed);
    if !now {
        return None;
    }
    let mut list = GONE.lock().unwrap_or_else(|e| e.into_inner());
    let found = first_missing(&mut list);
    LEFT.store(list.len(), Ordering::Relaxed);
    found
}

/// [`claim`] from `list`: those a draw made or asked for before leave it.
fn first_missing(list: &mut VecDeque<Arc<Pending>>) -> Option<Arc<Pending>> {
    while let Some(p) = list.pop_front() {
        if p.queue_state.load(Ordering::Relaxed) == NOT_QUEUED && p.made.get().is_none() {
            p.queue_state.store(MAKING, Ordering::Relaxed);
            return Some(p);
        }
        BY_DRAWS.fetch_add(1, Ordering::Relaxed);
    }
    None
}

/// The worker made one: said with the last of them.
pub(super) fn made() {
    let made = MADE.fetch_add(1, Ordering::Relaxed) + 1;
    if left() == 0 {
        tracing::info!(
            made,
            by_draws = BY_DRAWS.load(Ordering::Relaxed),
            live = live_count(),
            "pipelines: those let go are made again from their blobs, not bound: nothing of them is on the card \
             before their next draw (by_draws: a draw came first and made its own)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::test_shader;

    fn pending(hash: &str) -> Arc<Pending> {
        Arc::new(Pending::new(vec![test_shader("pixel", hash)], None))
    }

    #[test]
    fn only_what_no_draw_made_meanwhile_is_made_again_in_order() {
        let [drawn, asked, first, second] =
            ["00000000000000a1", "00000000000000a2", "00000000000000a3", "00000000000000a4"].map(pending);
        // A draw came first: one has it made, one stands in the queue for it.
        drawn.queue_state.store(MAKING, Ordering::Relaxed);
        assert!(drawn.made.set(None).is_ok());
        asked.queue_state.store(REQUESTED, Ordering::Relaxed);
        let mut list = VecDeque::from([drawn, asked.clone(), first.clone(), second.clone()]);
        assert!(Arc::ptr_eq(&first_missing(&mut list).unwrap(), &first));
        assert_eq!(first.queue_state.load(Ordering::Relaxed), MAKING);
        assert_eq!(asked.queue_state.load(Ordering::Relaxed), REQUESTED);
        assert_eq!(list.len(), 1);
        assert!(Arc::ptr_eq(&first_missing(&mut list).unwrap(), &second));
        assert!(first_missing(&mut list).is_none());
    }

    #[test]
    fn a_worker_that_works_in_play_makes_them() {
        assert_eq!(worker(2, 8), 1);
        assert_eq!(worker(4, 8), 1);
        // Capped to one worker, or no more than one: that one.
        assert_eq!(worker(1, 8), 0);
        assert_eq!(worker(2, 1), 0);
    }
}
