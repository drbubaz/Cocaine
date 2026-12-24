//! Wave 6H: idle pipeline hydration, ported from larp-more-better v0.6.3
//! `crates/larp-gpu/src/pipeline/make/hydrate.rs` (GPL-3.0-or-later).
//!
//! At startup every listed graphics pipeline nothing asked for is made for
//! its blob and released ([`Pending::make`]): its first draw in play makes it
//! again from that blob, on the title's thread or with the draw left out for
//! a few frames (`crate::viking_drop`). On a PC with RAM to spare, one
//! worker (never worker zero) spends the idle stretches of play loading
//! such pipelines back from their blobs and keeping them, a few
//! milliseconds apart, so a fight's first effects find theirs made.
//!
//! Bounded on every side: at most [`MAX_ATTEMPTS`] pipelines and
//! [`BLOB_BYTES`] of the process's private bytes per run; only with more
//! than 32 GiB of RAM (`LARP_HYDRATE_PSOS`, on there; `0`/`off` disables);
//! only while nothing is queued, made or waited for ([`idle`]); only with
//! commit, free RAM and card memory to spare ([`enough_room`]), and never
//! while the cold book wants pipelines let go; and only a pipeline whose
//! blob the warm manifest names and is on disk (a load, never a compile).
//! What it keeps enters the cold book at its first bind, like any other
//! ([`cold_register`]): until then it has nothing on the card.

use super::super::blobs;
use super::*;

/// The most pipelines a run hydrates.
const MAX_ATTEMPTS: usize = 2048;
/// The most the process's private bytes may grow over a run's hydration.
const BLOB_BYTES: u64 = 384 << 20;
/// What one kept pipeline is counted as against [`BLOB_BYTES`] at least
/// (the driver's code and our objects for it): [`MAX_ATTEMPTS`] of them are
/// the whole budget.
const EST_BYTES: u64 = BLOB_BYTES / MAX_ATTEMPTS as u64;
/// Between two hydrations.
pub(super) const GAP: Duration = Duration::from_millis(8);
/// Before looking again when play is not idle or memory is short.
const RETRY: Duration = Duration::from_millis(500);
/// Commit (page file) headroom, free RAM and card memory a hydration
/// leaves at least.
const COMMIT_FLOOR: u64 = 6 << 30;
const PHYS_FLOOR: u64 = 4 << 30;
const CARD_FLOOR: u64 = 1 << 30;

/// Whether hydration runs: more than 32 GiB of RAM (`ram`, in GiB) and
/// `LARP_HYDRATE_PSOS` (`setting`) not `0`/`off`/`false`/`no`. Never on
/// 16-32 GiB PCs, whatever the setting.
fn enabled(ram: Option<u64>, setting: Option<&str>) -> bool {
    ram.is_some_and(|gib| gib > 32)
        && !setting.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether play is idle for the pipelines: gameplay has begun
/// ([`in_play_now`]) and nothing is queued, waited for or being made.
pub(super) fn idle() -> bool {
    in_play_now()
        && WAITING.load(Ordering::Relaxed) == 0
        && DONE_WAITERS.load(Ordering::Relaxed) == 0
        && making_now() == 0
}

/// Commit headroom and free RAM (`memory`: `avail_memory_headroom`'s
/// `(commit, phys)`) and the card's spare bytes (`card`) all above their
/// floors; nothing known counts as short.
fn enough_room(memory: Option<(u64, u64)>, card: Option<u64>) -> bool {
    memory.is_some_and(|(commit, phys)| commit >= COMMIT_FLOOR && phys >= PHYS_FLOOR)
        && card.is_some_and(|spare| spare >= CARD_FLOOR)
}

/// The card's spare bytes under its budget now.
fn card_spare() -> Option<u64> {
    crate::cardmem::fresh_figures().filter(|f| f.budget != 0).map(|f| f.budget.saturating_sub(f.used))
}

/// Whether the process's private bytes grew by `budget` or more since
/// `start` (both in bytes), or the kept pipelines' count says so.
fn over_budget(start: u64, now: u64, kept: usize) -> bool {
    now.saturating_sub(start) >= BLOB_BYTES || (kept as u64).saturating_mul(EST_BYTES) >= BLOB_BYTES
}

/// The process's private bytes.
fn private_bytes() -> u64 {
    (process_memory_mb().1 as u64) << 20
}

/// A released pipeline nothing asked for, made already once (its blob).
fn eligible(p: &Pending) -> bool {
    p.base.is_none()
        && !p.computes()
        && p.warmed.load(Ordering::Relaxed)
        && p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.made.get().is_none()
}

/// Its blob, by the warm manifest's name, is on disk: a hydration loads, it
/// never compiles.
pub(super) fn cached(p: &Pending) -> bool {
    super::super::manifest::expected(&p.key).is_some_and(|name| blobs::on_disk(&name))
}

/// The order candidates are hydrated in: effects first (no depth: muzzle
/// flashes, smoke, particles, decals, lights), then shadows, then the rest;
/// each group by key. Highest first from the end ([`Pass::claim`] pops).
fn rank(p: &Pending) -> u8 {
    match p.preload_tier() {
        TIER_NO_DEPTH_OTHER => 3,
        TIER_NO_DEPTH_SHADOW => 2,
        TIER_PREDICTED | TIER_RELATED => 1,
        _ => 0,
    }
}

/// One run's hydration, owned by one worker ([`Job::Hydrate`]).
pub(super) struct Pass {
    pending: Option<Vec<Arc<Pending>>>,
    next: Instant,
    kept: usize,
    tried: usize,
    /// The process's private bytes at the first hydration.
    start_bytes: Option<u64>,
    done: bool,
}

impl Pass {
    /// A pass if hydration is on for this PC ([`enabled`]).
    pub(super) fn new() -> Option<Self> {
        if !enabled(total_ram_gib(), std::env::var("LARP_HYDRATE_PSOS").ok().as_deref()) {
            return None;
        }
        tracing::info!(
            most = MAX_ATTEMPTS,
            budget_mb = BLOB_BYTES >> 20,
            "pipelines: released pipelines are loaded back from their blobs while play is idle (LARP_HYDRATE_PSOS)"
        );
        Some(Self { pending: None, next: Instant::now() + RETRY, kept: 0, tried: 0, start_bytes: None, done: false })
    }

    pub(super) fn exhausted(&self) -> bool {
        self.done || self.tried >= MAX_ATTEMPTS || self.pending.as_ref().is_some_and(Vec::is_empty)
    }

    /// Until the next look.
    pub(super) fn delay(&self) -> Duration {
        self.next.saturating_duration_since(Instant::now())
    }

    pub(super) fn postpone(&mut self) {
        self.next = Instant::now() + RETRY;
    }

    /// Whether to claim now (called without the queue's lock): memory to
    /// spare, the budget not spent, no cold sweep wanted, and the candidates
    /// taken (the first time: `false`, to look at demand again after).
    pub(super) fn prepare(&mut self) -> bool {
        self.postpone();
        let start = *self.start_bytes.get_or_insert_with(private_bytes);
        if over_budget(start, private_bytes(), self.kept) {
            self.finish("budget spent");
            return false;
        }
        if !enough_room(avail_memory_headroom(), card_spare()) || crate::cardmem::cold_pipelines_wanted() {
            return false;
        }
        if self.pending.is_some() {
            return true;
        }
        let mut pending: Vec<_> = {
            let Ok(shared) = SHARED.try_lock() else { return false };
            shared
                .iter()
                .flat_map(|map| map.values())
                .filter(|p| eligible(p))
                .cloned()
                .collect()
        };
        // Rank and look at the disk without holding SHARED.
        pending.retain(|p| cached(p));
        pending.sort_unstable_by(|p, q| rank(p).cmp(&rank(q)).then_with(|| q.key.cmp(&p.key)));
        if pending.len() > MAX_ATTEMPTS {
            pending.drain(..pending.len() - MAX_ATTEMPTS);
        }
        tracing::info!(candidates = pending.len(), "pipelines: idle hydration of released pipelines (LARP_HYDRATE_PSOS)");
        self.pending = Some(pending);
        false
    }

    /// The next candidate still eligible, claimed (`MAKING`) under the
    /// queue's lock, which the caller holds: a draw asking for it meanwhile
    /// waits for this worker ([`start`] lends it its priority).
    pub(super) fn claim(&mut self) -> Option<Arc<Pending>> {
        let pending = self.pending.as_mut()?;
        while let Some(p) = pending.pop() {
            if p.queue_state.load(Ordering::Relaxed) == NOT_QUEUED && eligible(&p) {
                p.queue_state.store(MAKING, Ordering::Relaxed);
                self.tried += 1;
                return Some(p);
            }
        }
        None
    }

    /// Loads `p` ([`Pass::claim`]ed) from its blob and keeps it; one that
    /// cannot be made stands as released again, unless a draw asked for it
    /// meanwhile: that ask is then made as any other.
    pub(super) fn make(&mut self, p: &Arc<Pending>) {
        let _zone = larp_tracy::zone!("pipeline: idle hydration");
        forget_described();
        let (made, _) = blobs::unless_on_disk(false, || HostPipeline::new(&p.shaders, p.graphics.as_deref(), false));
        forget_described();
        self.next = Instant::now() + GAP;
        if let Some(made) = made {
            let _ = p.made.set(Some(made));
            std::sync::atomic::fence(Ordering::SeqCst);
            notify_done();
            HYDRATED.fetch_add(1, Ordering::Relaxed);
            self.kept += 1;
            if self.kept.is_power_of_two() {
                tracing::info!(kept = self.kept, "pipelines: hydrated released graphics pipelines from their blobs");
            }
            return;
        }
        {
            let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            if p.asked.load(Ordering::Relaxed) == u64::MAX {
                p.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
                return;
            }
        }
        // A draw asked meanwhile and waits for this claim: complete it.
        p.make_caught();
    }

    fn finish(&mut self, why: &'static str) {
        if !self.done {
            self.done = true;
            tracing::info!(kept = self.kept, tried = self.tried, why, "pipelines: idle hydration ended");
        }
    }
}

/// Pipelines kept by idle hydration since the start.
pub(super) static HYDRATED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::test_shader;

    const GIB: u64 = 1 << 30;

    #[test]
    fn idle_hydration_respects_switch_and_memory_floor() {
        assert!(enabled(Some(64), None));
        assert!(enabled(Some(33), Some("1")));
        assert!(!enabled(Some(63), Some("0")));
        assert!(!enabled(Some(63), Some(" OFF ")));
        // 16-32 GiB PCs never hydrate, whatever the setting.
        assert!(!enabled(Some(32), Some("1")));
        assert!(!enabled(Some(16), None));
        assert!(!enabled(None, Some("1")));
    }

    #[test]
    fn idle_hydration_keeps_commit_ram_and_card_headroom() {
        let roomy = Some((8 * GIB, 6 * GIB));
        assert!(enough_room(roomy, Some(2 * GIB)));
        assert!(!enough_room(roomy, None));
        assert!(!enough_room(roomy, Some(GIB - 1)));
        assert!(!enough_room(None, Some(2 * GIB)));
        // Low commit (page file) headroom: never spike the commit charge.
        assert!(!enough_room(Some((COMMIT_FLOOR - 1, 6 * GIB)), Some(2 * GIB)));
        // Low free RAM.
        assert!(!enough_room(Some((8 * GIB, PHYS_FLOOR - 1)), Some(2 * GIB)));
    }

    #[test]
    fn idle_hydration_stops_at_its_byte_and_count_budget() {
        let start = 10 * GIB;
        assert!(!over_budget(start, start, 0));
        assert!(!over_budget(start, start + BLOB_BYTES - 1, 10));
        assert!(over_budget(start, start + BLOB_BYTES, 10));
        // Private bytes falling (a trim) never underflow.
        assert!(!over_budget(start, start - GIB, 0));
        assert!(!over_budget(start, start, MAX_ATTEMPTS - 1));
        assert!(over_budget(start, start, MAX_ATTEMPTS));
    }

    #[test]
    fn idle_hydration_takes_only_released_unasked_graphics_pipelines() {
        let p = Pending::new(vec![test_shader("pixel", "0123456789abcdef")], None);
        assert!(!eligible(&p), "never made for its blob");
        p.warmed.store(true, Ordering::Relaxed);
        assert!(eligible(&p));
        p.asked.store(3, Ordering::Relaxed);
        assert!(!eligible(&p), "a draw asked: demand makes it");
        let compute = Pending::new(vec![test_shader("compute", "0123456789abcdef")], None);
        compute.warmed.store(true, Ordering::Relaxed);
        assert!(!eligible(&compute));
        let made = Pending::new(vec![test_shader("pixel", "0123456789abcdef")], None);
        made.warmed.store(true, Ordering::Relaxed);
        assert!(made.made.set(None).is_ok());
        assert!(!eligible(&made));
    }

    #[test]
    fn idle_hydration_claims_under_the_queue_protocol() {
        let mut pass = Pass { pending: None, next: Instant::now(), kept: 0, tried: 0, start_bytes: None, done: false };
        assert!(pass.claim().is_none());
        let queued = Arc::new(Pending::new(vec![test_shader("pixel", "00000000000000aa")], None));
        queued.warmed.store(true, Ordering::Relaxed);
        queued.queue_state.store(QUEUED, Ordering::Relaxed);
        let free = Arc::new(Pending::new(vec![test_shader("pixel", "00000000000000bb")], None));
        free.warmed.store(true, Ordering::Relaxed);
        pass.pending = Some(vec![free.clone(), queued.clone()]);
        // The queued one (a draw or the title queued it) is passed over.
        let claimed = pass.claim().expect("the released one");
        assert!(Arc::ptr_eq(&claimed, &free));
        assert_eq!(free.queue_state.load(Ordering::Relaxed), MAKING);
        assert_eq!(queued.queue_state.load(Ordering::Relaxed), QUEUED);
        assert!(pass.exhausted());
        assert_eq!(pass.tried, 1);
    }
}
