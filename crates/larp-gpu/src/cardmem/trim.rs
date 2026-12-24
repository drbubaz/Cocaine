//! The background VRAM trimmer (`LARP_VRAM_TRIM`, default on): a
//! `larp-vram-trim` thread at below-normal priority looks at the card's
//! last figures every 250 ms. Above 80% of target on larger cards it
//! retires bounded batches of cold, unused mip textures. A larger card
//! whose DXGI budget fell to 12 GiB or less keeps that pass at Critical.
//! At 88% of the budget and past it, the worker gives
//! back what the layer holds only as caches (empty small-buffer heaps, cold
//! empty card heaps, RT spare slabs past the budget) before WDDM paging
//! forces it. Never the title's memory. Once a second it also lets the
//! copies' idle empty card heaps go (`crate::ownedslab::sweep`), whatever
//! `LARP_VRAM_TRIM` says, and at once on entering [`Tier::Over`] (Tequila
//! v0.4.4 Wave C: a burst past the budget gets their room back that tick).
//!
//! Adapted from larp-more-better v0.7.0 (`cardmem/trim.rs`, commit 862f596)
//! by way of the Tequila Wave 13F port, GPL-3.0-or-later; there adapted from
//! Kelvaroq's `card_budget/trim.rs` (GPL-3.0-or-later). The tier machine and
//! its hysteresis are kept ([`rules`]); LMB's title-object sources are not
//! wired in Tequila, so a pass only relieves empty heaps and spare caches.
//!
//! LMB v0.7.0 Hotfix 1: releases that find nothing to give back are spaced
//! by a cooldown that doubles (1 s up to 30 s), so the worker never spins
//! on empty heaps while the card stays full.

pub(crate) mod rules;

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{LazyLock, OnceLock};
use std::time::{Duration, Instant};

use rules::{Load, Tier};

/// `LARP_VRAM_TRIM`: unset or anything but `0`, `off`, `false`, `no` is on.
fn parse_trim_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether the tiered releases run (`LARP_VRAM_TRIM`, default on).
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_trim_enabled(std::env::var("LARP_VRAM_TRIM").ok().as_deref());
        tracing::info!(
            on,
            "card memory: background VRAM trim (LARP_VRAM_TRIM: cold mips from 80% of target above 12 GiB, also at \
             critical pressure on larger cards with reduced DXGI budgets; from 88% empty \
             heaps and spare caches go back on a 1 to 30 s cooldown; past the budget at once)"
        );
        on
    })
}

/// What the trimmer works on: a seam for tests without D3D12.
pub(crate) trait Sources {
    /// Milliseconds since an arbitrary start, for the release cooldown.
    fn now_ms(&self) -> u64;
    /// Gives back empty heaps and spare caches for `tier`: the bytes given
    /// back where known (0 counts toward the cooldown).
    fn release_empty_heaps(&mut self, tier: Tier) -> u64;
    /// Lets the copies' idle empty card heaps go (`crate::ownedslab::sweep`).
    fn sweep(&mut self);
}

/// Least and most spacing of releases that gave nothing back (LMB v0.7.0
/// Hotfix 1).
pub(crate) const HEAP_COOLDOWN_LEAST_MS: u64 = 1_000;
pub(crate) const HEAP_COOLDOWN_MOST_MS: u64 = 30_000;
/// Ticks between two sweeps of the copies' heaps (one second).
const SWEEP_TICKS: u64 = 1000 / rules::TICK_MS;

/// The trimmer's state, owned by the worker (or driven directly in tests).
pub(crate) struct State {
    tier: Tier,
    ticks: u64,
    /// No release before this ([`Sources::now_ms`]).
    heaps_after_ms: u64,
    /// The cooldown applied after the last release.
    heaps_cooldown_ms: u64,
}

impl State {
    pub(crate) const fn new() -> Self {
        Self { tier: Tier::Calm, ticks: 0, heaps_after_ms: 0, heaps_cooldown_ms: 0 }
    }
}

/// What one [`step`] did.
#[derive(Debug, Default)]
pub(crate) struct Tick {
    pub(crate) tier: Option<Tier>,
    pub(crate) was: Option<Tier>,
    /// Whether empty heaps were asked to go back.
    pub(crate) released: bool,
    pub(crate) released_bytes: u64,
}

/// Advances the trimmer by one tick (250 ms nominal). `tiered`: the tiered
/// releases are on (`LARP_VRAM_TRIM`). Under [`Tier::Critical`] nothing is
/// released.
pub(crate) fn step(state: &mut State, load: Option<Load>, sources: &mut impl Sources, tiered: bool) -> Tick {
    state.ticks = state.ticks.saturating_add(1);
    let was = state.tier;
    let tier = load.filter(|_| tiered).map_or(Tier::Calm, |l| rules::tier(&l, was));
    state.tier = tier;
    let entered_over = tier == Tier::Over && was < Tier::Over;
    if entered_over || state.ticks.is_multiple_of(SWEEP_TICKS) {
        sources.sweep();
    }
    let mut out = Tick { tier: Some(tier), was: Some(was), ..Tick::default() };
    if tier < Tier::Critical {
        return out;
    }
    let now = sources.now_ms();
    // Entering Over releases at once; otherwise releases are spaced, the
    // spacing doubling while they find nothing (Hotfix 1).
    if now < state.heaps_after_ms && !entered_over {
        return out;
    }
    out.released = true;
    out.released_bytes = sources.release_empty_heaps(tier);
    state.heaps_cooldown_ms = if out.released_bytes > 0 {
        HEAP_COOLDOWN_LEAST_MS
    } else {
        state.heaps_cooldown_ms.saturating_mul(2).clamp(HEAP_COOLDOWN_LEAST_MS, HEAP_COOLDOWN_MOST_MS)
    };
    state.heaps_after_ms = now.saturating_add(state.heaps_cooldown_ms);
    out
}

static TIER: AtomicU8 = AtomicU8::new(Tier::Calm as u8);
static AT_ONCE: AtomicBool = AtomicBool::new(false);
static THREAD: OnceLock<std::thread::Thread> = OnceLock::new();
/// `[ticks, wakes, releases, bytes released]`.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Starts the `larp-vram-trim` worker once; later calls cost one atomic
/// load. Called as each frame begins (`super::pressure_tick`).
pub(crate) fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.load(Ordering::Relaxed) || STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let made = std::thread::Builder::new().name("larp-vram-trim".to_owned()).spawn(|| {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        // SAFETY: setting our own background worker thread's priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
        let tiered = on();
        let mut state = State::new();
        let mut said = Said::default();
        let mut next = Instant::now() + Duration::from_millis(rules::TICK_MS);
        loop {
            std::thread::park_timeout(next.saturating_duration_since(Instant::now()));
            let fresh = AT_ONCE.swap(false, Ordering::AcqRel);
            let periodic = periodic_due(&mut next, Instant::now());
            if fresh || periodic {
                live_tick(fresh, periodic, tiered, &mut state, &mut said);
            }
        }
    });
    match made {
        Ok(handle) => {
            let _ = THREAD.set(handle.thread().clone());
        }
        Err(e) => tracing::warn!(error = %e, "card memory: no thread for the VRAM trim"),
    }
}

/// Unparks `larp-vram-trim` at once with fresh figures (a commit refusal,
/// `super::commit`).
pub(crate) fn wake() {
    AT_ONCE.store(true, Ordering::Release);
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
}

fn since_start_ms() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_millis() as u64
}

/// The live sources.
struct Live {
    current: Option<super::Figures>,
}

impl Sources for Live {
    fn now_ms(&self) -> u64 {
        since_start_ms()
    }

    fn release_empty_heaps(&mut self, tier: Tier) -> u64 {
        let card = || crate::hostmem::now().total(crate::hostmem::Place::Card);
        let before = card();
        // Critical keeps one empty small-buffer heap; Over keeps none and
        // lets the RT spare slabs go too, as the spill trim does.
        crate::card_pool::trim(usize::from(tier < Tier::Over));
        crate::heaps::trim_idle_card_spare();
        let objects = if tier >= Tier::Over { crate::rt::trim_spare_slabs() } else { 0 };
        let bytes = before.saturating_sub(card());
        // Something went where its bytes are not counted: a token byte, so
        // the cooldown resets rather than grows.
        if bytes == 0 && objects > 0 { 1 } else { bytes }
    }

    fn sweep(&mut self) {
        crate::ownedslab::sweep(self.current);
    }
}

/// Bypass periodic cooldown on a real allocation refusal. Leave the
/// worker's tier, deadline and cold-mip cadence untouched. Over includes
/// the RT spares and the last empty small-buffer heap.
pub(super) fn trim_urgent(current: Option<super::Figures>) -> u64 {
    let mut live = Live { current };
    live.sweep();
    live.release_empty_heaps(Tier::Over)
}

#[derive(Default)]
struct Said {
    ticks: u64,
    releases: u64,
}

/// Read the last sample without resetting frame placement accounting.
/// If placement owns LOOK, query independently so a periodic cold pass
/// still gets figures even during a refusal burst.
fn figures_readonly(fresh: bool) -> (Option<super::Figures>, Live) {
    if !fresh && let Ok(look) = super::LOOK.try_lock() {
        let current = look.figures.filter(|_| {
            super::sample_current(look.frame, look.at, crate::frame::current(), Instant::now())
        });
        return (look.figures, Live { current });
    }
    let current = super::fresh_figures();
    (current, Live { current })
}

// An explicit wake requests a fresh sample. Repeated commit refusals must
// neither reset the periodic deadline nor run cold maintenance per refusal.
fn periodic_due(next: &mut Instant, now: Instant) -> bool {
    if now < *next {
        return false;
    }
    *next = now + Duration::from_millis(rules::TICK_MS);
    true
}

fn cold_mips_due(f: super::Figures, tier: Tier, dedicated: impl FnOnce() -> u64) -> bool {
    // A 12 or 16 GiB adapter can lose DXGI budget under load. Don't switch
    // off cold relief precisely when that crosses 10 GiB. Preserve smaller
    // cards, unknown budgets and explicit lower caps.
    f.trim_cold()
        || (tier >= Tier::Critical && f.budget != 0 && f.budget == f.system && dedicated() > 10 << 30)
}

fn live_tick(at_once: bool, periodic: bool, tiered: bool, state: &mut State, said: &mut Said) {
    let (figures, mut live) = figures_readonly(at_once);
    let load = figures.map(|f| Load { used: f.used, budget: f.budget });
    let tick = step(state, load, &mut live, tiered);
    let tier = tick.tier.unwrap_or(Tier::Calm);
    // Commit refusals can wake this thread repeatedly within one frame.
    // Only the regular worker tick does preventive cache maintenance.
    if tiered && periodic
        && let Some(f) = figures.filter(|&f| cold_mips_due(f, tier, super::dedicated_bytes))
    {
        crate::mips::trim_cold(f);
    }
    if periodic {
        crate::coldtargets::tick(figures);
    }
    TIER.store(tier as u8, Ordering::Relaxed);
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(u64::from(at_once), Ordering::Relaxed);
    if tick.released {
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
        COUNTS[3].fetch_add(tick.released_bytes, Ordering::Relaxed);
    }
    said.ticks += 1;
    let changed = tick.was != tick.tier;
    let releases = COUNTS[2].load(Ordering::Relaxed);
    if changed || (said.ticks >= 30_000 / rules::TICK_MS && releases != said.releases) {
        said.ticks = 0;
        said.releases = releases;
        let l = load.unwrap_or(Load { used: 0, budget: 0 });
        tracing::info!(
            "vram trim: tier {}{}; use {}% ({} / {} MB); {} releases ({} MB)",
            tier.name(),
            if changed { format!(" (was {})", tick.was.unwrap_or(Tier::Calm).name()) } else { String::new() },
            l.used_pct(),
            l.used >> 20,
            l.budget >> 20,
            releases,
            COUNTS[3].load(Ordering::Relaxed) >> 20,
        );
    }
}

/// The trimmer for the card-memory line.
pub(crate) fn summary_line() -> String {
    format!(
        "; vram trim (LARP_VRAM_TRIM {}): tier {}, {} ticks ({} wakes), {} releases ({} MB)",
        if on() { "on" } else { "off" },
        Tier::of(TIER.load(Ordering::Relaxed)).name(),
        COUNTS[0].load(Ordering::Relaxed),
        COUNTS[1].load(Ordering::Relaxed),
        COUNTS[2].load(Ordering::Relaxed),
        COUNTS[3].load(Ordering::Relaxed) >> 20,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        ms: u64,
        releases: u32,
        gives: u64,
        sweeps: u32,
    }

    impl Sources for Fake {
        fn now_ms(&self) -> u64 {
            self.ms
        }
        fn release_empty_heaps(&mut self, _: Tier) -> u64 {
            self.releases += 1;
            self.gives
        }
        fn sweep(&mut self) {
            self.sweeps += 1;
        }
    }

    const GIB: u64 = 1 << 30;

    fn fake() -> Fake {
        Fake { ms: 0, releases: 0, gives: 0, sweeps: 0 }
    }

    #[test]
    fn refusal_wakes_cannot_starve_or_multiply_cold_passes() {
        let start = Instant::now();
        let mut next = start + Duration::from_millis(rules::TICK_MS);
        let due: Vec<_> = (1u64..=20)
            .filter(|&i| periodic_due(&mut next, start + Duration::from_millis(i * 50)))
            .collect();
        assert_eq!(due, [5, 10, 15, 20]);
        let late = start + Duration::from_secs(10);
        assert!(periodic_due(&mut next, late));
        assert!(!periodic_due(&mut next, late));
    }

    #[test]
    fn critical_dxgi_cut_on_a_large_card_keeps_cold_relief() {
        let f = super::super::Figures { budget: 9 * GIB, system: 9 * GIB, used: 8 * GIB + (512 << 20) };
        let tier = rules::tier(&Load { used: f.used, budget: f.budget }, Tier::Calm);
        assert_eq!(tier, Tier::Critical);
        assert!(cold_mips_due(f, tier, || 12 * GIB));
        assert!(cold_mips_due(f, tier, || 16 * GIB));
        for dedicated in [0, 8 * GIB, 10 * GIB] {
            assert!(!cold_mips_due(f, tier, || dedicated));
        }
        assert!(!cold_mips_due(f, Tier::Warm, || 16 * GIB));
        assert!(!cold_mips_due(super::super::Figures { system: 15 * GIB, ..f }, tier, || 16 * GIB));
        assert!(!cold_mips_due(super::super::Figures { budget: 0, system: 0, ..f }, tier, || 16 * GIB));
        let mid = super::super::Figures { budget: 11 * GIB, system: 11 * GIB, used: 9 * GIB };
        assert!(cold_mips_due(mid, Tier::Warm, || panic!("12 GB card above 80% is already eligible")));
        // A 16 GB card past four fifths and what its textures' heaps may hold free.
        let large = super::super::Figures { budget: 15 * GIB, system: 15 * GIB, used: 13 * GIB };
        assert!(cold_mips_due(large, Tier::Warm, || panic!("already eligible")));
        assert!(!cold_mips_due(super::super::Figures { used: 12 * GIB, ..large }, Tier::Warm, || 16 * GIB));
    }

    #[test]
    fn trim_switch_defaults_on() {
        assert!(parse_trim_enabled(None));
        assert!(parse_trim_enabled(Some("1")));
        assert!(!parse_trim_enabled(Some("0")));
        assert!(!parse_trim_enabled(Some(" OFF ")));
    }

    #[test]
    fn under_critical_nothing_is_released_but_the_slabs_are_swept() {
        let mut state = State::new();
        let mut fake = fake();
        let load = Load { used: 13 * GIB, budget: 16 * GIB };
        for _ in 0..100 {
            let tick = step(&mut state, Some(load), &mut fake, true);
            assert!(!tick.released);
        }
        assert_eq!(fake.releases, 0);
        assert_eq!(fake.sweeps, 100 / SWEEP_TICKS as u32);
    }

    #[test]
    fn off_sweeps_and_never_releases() {
        let mut state = State::new();
        let mut fake = fake();
        let load = Load { used: 17 * GIB, budget: 16 * GIB };
        for _ in 0..40 {
            assert_eq!(step(&mut state, Some(load), &mut fake, false).tier, Some(Tier::Calm));
        }
        assert_eq!((fake.releases, fake.sweeps), (0, 10));
    }

    #[test]
    fn fruitless_releases_back_off_under_pressure() {
        let mut state = State::new();
        let mut fake = fake();
        let load = Load { used: 15 * GIB, budget: 16 * GIB };
        // 40 ticks of 250 ms (10 s) at 94%, nothing to give back.
        for _ in 0..40 {
            step(&mut state, Some(load), &mut fake, true);
            fake.ms += 250;
        }
        // 1 s, 2 s, 4 s spacing: at 0, 1, 3, 7 s; never every tick.
        assert_eq!(fake.releases, 4);
        assert_eq!(state.heaps_cooldown_ms, 8_000);
        // Entering Over releases at once, cooldown or not.
        let over = Load { used: 16 * GIB, budget: 16 * GIB };
        assert!(step(&mut state, Some(over), &mut fake, true).released);
        assert!(!step(&mut state, Some(over), &mut fake, true).released);
        // A release that gives something back resets the spacing.
        fake.gives = 64 << 20;
        fake.ms = state.heaps_after_ms;
        let tick = step(&mut state, Some(over), &mut fake, true);
        assert!(tick.released);
        assert_eq!(tick.released_bytes, 64 << 20);
        assert_eq!(state.heaps_cooldown_ms, HEAP_COOLDOWN_LEAST_MS);
    }

    #[test]
    fn entering_over_sweeps_the_copy_heaps_at_once() {
        let mut state = State::new();
        let mut fake = fake();
        let warm = Load { used: 15 * GIB, budget: 16 * GIB };
        step(&mut state, Some(warm), &mut fake, true);
        assert_eq!(fake.sweeps, 0);
        let over = Load { used: 16 * GIB, budget: 16 * GIB };
        let tick = step(&mut state, Some(over), &mut fake, true);
        assert!(tick.released);
        assert_eq!(fake.sweeps, 1, "the copies' empty heaps go the tick the budget is crossed");
        // Held over: back to once a second.
        step(&mut state, Some(over), &mut fake, true);
        assert_eq!(fake.sweeps, 1);
        step(&mut state, Some(over), &mut fake, true);
        assert_eq!(fake.sweeps, 2);
    }

    #[test]
    fn the_cooldown_is_capped() {
        let mut state = State::new();
        let mut fake = fake();
        let load = Load { used: 15 * GIB, budget: 16 * GIB };
        for _ in 0..2_000 {
            step(&mut state, Some(load), &mut fake, true);
            fake.ms += 250;
        }
        assert_eq!(state.heaps_cooldown_ms, HEAP_COOLDOWN_MOST_MS);
        assert!(fake.releases < 30, "{}", fake.releases);
    }
}
