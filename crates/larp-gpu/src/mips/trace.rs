//! `LARP_MIP_TRACE=1`: an opt-in line, every [`EVERY`], on how fast the
//! title's high mips arrive. Off (unset, `0`, `off`): nothing is counted and
//! nothing logged; the stamps below are never made.
//!
//! The line (`tracing::info!`, "mip trace"):
//! - `pending`: growth changes asked for and not yet shown or abandoned (now).
//! - `shown`, `p50_ms`, `p95_ms`, `max_ms`: growth changes shown in the
//!   window, and the time from the title's request ([`open_change`]) to the
//!   new levels being handed to the display queue ([`complete`]'s `show`).
//!   `kept_hits` of them came from the kept-mip cache (no read).
//! - `read_mb`: bytes the title's reads brought (`read_into`); `upload_mb`:
//!   detiled footprint bytes queued to texture uploads; `copied_mb`: bytes of
//!   kept levels copied card-to-card into grown textures.
//! - `kept_mb` / `kept_limit_mb`: the kept-mip cache and its cap now;
//!   `evicted` / `evicted_mb`: kept textures let go in the window.
//! - `pool_mb` / `pool_budget_mb`: the title's streaming pool use and budget.
//! - `card_mb` / `budget_mb`: the card's use and budget now.
//! - `level`, `drop`: the streaming pressure level and the player's texture
//!   detail drop; `policy`: `LARP_TEXTURE_POLICY`.
//!
//! [`open_change`]: super::open_change
//! [`complete`]: super::complete

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How often the line is written.
const EVERY: Duration = Duration::from_secs(3);
/// Latency samples kept per window; past it only the count and the maximum
/// grow (the percentiles are then of the first ones).
const SAMPLES: usize = 4096;

static PENDING: AtomicU64 = AtomicU64::new(0);
static READ_BYTES: AtomicU64 = AtomicU64::new(0);
static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static COPIED_BYTES: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);
static KEPT_HITS: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct Window {
    /// Request-to-shown times, in microseconds.
    micros: Vec<u32>,
    shown: u64,
    max: u32,
}

static WINDOW: Mutex<Window> = Mutex::new(Window {
    micros: Vec::new(),
    shown: 0,
    max: 0,
});
static LAST: Mutex<Option<Instant>> = Mutex::new(None);

/// Whether the trace is on, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = switch_on(std::env::var("LARP_MIP_TRACE").ok().as_deref());
        if on {
            tracing::info!("mip trace on (LARP_MIP_TRACE)");
        }
        on
    })
}

/// A default-off switch word: on for `1`, `on`, `true`, `yes`.
fn switch_on(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| {
        ["1", "on", "true", "yes"]
            .iter()
            .any(|w| w.eq_ignore_ascii_case(v))
    })
}

/// The time a growth change was asked for. Counted pending while it lives.
pub(super) struct Stamp(Instant);

impl Drop for Stamp {
    fn drop(&mut self) {
        PENDING.fetch_sub(1, Relaxed);
    }
}

/// A stamp for a change bringing levels `new`, when the trace is on and the
/// change grows the handle.
pub(super) fn stamp(new: (u32, u32)) -> Option<Stamp> {
    (new.0 < new.1 && on()).then(|| {
        PENDING.fetch_add(1, Relaxed);
        Stamp(Instant::now())
    })
}

/// A stamped change's levels were handed to the display; `kept`: from the
/// kept-mip cache.
pub(super) fn shown(stamp: Option<Stamp>, kept: bool) {
    let Some(stamp) = stamp else { return };
    let micros = u32::try_from(stamp.0.elapsed().as_micros()).unwrap_or(u32::MAX);
    if kept {
        KEPT_HITS.fetch_add(1, Relaxed);
    }
    let mut w = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    w.shown += 1;
    w.max = w.max.max(micros);
    if w.micros.len() < SAMPLES {
        w.micros.push(micros);
    }
}

pub(super) fn read(bytes: u64) {
    if on() {
        READ_BYTES.fetch_add(bytes, Relaxed);
    }
}

pub(super) fn uploaded(bytes: u64) {
    if on() {
        UPLOAD_BYTES.fetch_add(bytes, Relaxed);
    }
}

pub(super) fn copied(bytes: u64) {
    if on() {
        COPIED_BYTES.fetch_add(bytes, Relaxed);
    }
}

pub(super) fn evicted(bytes: u64) {
    if on() {
        EVICTED.fetch_add(1, Relaxed);
        EVICTED_BYTES.fetch_add(bytes, Relaxed);
    }
}

/// The value at quantile `q` (0..=1) of sorted `v`, nearest rank; 0 if empty.
fn quantile(v: &[u32], q: f64) -> u32 {
    if v.is_empty() {
        return 0;
    }
    let rank = (q * v.len() as f64).ceil() as usize;
    v[rank.clamp(1, v.len()) - 1]
}

fn mb(bytes: u64) -> u64 {
    bytes >> 20
}

fn ms(micros: u32) -> f64 {
    f64::from(micros) / 1000.0
}

/// Once a frame: write the line when [`EVERY`] has passed.
pub(super) fn tick() {
    if !on() {
        return;
    }
    let now = Instant::now();
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        match *last {
            None => {
                *last = Some(now);
                return;
            }
            Some(t) if now.duration_since(t) < EVERY => return,
            Some(_) => *last = Some(now),
        }
    }
    let (mut micros, shown, max) = {
        let mut w = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        let micros = std::mem::take(&mut w.micros);
        let (shown, max) = (w.shown, w.max);
        (w.shown, w.max) = (0, 0);
        (micros, shown, max)
    };
    micros.sort_unstable();
    let (pool, pool_budget) =
        crate::pager::pressure_sample().map_or((0, 0), |(_, _, used, budget)| (used, budget));
    let (card, budget) = crate::cardmem::figures().map_or((0, 0), |f| (f.used, f.budget));
    tracing::info!(
        pending = PENDING.load(Relaxed),
        shown,
        p50_ms = ms(quantile(&micros, 0.50)),
        p95_ms = ms(quantile(&micros, 0.95)),
        max_ms = ms(max),
        kept_hits = KEPT_HITS.swap(0, Relaxed),
        read_mb = mb(READ_BYTES.swap(0, Relaxed)),
        upload_mb = mb(UPLOAD_BYTES.swap(0, Relaxed)),
        copied_mb = mb(COPIED_BYTES.swap(0, Relaxed)),
        kept_mb = mb(super::kept_bytes()),
        kept_limit_mb = mb(super::KEPT_LIMIT.load(Relaxed)),
        evicted = EVICTED.swap(0, Relaxed),
        evicted_mb = mb(EVICTED_BYTES.swap(0, Relaxed)),
        pool_mb = mb(pool),
        pool_budget_mb = mb(pool_budget),
        card_mb = mb(card),
        budget_mb = mb(budget),
        level = crate::cardmem::pressure_level(),
        drop = crate::cardmem::texture_drop(),
        policy = crate::texture_policy::policy().name(),
        "mip trace"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_takes_the_nearest_rank() {
        assert_eq!(quantile(&[], 0.5), 0);
        assert_eq!(quantile(&[7], 0.95), 7);
        let v: Vec<u32> = (1..=100).collect();
        assert_eq!(quantile(&v, 0.50), 50);
        assert_eq!(quantile(&v, 0.95), 95);
        assert_eq!(quantile(&v, 1.0), 100);
        assert_eq!(quantile(&v, 0.0), 1);
    }

    #[test]
    fn switch_reads_on_words_only() {
        assert!(!switch_on(None));
        for off in ["", "0", "off", "no", "false", "x"] {
            assert!(!switch_on(Some(off)), "{off:?}");
        }
        for on in ["1", "on", "ON", " yes ", "true"] {
            assert!(switch_on(Some(on)), "{on:?}");
        }
    }
}
