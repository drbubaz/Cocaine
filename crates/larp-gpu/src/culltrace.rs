//! `LARP_CULL_TRACE=1` (opt-in, off): once a second, one INFO line
//! (`cull trace`) with the work the layer itself left out or drew otherwise
//! than the title asked that second, by reason. Tequila WP-B (pop-in): the
//! paired before/after captures get a number beside the picture.
//!
//! What is counted (per frame, averaged over the report's interval):
//! - every draw and dispatch the layer dropped (`draw::take_dropped`); of
//!   those, the draws dropped at record time are split into "no host pipeline
//!   yet" (depth-tested world geometry is not waited for,
//!   `pipeline::make::is_async_geometry`; `LARP_WAIT_PIPELINES=1` waits) and
//!   "other"; the rest (dispatches, skipped or builder pipelines, early
//!   returns) is reported as one remainder, not broken down;
//! - draws that asked for part of the 2x2 quad (the title's quad sample mask,
//!   its screen-door fades) and were drawn whole because the quad mask
//!   variant was still being made (`draw::State::quad_pipeline`;
//!   they wait by default, `LARP_QUAD_VARIANT_WAIT=0` does not, `LARP_QUAD_PREWARM` makes it ahead);
//! - draws whose quad mask enables no pixel and that are not recorded (the
//!   title's own intent: counted for completeness, nothing is lost);
//! - quad mask variants queued ahead by `LARP_QUAD_PREWARM`;
//! - indirect executions: the most of a list's work budget one run spent,
//!   the runs that spent all of it (their later records ran empty), and the
//!   records whose counts the clamp changed (bounds or budget;
//!   `LARP_INDIRECT_HEADROOM`, 1 by default, raises both).
//!
//! The title's own culling (frustum, occlusion, LOD, imposters, small
//! objects) runs on the card in its own compute passes and is not the
//! layer's to count; `LARP_CULL_FIRST` (on) keeps those passes from ever
//! being skipped.
//!
//! Off: one relaxed load of a cached flag at each counting site.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `LARP_CULL_TRACE`: `1`, `on`, `true` or `yes`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("LARP_CULL_TRACE").ok().as_deref());
        if on {
            tracing::info!("cull trace: on (LARP_CULL_TRACE), one line a second of work the layer left out or drew whole");
        }
        on
    })
}

fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// Why a draw was counted.
#[derive(Clone, Copy)]
pub(crate) enum Why {
    /// Dropped: its host pipeline is not made yet.
    NoPipeline = 0,
    /// Dropped for another reason (inputs, binding).
    Other = 1,
    /// Drawn whole: its quad mask variant is being made.
    QuadWhole = 2,
    /// Not recorded: its quad mask enables no pixel (the title's intent).
    QuadMaskedOut = 3,
    /// A quad mask variant queued ahead (`LARP_QUAD_PREWARM`).
    QuadPrewarmed = 4,
}

const WHYS: usize = 5;
static COUNTS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];

/// Counts one draw for `why`, when the trace is on.
#[inline]
pub(crate) fn note(why: Why) {
    if on() {
        COUNTS[why as usize].fetch_add(1, Relaxed);
    }
}

/// What the host's once-a-second report already took for the interval.
pub(crate) struct Interval {
    pub(crate) frames: f64,
    /// Draws and dispatches the layer dropped (all reasons, `draw::take_dropped`).
    pub(crate) dropped: u64,
    /// Host pipelines queued and not made yet.
    pub(crate) making: u64,
    /// The most of one list's indirect budget a run spent, in percent.
    pub(crate) budget_most_pct: f64,
    /// Runs that spent all of their list's indirect budget.
    pub(crate) budget_full_runs: u64,
    /// Indirect records clamped per frame, and those whose counts changed.
    pub(crate) clamped: f64,
    pub(crate) clamp_changed: f64,
}

/// The trace's line for the interval; takes (zeroes) the counts.
pub(crate) fn report(i: &Interval) {
    if !on() {
        return;
    }
    let n = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    let f = i.frames.max(1.0);
    tracing::info!(
        "cull trace     per frame: layer drops {:.1} (draws at record time: no host pipeline yet {:.1}, other \
         {:.1}; not broken down: dispatches and early returns {:.1}), quad-masked draws drawn whole while their \
         variant is made {:.1}, quad-masked out by the title {:.1}, variants queued ahead {}; pipelines queued {}; \
         indirect: most of a list's budget {:.1}%, {} runs spent all of it, {:.1} records clamped of which {:.2} changed",
        i.dropped as f64 / f,
        n[Why::NoPipeline as usize] as f64 / f,
        n[Why::Other as usize] as f64 / f,
        i.dropped.saturating_sub(n[Why::NoPipeline as usize] + n[Why::Other as usize]) as f64 / f,
        n[Why::QuadWhole as usize] as f64 / f,
        n[Why::QuadMaskedOut as usize] as f64 / f,
        n[Why::QuadPrewarmed as usize],
        i.making,
        i.budget_most_pct,
        i.budget_full_runs,
        i.clamped,
        i.clamp_changed,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_opt_in() {
        assert!(!parse(None));
        assert!(!parse(Some("")));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("off")));
        assert!(parse(Some("1")));
        assert!(parse(Some(" ON ")));
        assert!(parse(Some("true")));
    }
}
