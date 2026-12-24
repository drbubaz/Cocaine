//! Slow Host::submit timing adapted from larp-more-better v0.6.3
//! (host/slow_submit.rs, GPL-3.0-or-later). Opt in with LARP_SLOW_SUBMIT_MS.
//! Keep Tracy's zones independent. Only the writer formats the samples.

use crate::submitzones::Place;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Lock,
    Plan,
    Blocked,
    Sweep,
    Begin,
    HeapSend,
    PiecesSend,
    SmallSend,
    CopyFlush,
    AskOnce,
    Steps,
    Preludes,
    Close,
    Copyback,
    Flush,
    Snapshots,
    MipsTex,
    Objects,
    Cut,
    Tiles,
    CardBefore,
    Dependencies,
    Exec,
    After,
    Sync,
    Other,
}

const NAMES: [&str; Stage::Other as usize + 1] = [
    "lock",
    "plan",
    "blocked",
    "sweep",
    "begin",
    "heap_send",
    "pieces_send",
    "small_send",
    "copy_flush",
    "ask_once",
    "steps",
    "preludes",
    "close",
    "copyback",
    "flush",
    "snapshots",
    "mips/tex",
    "objects",
    "cut",
    "tiles",
    "card_before",
    "dependencies",
    "exec",
    "after",
    "sync",
    "other",
];

fn stage(place: Place) -> Stage {
    match place {
        Place::Lock => Stage::Lock,
        Place::Plan => Stage::Plan,
        Place::Blocked => Stage::Blocked,
        Place::Sweep => Stage::Sweep,
        Place::Begin => Stage::Begin,
        Place::AskOnce => Stage::AskOnce,
        Place::Steps => Stage::Steps,
        Place::Preludes => Stage::Preludes,
        Place::Flush => Stage::Flush,
        Place::Snapshots => Stage::Snapshots,
        Place::PiecesSend => Stage::PiecesSend,
        Place::TextureSend => Stage::MipsTex,
        Place::SmallSend => Stage::SmallSend,
        Place::CardBefore => Stage::CardBefore,
        Place::Execute => Stage::Exec,
        Place::After => Stage::After,
        Place::Sync => Stage::Sync,
        _ => Stage::Other,
    }
}

fn threshold_from(raw: Option<&str>) -> Option<Duration> {
    let raw = raw?.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("off") {
        return None;
    }
    let Ok(ms) = raw.parse::<u64>() else {
        tracing::warn!(
            "ignoring LARP_SLOW_SUBMIT_MS={raw:?}: expected whole milliseconds, 0, or off"
        );
        return None;
    };
    (ms > 0).then(|| Duration::from_millis(ms))
}

struct Sample {
    late: bool,
    lists: usize,
    spent: [Duration; NAMES.len()],
}

impl Sample {
    fn total(&self) -> Duration {
        self.spent.iter().sum()
    }

    fn line(&self, dropped: u64) -> String {
        use std::fmt::Write;
        let mut line = format!(
            "host: slow submission {:.3} ms ({} lists, {}):",
            self.total().as_secs_f64() * 1e3,
            self.lists,
            if self.late {
                "sent ahead"
            } else {
                "waited for"
            },
        );
        for (name, time) in NAMES.iter().zip(self.spent) {
            if !time.is_zero() {
                let _ = write!(line, " {name} {:.3}", time.as_secs_f64() * 1e3);
            }
        }
        if dropped != 0 {
            let _ = write!(line, " ({dropped} samples dropped)");
        }
        line
    }
}

struct Reporter {
    threshold: Duration,
    tx: SyncSender<Sample>,
    dropped: AtomicU64,
}

impl Reporter {
    fn start() -> Option<Self> {
        let threshold = threshold_from(std::env::var("LARP_SLOW_SUBMIT_MS").ok().as_deref())?;
        let (tx, rx) = sync_channel::<Sample>(16);
        let reporter = Self {
            threshold,
            tx,
            dropped: AtomicU64::new(0),
        };
        if let Err(err) = std::thread::Builder::new()
            .name("larp-slow-submit".into())
            .spawn(move || {
                for sample in rx {
                    let dropped = REPORTER
                        .get()
                        .and_then(Option::as_ref)
                        .map_or(0, |r| r.dropped.swap(0, Ordering::Relaxed));
                    tracing::warn!("{}", sample.line(dropped));
                }
            })
        {
            tracing::warn!("host: slow submission writer did not start: {err}");
            return None;
        }
        Some(reporter)
    }

    fn report(&self, sample: Sample) {
        if sample.total() >= self.threshold && self.tx.try_send(sample).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

static REPORTER: OnceLock<Option<Reporter>> = OnceLock::new();

struct Clock<'a> {
    reporter: &'a Reporter,
    at: Instant,
    current: Stage,
    sample: Sample,
}

impl Clock<'_> {
    fn transition(&mut self, next: Stage, now: Instant) {
        self.sample.spent[self.current as usize] += now.saturating_duration_since(self.at);
        self.at = now;
        self.current = next;
    }
}

// A disabled submission carries just a null pointer. No stage clocks,
// allocations, thread startup or channel traffic on that path.
pub(super) struct Stages<'a>(Option<Box<Clock<'a>>>);

impl<'a> Stages<'a> {
    #[inline]
    pub(super) fn begin(late: bool, lists: usize) -> Self {
        Self::begin_with(
            REPORTER.get_or_init(Reporter::start).as_ref(),
            late,
            lists,
            Instant::now,
        )
    }

    fn begin_with(
        reporter: Option<&'a Reporter>,
        late: bool,
        lists: usize,
        now: impl FnOnce() -> Instant,
    ) -> Self {
        Self(reporter.map(|reporter| {
            Box::new(Clock {
                reporter,
                at: now(),
                current: Stage::Lock,
                sample: Sample {
                    late,
                    lists,
                    spent: [Duration::ZERO; NAMES.len()],
                },
            })
        }))
    }

    #[inline]
    pub(super) fn to(&mut self, place: Place) {
        crate::submitzones::to(place);
        if let Some(clock) = &mut self.0 {
            clock.transition(stage(place), Instant::now());
        }
    }

    #[inline]
    pub(super) fn clock_to(&mut self, next: Stage) {
        if let Some(clock) = &mut self.0 {
            clock.transition(next, Instant::now());
        }
    }

    fn finish_with(&mut self, now: impl FnOnce() -> Instant) {
        if let Some(mut clock) = self.0.take() {
            clock.transition(Stage::Other, now());
            clock.reporter.report(clock.sample);
        }
    }
}

impl Drop for Stages<'_> {
    fn drop(&mut self) {
        self.finish_with(Instant::now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reporting_is_opt_in() {
        for raw in [
            None,
            Some(""),
            Some(" 0 "),
            Some("OFF"),
            Some("10ms"),
            Some("-1"),
            Some("1.2"),
        ] {
            assert_eq!(threshold_from(raw), None);
        }
        assert_eq!(
            threshold_from(Some(" 10 ")),
            Some(Duration::from_millis(10))
        );
        let mut stages = Stages::begin_with(None, false, 1, || panic!("read clock"));
        stages.clock_to(Stage::Steps);
        stages.finish_with(|| panic!("read clock"));
    }

    #[test]
    fn both_heap_drains_and_final_stage_count_once_at_threshold() {
        let (tx, rx) = sync_channel(1);
        let reporter = Reporter {
            threshold: Duration::from_millis(10),
            tx,
            dropped: AtomicU64::new(0),
        };
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut under = Stages::begin_with(Some(&reporter), true, 1, || start);
        under.finish_with(|| at(9));
        assert!(rx.try_recv().is_err());
        let mut stages = Stages::begin_with(Some(&reporter), true, 3, || start);
        let clock = stages.0.as_mut().unwrap();
        clock.transition(Stage::HeapSend, at(1));
        clock.transition(stage(Place::Steps), at(3));
        clock.transition(stage(Place::TextureSend), at(4));
        clock.transition(Stage::HeapSend, at(5));
        clock.transition(stage(Place::CardBefore), at(6));
        clock.transition(Stage::Close, at(7));
        clock.transition(stage(Place::Execute), at(8));
        stages.finish_with(|| at(10));
        drop(stages);
        let sample = rx.try_recv().unwrap();
        assert_eq!(sample.total(), Duration::from_millis(10));
        let line = sample.line(0);
        for field in [
            "3 lists, sent ahead",
            "heap_send 3.000",
            "steps 1.000",
            "mips/tex 1.000",
            "card_before 1.000",
            "close 1.000",
            "exec 2.000",
        ] {
            assert!(line.contains(field), "{line}");
        }
        assert_eq!(reporter.dropped.load(Ordering::Relaxed), 0);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn drop_reports_without_blocking_on_a_full_channel() {
        let (tx, rx) = sync_channel(1);
        let reporter = Reporter {
            threshold: Duration::ZERO,
            tx,
            dropped: AtomicU64::new(0),
        };
        for _ in 0..2 {
            drop(Stages::begin_with(Some(&reporter), false, 2, Instant::now));
        }
        assert_eq!(reporter.dropped.load(Ordering::Relaxed), 1);
        assert_eq!(rx.try_iter().count(), 1);
    }
}
