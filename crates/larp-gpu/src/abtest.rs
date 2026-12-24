//! `LARP_AB=<switch>[+<switch>...][,<seconds>]`: turns switches on and off,
//! over and over, while the title runs (2 seconds each way unless said), so
//! that both ways are measured in one scene.
//!
//! Two runs of one save differ by more than most changes are worth: what
//! drives and walks past changes the draws of a frame, and 1,000 draws are
//! 1.7 ms (RTX 4080, DLSS Quality, standing in one street, 2026-12-21).
//!
//! Several switches (8 at most) go by patterns of their own ([`on_in`]): in
//! every 16 stretches each is on in 8, and any two are both on in 4, both
//! off in 4 and one of them on in 8, so each switch's part can be told from
//! the others' and is measured over the whole run.
//!
//! Each stretch's frames are logged at its end with their draws and the
//! time their submissions took to prepare:
//! `ab|<switches>|<1 or 0 for each>|<unix ms>|<us>:<draws>:<prep us> ...`.
//! The first frames of a stretch still have work of the one before in them;
//! whoever reads the lines leaves them out.
//!
//! Only for switches that ask here: the flags of `crate::perf_flags` and
//! those that call [`pick`]. A switch must be one that can change between
//! two uses.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Switches at most: those [`on_in`] has a pattern for.
const MOST: usize = 8;

/// Whether `LARP_AB` names a switch; false until [`frame`] first ran.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// The stretch it is.
static STRETCH: AtomicU32 = AtomicU32::new(0);

#[derive(Debug, PartialEq)]
struct Asked {
    switches: Vec<String>,
    lasts: Duration,
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED.get_or_init(|| parse(&std::env::var("LARP_AB").ok()?)).as_ref()
}

fn parse(value: &str) -> Option<Asked> {
    let (names, seconds) = value.split_once(',').unwrap_or((value, "2"));
    let seconds: f64 = seconds.trim().parse().ok().filter(|s| (0.2..=600.0).contains(s))?;
    let switches: Vec<_> = names.split('+').map(|n| n.trim().to_owned()).collect();
    (switches.len() <= MOST && switches.iter().all(|n| n.starts_with("LARP_")))
        .then(|| Asked { switches, lasts: Duration::from_secs_f64(seconds) })
}

/// Whether switch number `switch` is on in stretch `stretch`: Walsh
/// functions, of those the ones that also change at every even stretch's
/// end, so that none is as slow as the scene.
fn on_in(switch: usize, stretch: u32) -> bool {
    (stretch & (2 * switch as u32 + 1)).count_ones() % 2 == 1
}

/// Whether `LARP_AB` names `switch`: for what is made once, ahead of the
/// first present, and must be able to go both ways then.
#[cold]
pub(crate) fn names(switch: &str) -> bool {
    asked().is_some_and(|a| a.switches.iter().any(|name| name == switch))
}

/// The switch's value now: `normal` unless `LARP_AB` names it.
#[inline]
pub(crate) fn pick(switch: &str, normal: bool) -> bool {
    if ACTIVE.load(Relaxed) { flipped(switch).unwrap_or(normal) } else { normal }
}

/// Which way `switch` is, if it is one `LARP_AB` names.
#[cold]
fn flipped(switch: &str) -> Option<bool> {
    let at = asked()?.switches.iter().position(|name| name == switch)?;
    Some(on_in(at, STRETCH.load(Relaxed)))
}

struct Stretch {
    since: Instant,
    frames: Vec<[u32; 3]>,
}

/// Once per present: the time since the one before, the draws, and what the
/// submissions took to prepare.
pub(crate) fn frame(us: u32, draws: u64, prep_us: u64) {
    static NOW: Mutex<Option<Stretch>> = Mutex::new(None);
    let Some(Asked { switches, lasts }) = asked() else { return };
    let now = Instant::now();
    let mut stretch = NOW.lock().unwrap_or_else(|e| e.into_inner());
    let stretch = stretch.get_or_insert_with(|| {
        tracing::info!(?switches, seconds = lasts.as_secs_f64(), "LARP_AB: the switches go on and off");
        ACTIVE.store(true, Relaxed);
        Stretch { since: now, frames: Vec::new() }
    });
    stretch.frames.push([us, u32::try_from(draws).unwrap_or(u32::MAX), u32::try_from(prep_us).unwrap_or(u32::MAX)]);
    if now - stretch.since < *lasts {
        return;
    }
    let number = STRETCH.load(Relaxed);
    let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
    let ways: String = (0..switches.len()).map(|i| if on_in(i, number) { '1' } else { '0' }).collect();
    let mut line = format!("ab|{}|{ways}|{unix}|", switches.join("+"));
    for [us, draws, prep] in stretch.frames.drain(..) {
        use std::fmt::Write;
        let _ = write!(line, "{us}:{draws}:{prep} ");
    }
    tracing::info!("{line}");
    stretch.since = now;
    STRETCH.store(number.wrapping_add(1), Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switches_and_their_seconds_are_read() {
        let asked = |names: &[&str], ms| {
            Some(Asked { switches: names.iter().map(|&n| n.to_owned()).collect(), lasts: Duration::from_millis(ms) })
        };
        assert_eq!(parse("LARP_X"), asked(&["LARP_X"], 2000));
        assert_eq!(parse(" LARP_X + LARP_Y , 0.5 "), asked(&["LARP_X", "LARP_Y"], 500));
        for wrong in ["", "X", "LARP_X,", "LARP_X,0", "LARP_X,no", "LARP_X,-1", "LARP_X+", "LARP_X+Y"] {
            assert_eq!(parse(wrong), None, "{wrong}");
        }
        assert!(parse(&["LARP_X"; MOST].join("+")).is_some() && parse(&["LARP_X"; MOST + 1].join("+")).is_none());
    }

    #[test]
    fn nothing_flips_unless_asked() {
        assert!(pick("LARP_ANY", true) && !pick("LARP_ANY", false) && !names("LARP_ANY"));
        assert_eq!(flipped("LARP_ANY"), None);
    }

    #[test]
    fn every_two_switches_go_their_own_ways() {
        for from in [0, 16, 160] {
            for a in 0..MOST {
                assert_eq!((from..from + 16).filter(|&s| on_in(a, s)).count(), 8, "{a}");
                for b in 0..a {
                    assert_eq!((from..from + 16).filter(|&s| on_in(a, s) && on_in(b, s)).count(), 4, "{a} {b}");
                }
            }
        }
    }
}
