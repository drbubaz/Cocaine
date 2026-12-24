//! Says when the title drops its first-person view for an update or two and
//! takes it back, again and again.
//!
//! Once an update the title's camera notes whether the view is one from the
//! player's eyes, its own or the one it goes to for the phone in a vehicle
//! (`+0xb793c0`, the byte at `+0xbec` of its object). What is posed for that
//! view, such as an arm raised to the eye, may show its plain pose for the
//! frame of an update that notes it clear. The line, or its absence, tells
//! such a jump of the title's own from one of our drawing. Nothing is
//! changed, and nothing is said while it does not happen;
//! `LARP_FIRST_PERSON_WATCH=0` leaves it out. (Our option for that view is
//! `crate::firstperson`; this looks whether it is on or not.) RVAs are from
//! the preferred base `0x140000000`; the image's BLAKE3 hash and the call's
//! bytes are checked before the hook goes in.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// The first 16 hex digits of the supported build's BLAKE3 hash.
const KNOWN_BUILD: &str = "b99f876b74d4a77f";
/// The one call of [`NOTES`].
const CALL: usize = 0x0031_f12b;
const CALL_BYTES: [u8; 5] = [0xe8, 0x90, 0xa2, 0x85, 0x00];
const NOTES: usize = 0x00b7_93c0;
/// Where it notes the view, in the object it is called with.
const FIRST_PERSON: usize = 0xbec;

/// A view gone for more updates than this was left, not dropped.
const SHORT: u32 = 3;
/// Drops within [`MINUTE_MS`] at which they are said.
const OFTEN: u32 = 10;
const MINUTE_MS: u64 = 60_000;
/// Lines in a run.
const MOST_SAID: u32 = 10;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static SEEN: Mutex<Seen> = Mutex::new(Seen { gone: None, since: 0, times: 0 });

/// What the updates noted so far.
struct Seen {
    /// Updates without the view since the last one with it, if any had it.
    gone: Option<u32>,
    /// When the first of `times` drops was over.
    since: u64,
    times: u32,
}

impl Seen {
    /// The next update, at `now` (ms); the time between two drops if this
    /// one ends the drop that makes [`OFTEN`] within a minute.
    fn update(&mut self, first_person: bool, now: u64) -> Option<u64> {
        if !first_person {
            self.gone = self.gone.map(|n| n.saturating_add(1));
            return None;
        }
        let gone = self.gone.replace(0).unwrap_or(0);
        if gone == 0 || gone > SHORT {
            return None;
        }
        if self.times == 0 || now.saturating_sub(self.since) > MINUTE_MS {
            (self.since, self.times) = (now, 0);
        }
        self.times += 1;
        (self.times == OFTEN).then(|| now.saturating_sub(self.since) / u64::from(OFTEN - 1))
    }
}

fn watch_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| v.trim() == "0")
}

/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    if !watch_enabled(std::env::var("LARP_FIRST_PERSON_WATCH").ok().as_deref())
        || !blake3_hex.to_ascii_lowercase().starts_with(KNOWN_BUILD)
    {
        return;
    }
    ORIGINAL.store(base + NOTES, Ordering::Release);
    // SAFETY: a call of the mapped image (`call_site` compares its bytes) of
    // a function that takes one pointer and whose answer nothing reads; the
    // title has not started.
    if let Err(error) = unsafe { larp_loader::call_site(base + CALL, &CALL_BYTES, notes as *const () as usize) } {
        tracing::warn!(%error, "first-person view: not watched");
    }
}

unsafe extern "system" fn notes(camera: *mut u8) {
    // SAFETY: the function this call named, with its own argument.
    let first_person = unsafe {
        let original: unsafe extern "system" fn(*mut u8) = std::mem::transmute(ORIGINAL.load(Ordering::Acquire));
        original(camera);
        // The byte it has just stored.
        camera.add(FIRST_PERSON).read() != 0
    };
    let _ = std::panic::catch_unwind(|| watch(first_person));
}

fn watch(first_person: bool) {
    static START: OnceLock<Instant> = OnceLock::new();
    static SAID: AtomicU32 = AtomicU32::new(0);
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let often = SEEN.lock().unwrap_or_else(|e| e.into_inner()).update(first_person, now);
    if let Some(every_ms) = often
        && SAID.fetch_add(1, Ordering::Relaxed) < MOST_SAID
    {
        tracing::info!(
            every_ms,
            "first-person view: the title dropped it for at most {SHORT} updates and took it back, {OFTEN} times \
             within a minute; an arm or a phone that jumps at this interval is posed so by the title"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{CALL_BYTES, MINUTE_MS, OFTEN, SHORT, Seen, watch_enabled};

    fn new() -> Seen {
        Seen { gone: None, since: 0, times: 0 }
    }

    /// Updates of 32 ms, `clear` of every sixteen without the view.
    fn run(seen: &mut Seen, updates: u64, clear: u64) -> Vec<u64> {
        (0..updates).filter_map(|n| seen.update(n % 16 >= clear, n * 32)).collect()
    }

    #[test]
    fn a_view_dropped_for_one_update_at_an_interval_is_said_once_with_it() {
        assert_eq!(run(&mut new(), 1_000, 1), [16 * 32]);
        // The next minute has a line of its own.
        assert_eq!(run(&mut new(), 2 * MINUTE_MS / 32, 1), [512, 512]);
    }

    #[test]
    fn a_view_that_stays_or_is_left_for_longer_says_nothing() {
        assert!(run(&mut new(), 5_000, 0).is_empty());
        assert!(run(&mut new(), 5_000, 16).is_empty());
        assert!(run(&mut new(), 5_000, u64::from(SHORT) + 1).is_empty());
    }

    #[test]
    fn a_drop_now_and_then_says_nothing() {
        let mut seen = new();
        for n in 0..u64::from(OFTEN) * 4 {
            let at = n * 10_000;
            assert_eq!(seen.update(true, at), None);
            assert_eq!(seen.update(false, at + 32), None);
            assert_eq!(seen.update(true, at + 64), None);
        }
    }

    #[test]
    fn it_is_on_unless_zero_and_hooks_a_direct_call() {
        assert!(watch_enabled(None) && watch_enabled(Some("1")) && !watch_enabled(Some(" 0 ")));
        // The call lies 5 bytes before the place its displacement counts from.
        let to = i32::from_le_bytes([CALL_BYTES[1], CALL_BYTES[2], CALL_BYTES[3], CALL_BYTES[4]]);
        assert_eq!(super::CALL as i64 + 5 + i64::from(to), super::NOTES as i64);
    }
}
