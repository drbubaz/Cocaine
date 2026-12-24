//! A bind that finds no free dynamic slots is made again as lists give some
//! back, instead of leaving its draw out.
//!
//! The lists on the card hold their slots until it has run them, some forty
//! submissions a frame: a full heap has room again a moment later. Its draws
//! were dropped at once, in a crowded club other ones in every frame, and
//! the picture broke whenever the camera moved. What is lent to bundles
//! (`super::lent`) is enough for the scenes seen so far; in others the
//! threads that record wait for the card here.
//!
//! The whole bind is made again, not the one view it was short of, so that
//! nothing is locked meanwhile but the list's own recording. The threads
//! that land submissions and give back their lists' slots (`crate::host`)
//! never take that. A wait always ends: after [`most`], or when nothing on
//! the card can give any back.

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// How long a bind waits without a word of slots before it tries again.
const LOOK: Duration = Duration::from_millis(1);
/// How long it waits with nothing on the card: the last lists may be giving
/// theirs back, or the next submission is on its way.
const QUIET: Duration = Duration::from_millis(4);

thread_local! {
    static SHORT: Cell<bool> = const { Cell::new(false) };
}

/// This thread asked for slots and got none (`HostHeap::refused`).
pub(super) fn note_short() {
    SHORT.set(true);
}

/// Whether this thread's bind was short of slots so far.
pub(crate) fn short() -> bool {
    SHORT.get()
}

/// Whether the bind that just failed was short of slots; the next one is not.
pub(crate) fn take_short() -> bool {
    SHORT.take()
}

/// The longest one bind waits: `LARP_DESC_WAIT_MS`, 100 ms unless set, about
/// three frames of such a scene. 0: its draw is dropped at once, as before.
fn most() -> Duration {
    static MOST: OnceLock<Duration> = OnceLock::new();
    *MOST.get_or_init(|| most_from(std::env::var("LARP_DESC_WAIT_MS").ok().as_deref()))
}

fn most_from(text: Option<&str>) -> Duration {
    Duration::from_millis(text.and_then(|t| t.trim().parse().ok()).unwrap_or(100).min(1000))
}

#[derive(Default)]
struct State {
    /// Times slots came back with somebody waiting to hear of it.
    given: u64,
    /// Binds that got their slots after a wait.
    served: u64,
    /// A wait ended with nothing on the card: until slots come back there is
    /// nothing to wait for.
    empty: bool,
    /// A wait of the full length was in vain: none before then.
    not_before: Option<Instant>,
}

struct Room {
    /// Threads asleep below, and one more while `empty` is set.
    listening: AtomicU32,
    state: Mutex<State>,
    came: Condvar,
}

impl Room {
    const fn new() -> Self {
        let state = State { given: 0, served: 0, empty: false, not_before: None };
        Self { listening: AtomicU32::new(0), state: Mutex::new(state), came: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn given(&self) {
        if self.listening.load(SeqCst) != 0 {
            self.tell();
        }
    }

    #[cold]
    fn tell(&self) {
        let mut state = self.lock();
        state.given += 1;
        if std::mem::take(&mut state.empty) {
            self.listening.fetch_sub(1, SeqCst);
        }
        drop(state);
        self.came.notify_all();
    }

    /// Makes `bind` again until it says how it ended, and not that it is
    /// short of slots still (none). None: nothing came of the wait.
    fn again(&self, most: Duration, on_card: impl Fn() -> bool, mut bind: impl FnMut() -> Option<bool>) -> Option<bool> {
        let began = Instant::now();
        let served = {
            let state = self.lock();
            if most.is_zero() || state.empty || state.not_before.is_some_and(|at| began < at) {
                return None;
            }
            state.served
        };
        let mut quiet = None;
        loop {
            if on_card() {
                quiet = None;
            } else {
                quiet.get_or_insert_with(Instant::now);
            }
            self.listening.fetch_add(1, SeqCst);
            let state = self.lock();
            let seen = state.given;
            let (state, _) = self.came.wait_timeout_while(state, LOOK, |s| s.given == seen).unwrap_or_else(|e| e.into_inner());
            if state.given != seen {
                quiet = None;
            }
            drop(state);
            self.listening.fetch_sub(1, SeqCst);
            let ended = bind();
            let mut state = self.lock();
            if ended.is_some() {
                state.served += 1;
                return ended;
            }
            if quiet.is_some_and(|since: Instant| since.elapsed() >= QUIET) {
                if !std::mem::replace(&mut state.empty, true) {
                    self.listening.fetch_add(1, SeqCst);
                }
                return None;
            }
            let waited = began.elapsed();
            if waited >= most {
                // The lists still being recorded may hold them all. A frame
                // must not take minutes then: a twentieth of the time at most.
                if state.served == served {
                    state.not_before = Some(Instant::now() + 20 * waited);
                }
                return None;
            }
        }
    }
}

static ROOM: Room = Room::new();

/// A list gave its dynamic slots back.
#[inline]
pub(crate) fn given() {
    ROOM.given();
}

/// A bind was short of slots: makes it again as slots come back, until
/// `bind` says whether it is bound, none while it is short of them still.
/// False if its draw must be left out after all.
#[cold]
pub(crate) fn again(bind: impl FnMut() -> Option<bool>) -> bool {
    /// Binds that waited and got their slots, how long all did and the
    /// longest, in microseconds, and binds given up.
    static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    let _zone = larp_tracy::zone!("tables: wait for free dynamic slots");
    let began = Instant::now();
    let ended = ROOM.again(most(), crate::host::flights_left, bind);
    let us = began.elapsed().as_micros() as u64;
    let all = STATS[1].fetch_add(us, Relaxed) + us;
    let longest = STATS[2].fetch_max(us, Relaxed).max(us);
    if ended.is_some() {
        let waited = STATS[0].fetch_add(1, Relaxed) + 1;
        if waited.is_power_of_two() {
            tracing::info!(
                waited,
                all_ms = all / 1000,
                longest_ms = longest / 1000,
                "dynamic descriptor slots: draws waited for the card to give some back, none was left out for it (LARP_DESC_WAIT_MS)"
            );
        }
    } else {
        let dropped = STATS[3].fetch_add(1, Relaxed) + 1;
        if dropped.is_power_of_two() {
            tracing::warn!(dropped, all_ms = all / 1000, "draw: dropped, no free dynamic descriptor slots");
        }
    }
    ended.unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MOST: Duration = Duration::from_secs(20);

    #[test]
    fn a_bind_is_made_again_as_soon_as_slots_come_back() {
        let room = Room::new();
        let free = AtomicU32::new(0);
        std::thread::scope(|s| {
            s.spawn(|| {
                while room.listening.load(SeqCst) == 0 {
                    std::thread::yield_now();
                }
                free.store(48, SeqCst);
                room.given();
            });
            let bound = room.again(MOST, || true, || (free.load(SeqCst) >= 42).then_some(true));
            assert_eq!(bound, Some(true));
        });
        assert_eq!(room.listening.load(SeqCst), 0);
        // A bind that fails for another reason ends the wait too.
        assert_eq!(room.again(MOST, || true, || Some(false)), Some(false));
    }

    #[test]
    fn with_nothing_on_the_card_none_waits_until_slots_come_back() {
        let room = Room::new();
        let tries = Cell::new(0);
        let wait = || {
            room.again(MOST, || false, || {
                tries.set(tries.get() + 1);
                None
            })
        };
        assert_eq!(wait(), None);
        let made = tries.replace(0);
        assert!(made >= 1);
        assert_eq!((wait(), tries.get()), (None, 0));
        room.given();
        assert_eq!(room.listening.load(SeqCst), 0);
        assert_eq!(room.again(MOST, || false, || Some(true)), Some(true));
    }

    #[test]
    fn waits_in_vain_end_and_are_a_small_part_of_the_time() {
        let room = Room::new();
        let most = Duration::from_millis(30);
        let began = Instant::now();
        assert_eq!(room.again(most, || true, || None), None);
        assert!(began.elapsed() >= most);
        // Nobody waits now, however often it is asked.
        for _ in 0..1000 {
            assert_eq!(room.again(most, || true, || panic!("made again")), None);
        }
        assert!(room.lock().not_before.is_some_and(|at| at >= began + 20 * most));
        // Switched off.
        assert_eq!(Room::new().again(Duration::ZERO, || true, || panic!("made again")), None);
    }

    #[test]
    fn the_switch_is_a_number_of_milliseconds() {
        for (text, ms) in [(None, 100), (Some("0"), 0), (Some(" 40 "), 40), (Some("x"), 100), (Some("99999"), 1000)] {
            assert_eq!(most_from(text), Duration::from_millis(ms), "{text:?}");
        }
    }

    #[test]
    fn being_short_is_told_once() {
        assert!(!short() && !take_short());
        note_short();
        assert!(short() && take_short());
        assert!(!short() && !take_short());
    }
}
