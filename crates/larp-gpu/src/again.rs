//! Names what is let go as unused and made again soon after, over and over:
//! a staged view (`crate::descriptor::stage::sweep`) or a host copy of title
//! memory (`crate::shadow::let_go_idle`) whose uses lie a little further
//! apart than its idle window is long. What is made again shows the same
//! bytes, so the picture stays as it is; it costs the making each time. The
//! line tells the interval, to be held against that of something reported to
//! jump or flicker evenly. At most one line a minute, and none while nothing
//! is made again [`OFTEN`] times within a minute.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The makings within [`MINUTE_MS`] at which a thing is named.
const OFTEN: u32 = 20;
const MINUTE_MS: u64 = 60_000;
/// How long one that is made again and again keeps its place when others
/// that fall on it are let go: [`OFTEN`] times a minute is once in three
/// seconds.
const KEEPS_MS: u64 = 4_000;
/// Lines in a run.
const MOST_SAID: u32 = 30;
const PLACES: usize = 1 << 12;

/// What is let go and made again.
#[derive(Clone, Copy)]
pub(crate) enum What {
    /// A staged view, by the words of its record.
    View(u64),
    /// A host copy of title memory, by its address and bytes.
    Copy(u64, u64),
}

impl What {
    /// Never 0, which is no key.
    fn key(self) -> u64 {
        use std::hash::Hasher;
        let (kind, a, b) = match self {
            What::View(words) => (1, words, 0),
            What::Copy(start, len) => (2, start, len),
        };
        let mut h = crate::descriptor::stage::KeyHasher::default();
        h.write_u64(kind);
        h.write_u64(a);
        h.write_u64(b);
        h.finish() | 1
    }

    fn name(self) -> &'static str {
        match self {
            What::View(_) => "a view",
            What::Copy(..) => "a copy of title memory",
        }
    }
}

/// One thing let go lately. Threads that meet here may cost a count, no more.
#[derive(Default)]
struct Place {
    key: AtomicU64,
    /// Twice the time it was let go, plus one until it is made again.
    gone: AtomicU64,
    /// When the first of `times` was.
    since: AtomicU64,
    /// How often it was made again since.
    times: AtomicU32,
}

struct Lately(Box<[Place]>);

impl Lately {
    fn new() -> Self {
        Self((0..PLACES).map(|_| Place::default()).collect())
    }

    fn place(&self, key: u64) -> &Place {
        &self.0[(key >> 32) as usize % self.0.len()]
    }

    fn let_go(&self, key: u64, now: u64) {
        let p = self.place(key);
        let gone = p.gone.load(Relaxed);
        if p.key.load(Relaxed) != key {
            if p.times.load(Relaxed) >= 2 && now.saturating_sub(gone >> 1) < KEEPS_MS {
                return;
            }
            p.key.store(key, Relaxed);
            p.times.store(0, Relaxed);
        }
        p.gone.store(now << 1 | 1, Relaxed);
    }

    /// Whether `key` was let go and not made again since: one look, which is
    /// all that a making costs otherwise.
    fn waits(&self, key: u64) -> bool {
        let p = self.place(key);
        p.key.load(Relaxed) == key && p.gone.load(Relaxed) & 1 != 0
    }

    /// Counts a making of `key`; the milliseconds between two of them if it
    /// is the one that makes [`OFTEN`] within a minute.
    fn made(&self, key: u64, now: u64) -> Option<u64> {
        if !self.waits(key) {
            return None;
        }
        let p = self.place(key);
        p.gone.fetch_and(!1, Relaxed);
        let (since, times) = (p.since.load(Relaxed), p.times.load(Relaxed));
        if times == 0 || now.saturating_sub(since) > MINUTE_MS {
            p.since.store(now, Relaxed);
            p.times.store(1, Relaxed);
            return None;
        }
        p.times.store(times + 1, Relaxed);
        (times + 1 == OFTEN).then(|| now.saturating_sub(since) / u64::from(OFTEN - 1))
    }
}

static LATELY: LazyLock<Lately> = LazyLock::new(Lately::new);

fn now_ms() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_millis() as u64
}

/// `what` is let go because nothing used it for its idle window.
pub(crate) fn let_go(what: What) {
    LATELY.let_go(what.key(), now_ms());
}

/// `what` is made (again, or for the first time); `told` says what it is.
pub(crate) fn made(what: What, told: impl FnOnce() -> String) {
    /// Lines said, when the last one was (plus one), and those left out since.
    static SAID: AtomicU32 = AtomicU32::new(0);
    static LAST: AtomicU64 = AtomicU64::new(0);
    static OTHERS: AtomicU32 = AtomicU32::new(0);
    let key = what.key();
    if !LATELY.waits(key) {
        return;
    }
    let now = now_ms();
    let Some(every_ms) = LATELY.made(key, now) else { return };
    let last = LAST.load(Relaxed);
    if last != 0 && now + 1 < last + MINUTE_MS
        || SAID.load(Relaxed) >= MOST_SAID
        || LAST.compare_exchange(last, now + 1, Relaxed, Relaxed).is_err()
    {
        OTHERS.fetch_add(1, Relaxed);
        return;
    }
    SAID.fetch_add(1, Relaxed);
    let others = OTHERS.swap(0, Relaxed);
    tracing::info!(
        every_ms,
        others,
        "let go as unused and made again {OFTEN} times within a minute: {}, {}",
        what.name(),
        told()
    );
}

#[cfg(test)]
mod tests {
    use super::{KEEPS_MS, Lately, MINUTE_MS, OFTEN, PLACES, What};

    #[test]
    fn one_dropped_and_made_again_steadily_is_named_once_with_its_interval() {
        let lately = Lately::new();
        let key = What::View(0x12_0000_0034).key();
        let mut said = Vec::new();
        for n in 0..60 {
            lately.let_go(key, n * 520 + 200);
            assert!(lately.waits(key));
            said.extend(lately.made(key, n * 520 + 400));
            // Another thread's making of the same: not counted again.
            assert_eq!(lately.made(key, n * 520 + 401), None);
        }
        assert_eq!(said, [520]);
    }

    #[test]
    fn rare_makings_and_makings_without_a_let_go_say_nothing() {
        let lately = Lately::new();
        let key = What::Copy(0x20_0000, 0x4000).key();
        assert!((0..200).all(|n| lately.made(key, n * 100).is_none()));
        // Every four seconds: fifteen a minute.
        for n in 0..100 {
            lately.let_go(key, n * 4_000);
            assert_eq!(lately.made(key, n * 4_000 + 50), None);
        }
        assert!(u64::from(OFTEN) * 4_000 > MINUTE_MS);
    }

    #[test]
    fn one_that_is_counted_keeps_its_place_until_it_ends() {
        let lately = Lately::new();
        let (a, b) = (1 | 7 << 32, 1 | (7 + PLACES as u64) << 32);
        for n in 0..3 {
            lately.let_go(a, n * 500);
            lately.made(a, n * 500 + 100);
        }
        lately.let_go(b, 1_200);
        assert!(!lately.waits(b));
        lately.let_go(a, 1_500);
        assert!(lately.waits(a));
        lately.let_go(b, 1_500 + KEEPS_MS);
        assert!(lately.waits(b) && !lately.waits(a));
    }

    #[test]
    fn views_and_copies_have_keys_of_their_own() {
        let keys = [What::View(5), What::Copy(5, 0), What::Copy(5, 1), What::Copy(0, 5)].map(What::key);
        assert!(keys.iter().all(|&k| k != 0));
        assert!((0..4).all(|i| (0..i).all(|j| keys[i] != keys[j])));
    }
}
