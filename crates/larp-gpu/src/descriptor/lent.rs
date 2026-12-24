//! More room for promoted bundles: the end of the staged region, which no
//! view had yet, lent to them once the lists' own slots run low.
//!
//! A bundle needs its views side by side, so a nearly full pool refuses it
//! with thousands of slots free, and its draw was dropped (VODKA #4443, `n=47
//! free=11483`). In a crowded club (14,000 draws a frame) the pool was
//! empty: the frames recorded, sent and on the card hold about 12 slots for
//! each draw of a frame. Lists give their slots back as soon as the card has
//! run them: there is nothing to collect earlier. Single views stay in the
//! lists' own slots, because the heap keeps what they show by slot and only
//! up to there (`HostHeap::kept`). A bundle's views are copies of kept ones.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::v2_fast::AtomicSlotPool;

/// Slots of one loan: lent a piece at a time, so that the staged region
/// loses what a scene needed and no more.
pub(super) const LOAN: u32 = 1 << 14;
/// The most loans, 163,840 slots: more than the lists' own.
const LOANS: usize = 10;

/// `LARP_DESC_HOLD=N`: N of the lists' own `capacity` slots are never handed
/// out, to try in any scene what happens when they run out. None unless set.
pub(super) fn held_back(capacity: u32) -> u32 {
    let held = std::env::var("LARP_DESC_HOLD").ok().and_then(|text| text.trim().parse().ok()).unwrap_or(0);
    held.min(capacity.saturating_sub(1 << 12))
}

/// A bundle's slots: lent ones first if the pool is `low`, else its own.
#[inline]
pub(super) fn bundle<T>(low: bool, own: impl FnOnce() -> Option<T>, lent: impl FnOnce() -> Option<T>) -> Option<T> {
    if low { lent().or_else(own) } else { own().or_else(lent) }
}

struct Loan {
    /// The first slot's index in the heap.
    base: u32,
    pool: AtomicSlotPool,
}

pub(super) struct Lent {
    /// With how many of the lists' own slots free bundles take lent ones.
    from: u32,
    loans: [OnceLock<Loan>; LOANS],
    /// Held while a loan is asked for.
    asking: Mutex<()>,
    /// The region had no more to lend, or the last loan is made.
    spent: AtomicBool,
}

impl Lent {
    /// For a pool of `capacity` slots. With an eighth of them free it leaves
    /// bundles to the lent ones: about there it starts to refuse runs of 40
    /// and more, and the rest is for single views. `LARP_DESC_LEND=0`: none
    /// are lent; `always`: bundles take lent slots from the start, to test
    /// them.
    pub(super) fn new(capacity: u32) -> Option<Self> {
        Self::from_text(&std::env::var("LARP_DESC_LEND").unwrap_or_default(), capacity)
    }

    fn from_text(text: &str, capacity: u32) -> Option<Self> {
        let from = match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => return None,
            "always" => capacity,
            _ => capacity / 8,
        };
        Some(Self { from, loans: [const { OnceLock::new() }; LOANS], asking: Mutex::new(()), spent: AtomicBool::new(false) })
    }

    /// Whether bundles take lent slots first, with `free` of the lists' own.
    #[inline]
    pub(super) fn low(&self, free: u32) -> bool {
        free <= self.from
    }

    fn made(&self) -> impl Iterator<Item = &Loan> {
        self.loans.iter().map_while(OnceLock::get)
    }

    /// The slots lent so far, and those of them no list holds.
    pub(super) fn slots(&self) -> (u32, u32) {
        self.made().fold((0, 0), |(all, free), loan| (all + LOAN, free + loan.pool.free()))
    }

    fn find(&self, n: u32) -> Option<u32> {
        self.made().filter(|loan| loan.pool.free() >= n).find_map(|loan| Some(loan.base + loan.pool.alloc(n)?))
    }

    /// `n` lent slots side by side: of the loans made, else of one more,
    /// whose first slot `lend` gives.
    pub(super) fn take(&self, n: u32, lend: impl FnOnce() -> Option<u32>) -> Option<u32> {
        if let Some(at) = self.find(n) {
            return Some(at);
        }
        if self.spent.load(Relaxed) {
            return None;
        }
        let _asking = self.asking.lock().unwrap_or_else(|e| e.into_inner());
        // Another thread may have been lent some meanwhile.
        if let Some(at) = self.find(n) {
            return Some(at);
        }
        let next = self.loans.iter().find(|loan| loan.get().is_none());
        let Some((next, base)) = next.and_then(|next| Some((next, lend()?))) else {
            // The region never gets room back that no view had.
            self.spent.store(true, Relaxed);
            return None;
        };
        next.get_or_init(|| Loan { base, pool: AtomicSlotPool::new(LOAN) });
        self.find(n)
    }

    /// Gives back `n` slots [`Lent::take`] gave from `first`.
    pub(super) fn give(&self, first: u32, n: u32) {
        if let Some(loan) = self.made().find(|loan| (loan.base..loan.base + LOAN).contains(&first)) {
            loan.pool.release_with(first - loan.base, n, |_| {});
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::VecDeque;

    const OWN: u32 = 130_816;

    /// The staged region with `room` slots to lend, from its end down.
    struct Region(Cell<u32>);

    impl Region {
        fn lend(&self) -> Option<u32> {
            self.0.set(self.0.get().checked_sub(LOAN)?);
            Some(OWN + self.0.get())
        }
    }

    /// The lists of some frames of `draws` draws, a hundred to a list, with
    /// two and a half frames of them recorded, sent or on the card. A draw
    /// makes a single view or none and each twelfth a bundle of 42 to 48:
    /// 4.6 slots, 11.5 for each draw of a frame, as the log of the club has
    /// it. A draw short of slots waits until the card has run the next list
    /// if it `waits`. How many draws were dropped, and how many waits.
    fn play(draws: u32, lent: Option<(&Lent, &Region)>, waits: bool) -> (u32, u32) {
        let own = AtomicSlotPool::new(OWN);
        assert!(own.reserve(1));
        let give = |held: Vec<(u32, u32)>| {
            for (at, n) in held {
                match lent {
                    Some((lent, _)) if at >= OWN => lent.give(at, n),
                    _ => assert_eq!(own.release_with(at, n, |_| {}), n),
                }
            }
        };
        let take = |n: u32| {
            if n < 16 {
                return own.alloc(n);
            }
            let low = lent.is_some_and(|(lent, _)| lent.low(own.free()));
            bundle(low, || own.alloc(n), || lent.and_then(|(lent, region)| lent.take(n, || region.lend())))
        };
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rand = |m: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % u64::from(m)) as u32
        };
        let most = (draws / 40) as usize;
        let mut flying: VecDeque<Vec<(u32, u32)>> = VecDeque::new();
        let (mut dropped, mut waited) = (0, 0);
        for _ in 0..4 * draws / 100 {
            if flying.len() >= most {
                give(flying.pop_front().unwrap());
            }
            let mut held = Vec::new();
            for _ in 0..100 {
                let wants = [u32::from(rand(100) < 85), if rand(12) == 0 { 42 + rand(7) } else { 0 }];
                for n in wants.into_iter().filter(|&n| n != 0) {
                    let mut at = take(n);
                    while at.is_none() && waits {
                        let Some(oldest) = flying.pop_front() else { break };
                        give(oldest);
                        waited += 1;
                        at = take(n);
                    }
                    match at {
                        Some(at) => held.push((at, n)),
                        None => {
                            dropped += 1;
                            break;
                        }
                    }
                }
            }
            flying.push_back(held);
        }
        flying.into_iter().for_each(give);
        assert_eq!(own.free(), OWN - 1);
        (dropped, waited)
    }

    #[test]
    fn a_club_of_14000_draws_a_frame_drops_none() {
        // As it was: draws missing in every frame.
        assert!(play(14_000, None, false).0 > 100);
        let (lent, region) = (Lent::from_text("", OWN).unwrap(), Region(Cell::new(1 << 18)));
        assert_eq!(play(14_000, Some((&lent, &region)), false), (0, 0));
        let (slots, free) = lent.slots();
        assert!(slots != 0 && slots == free, "{slots} {free}");
    }

    #[test]
    fn frames_of_28000_draws_wait_for_the_card_and_drop_none() {
        let (lent, region) = (Lent::from_text("", OWN).unwrap(), Region(Cell::new(1 << 18)));
        let (dropped, waited) = play(28_000, Some((&lent, &region)), true);
        assert_eq!((dropped, lent.slots().0), (0, LOAN * LOANS as u32));
        // Nothing lent (a full staged region): more waits, no draw lost.
        let (none, more) = play(28_000, None, true);
        assert!(none == 0 && more > waited, "{none} {more} {waited}");
    }

    #[test]
    fn a_common_scene_borrows_nothing_and_never_waits() {
        let (lent, region) = (Lent::from_text("", OWN).unwrap(), Region(Cell::new(1 << 18)));
        assert_eq!(play(8_000, Some((&lent, &region)), true), (0, 0));
        assert_eq!((lent.slots(), region.0.get()), ((0, 0), 1 << 18));
    }

    #[test]
    fn the_switch_says_when_slots_are_lent() {
        for (text, from) in [("", Some(100)), ("1", Some(100)), (" Always ", Some(800)), ("0", None), ("OFF", None)] {
            assert_eq!(Lent::from_text(text, 800).map(|lent| lent.from), from, "{text}");
        }
    }

    #[test]
    fn a_loan_is_made_when_the_last_has_no_room_and_slots_go_back_to_theirs() {
        let (lent, region) = (Lent::from_text("", OWN).unwrap(), Region(Cell::new(2 * LOAN)));
        let take = |n| lent.take(n, || region.lend());
        assert_eq!(take(64), Some(OWN + LOAN));
        for _ in 1..LOAN / 64 {
            assert!(take(64).is_some());
        }
        assert_eq!((lent.slots(), take(48)), ((LOAN, 0), Some(OWN)));
        // The region has no more to lend, and is not asked again.
        while take(64).is_some() {}
        assert_eq!((lent.slots().0, lent.take(64, || panic!("asked again"))), (2 * LOAN, None));
        let free = lent.slots().1;
        lent.give(OWN - 64, 64);
        assert_eq!(lent.slots().1, free);
        lent.give(OWN + LOAN, 64);
        assert_eq!((lent.slots().1, take(64)), (free + 64, Some(OWN + LOAN)));
    }
}
