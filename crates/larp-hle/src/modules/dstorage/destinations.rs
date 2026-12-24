//! The destinations of submitted reads (queued for a worker or running),
//! indexed for the streaming pager's question (after larp-more-better v0.6.3,
//! GPL-3.0-or-later).
//!
//! The pager asks while holding its allocator lock, once per block it tries
//! to hand out again. During high-speed night driving thousands of reads are
//! queued; walking each lane's reads under the scheduler's lock for every
//! block was O(N) per probe. Here each destination is filed by its length's
//! size class (`ilog2`), keyed by its half-open range: within one class only
//! starts within one maximum length of the query can meet it, so a probe is
//! O(32 log N). Overlaps, duplicates and adjacent requests are distinct; a
//! read remains indexed until it has run (its destination landed) or was
//! dropped unrun.
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

#[derive(Default)]
pub(super) struct Destinations {
    // Source ABI: a destination has a u32 byte length, so 32 classes.
    ranges: [BTreeMap<(usize, usize), usize>; 32],
    // Conservative half-open bounds since each class last became active.
    // Removal can leave slack, never a false negative. Avoid walking the
    // tree to tighten them while the scheduler lock is held.
    bounds: [(usize, usize); 32],
    /// Bit `c`: class `c` holds a range.
    nonempty: u32,
    /// Destinations indexed, duplicates included.
    count: usize,
}

impl Destinations {
    fn key((at, len): (usize, usize)) -> (usize, (usize, usize)) {
        let len = len.max(1);
        ((len.ilog2() as usize).min(31), (at, at.saturating_add(len)))
    }

    /// Files a read's address destination (none for page destinations).
    pub(super) fn add(&mut self, dest: Option<(usize, usize)>) {
        let Some(dest) = dest else { return };
        let (class, key) = Self::key(dest);
        let (lo, hi) = self.bounds[class];
        self.bounds[class] = if self.ranges[class].is_empty() {
            key
        } else {
            (lo.min(key.0), hi.max(key.1))
        };
        *self.ranges[class].entry(key).or_default() += 1;
        self.nonempty |= 1 << class;
        self.count += 1;
    }

    /// Takes one filing of `dest` out (a read ran or was dropped unrun).
    pub(super) fn remove(&mut self, dest: Option<(usize, usize)>) {
        let Some(dest) = dest else { return };
        let (class, key) = Self::key(dest);
        let range = &mut self.ranges[class];
        if let Entry::Occupied(mut e) = range.entry(key) {
            *e.get_mut() -= 1;
            if *e.get() == 0 {
                e.remove();
            }
            self.count -= 1;
        }
        if range.is_empty() {
            self.nonempty &= !(1 << class);
        }
    }

    /// Destinations indexed, duplicates included.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.count
    }

    /// Whether any indexed destination meets `[at, at + max(len, 1))`.
    pub(super) fn meets(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        let mut active = self.nonempty;
        while active != 0 {
            let class = active.trailing_zeros() as usize;
            active &= active - 1;
            let (lo, hi) = self.bounds[class];
            if end <= lo || at >= hi {
                continue;
            }
            // Lengths in this class are under 2^(class + 1).
            let max_len = (1usize << (class + 1)) - 1;
            let first = at.saturating_sub(max_len - 1);
            if self.ranges[class].range((first, 0)..(end, 0)).rev().any(|(&(_, to), _)| at < to) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(live: &[(usize, usize)], at: usize, len: usize) -> bool {
        live.iter().any(|&(a, n)| a < at.saturating_add(len.max(1)) && at < a.saturating_add(n.max(1)))
    }

    #[test]
    fn a_block_is_reusable_only_after_its_last_overlapping_read_lands_or_is_cancelled() {
        let mut idx = Destinations::default();
        let mut live = vec![(0x18000, 0x24000), (0x20000, 0x200), (0x20000, 0x200), (0x40000, 0)];
        for &r in &live {
            idx.add(Some(r));
        }
        idx.add(None);
        assert_eq!(idx.len(), 4);
        for _ in 0..=live.len() {
            for at in [0x17fff, 0x18000, 0x20000, 0x201ff, 0x20200, 0x3bfff, 0x3c000, 0x40000, 0x40001] {
                for len in [0, 1, 0x10000] {
                    assert_eq!(idx.meets(at, len), scan(&live, at, len), "at={at:#x} len={len:#x}");
                }
            }
            if !live.is_empty() {
                idx.remove(Some(live.remove(0)));
            }
        }
        assert_eq!(idx.nonempty, 0);
        assert_eq!(idx.len(), 0);
        // Removing what was never filed changes nothing.
        idx.remove(Some((0x1000, 0x10)));
        idx.remove(None);
        assert_eq!(idx.len(), 0);
        idx.add(Some((usize::MAX - 5, u32::MAX as usize)));
        assert!(idx.meets(usize::MAX - 1, 0));
        assert!(!idx.meets(0, 1));
    }

    #[test]
    fn adjacent_ranges_do_not_meet_and_every_class_is_searched() {
        let mut idx = Destinations::default();
        for class in 0..32 {
            let at = 1usize << 40 | class << 34;
            idx.add(Some((at, 1usize << class)));
            assert!(idx.meets(at + (1usize << class) - 1, 1));
            assert!(!idx.meets(at + (1usize << class), 16));
            assert!(!idx.meets(at - 16, 16));
            assert!(idx.meets(at - 16, 17));
        }
        assert_eq!(idx.nonempty, u32::MAX);
    }

    fn replay(count: usize, probes: usize, timing: bool) {
        use std::hint::black_box;
        use std::time::Instant;
        let mut rng = 0x1254_ed99u32;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng as usize
        };
        let mut index = Destinations::default();
        let live: Vec<_> = (0..count).map(|_| (next() % (192 << 20), 4096 << (next() % 7))).collect();
        for &dest in &live {
            index.add(Some(dest));
        }
        let queries: Vec<_> = (0..probes).map(|_| ((next() % 8192) << 16, 65536 << (next() % 3))).collect();
        let run = |indexed: bool| {
            let start = Instant::now();
            let results: Vec<_> = queries
                .iter()
                .map(|&(a, n)| if indexed { black_box(&index).meets(a, n) } else { scan(black_box(&live), a, n) })
                .collect();
            (results, start.elapsed())
        };
        let (baseline, _) = run(false);
        for indexed in if timing { &[false, true, true, false][..] } else { &[true][..] } {
            let (result, elapsed) = run(*indexed);
            assert_eq!(baseline, result);
            if timing {
                println!(
                    "requests={count} probes={probes} indexed={indexed} intersect={} ms={:.3}",
                    result.iter().filter(|&&v| v).count(),
                    elapsed.as_secs_f64() * 1000.0
                );
            }
        }
    }

    #[test]
    fn indexed_pager_queries_match_scanning_a_mixed_storage_batch() {
        replay(500, 2048, false);
        replay(4095, 512, false);
    }

    #[test]
    #[ignore = "single-thread CPU timing, no title or GPU"]
    fn compare_chase_sized_stream_batches() {
        for count in [64, 1024, 4095] {
            replay(count, 8192, true);
        }
    }
}
