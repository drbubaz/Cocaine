//! Bypass the copy-span planner when uploads are already disjoint.

use super::{CopySpan, copy_spans};

pub(super) struct Upload {
    pub(super) to: usize,
    pub(super) from: usize,
    pub(super) at: u64,
    pub(super) offset: u64,
    pub(super) len: u64,
    pub(super) class: usize,
}

pub(super) enum Plan {
    Direct(usize),
    Interleaved(usize),
    Spans(Vec<CopySpan>),
}

const DESTINATIONS: usize = 8;

/// The destination bytes of the copies in one open list: (buffer, from, to),
/// sorted, with ranges that touch joined. Adapted from VODKA v0.9.0
/// (`8dfa9ed2`, GPL-3.0-or-later).
#[derive(Default)]
pub(super) struct Written(Vec<(usize, u64, u64)>);

impl Written {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    /// Whether one of `n` uploads writes a byte written already.
    pub(super) fn meets(&self, n: usize, upload: impl Fn(usize) -> Upload) -> bool {
        !self.0.is_empty()
            && (0..n).map(upload).any(|c| {
                // The first range that ends past the upload's start.
                let next = self.0.partition_point(|&(to, _, end)| (to, end) <= (c.to, c.at));
                c.len != 0
                    && self.0.get(next).is_some_and(|&(to, from, _)| to == c.to && from < c.at.saturating_add(c.len))
            })
    }

    pub(super) fn add(&mut self, n: usize, upload: impl Fn(usize) -> Upload) {
        self.0.extend((0..n).map(upload).filter(|c| c.len != 0).map(|c| (c.to, c.at, c.at.saturating_add(c.len))));
        self.0.sort_unstable();
        self.0.dedup_by(|next, last| {
            let joined = next.0 == last.0 && next.1 <= last.2;
            if joined {
                last.2 = last.2.max(next.2);
            }
            joined
        });
    }
}

/// An inversion within one destination cannot pass the interleaved
/// check either. Only a change of destination can warrant a second scan.
enum Order {
    Linear,
    CheckDestinations,
    Sort,
}

fn order(n: usize, upload: &impl Fn(usize) -> Upload) -> Order {
    let mut previous = None;
    for index in 0..n {
        let c = upload(index);
        let Some(end) = c.at.checked_add(c.len) else { return Order::Sort };
        if c.len == 0 {
            return Order::Sort;
        }
        if let Some((to, last)) = previous {
            if c.to == to && c.at < last {
                return Order::Sort;
            }
            if c.to < to {
                return Order::CheckDestinations;
            }
        }
        previous = Some((c.to, end));
    }
    Order::Linear
}

/// Also accept interleaved uploads when each destination is ordered on its
/// own. Keep the number of comparisons per upload bounded.
fn interleaved(n: usize, upload: &impl Fn(usize) -> Upload) -> bool {
    let mut ends = [(0usize, 0u64); DESTINATIONS];
    let mut used = 0;
    for index in 0..n {
        let c = upload(index);
        let Some(end) = c.at.checked_add(c.len) else { return false };
        if c.len == 0 {
            return false;
        }
        if let Some((_, last)) = ends[..used].iter_mut().find(|(to, _)| *to == c.to) {
            if c.at < *last {
                return false;
            }
            *last = end;
        } else {
            if used == ends.len() {
                return false;
            }
            ends[used] = (c.to, end);
            used += 1;
        }
    }
    true
}

pub(super) fn prepare(n: usize, upload: impl Fn(usize) -> Upload) -> Plan {
    match order(n, &upload) {
        Order::Linear => Plan::Direct(n),
        Order::CheckDestinations if interleaved(n, &upload) => Plan::Interleaved(n),
        _ => Plan::Spans(copy_spans((0..n).map(|i| {
            let c = upload(i);
            (c.to, c.at, c.len)
        }))),
    }
}

impl Plan {
    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Direct(n) | Self::Interleaved(n) => *n == 0,
            Self::Spans(spans) => spans.is_empty(),
        }
    }

    /// Emit (upload index, destination offset, source offset, length).
    pub(super) fn emit(
        &self,
        upload: impl Fn(usize) -> Upload,
        copy: impl FnMut(usize, u64, u64, u64),
    ) {
        match self {
            Self::Interleaved(n) => emit_interleaved(*n, upload, copy),
            Self::Direct(n) => emit(
                (0..*n).map(|i| (i, upload(i))),
                copy,
            ),
            Self::Spans(spans) => emit(
                spans.iter().map(|span| {
                    let mut c = upload(span.copy);
                    c.offset += span.from - c.at;
                    c.at = span.from;
                    c.len = span.to - span.from;
                    (span.copy, c)
                }),
                copy,
            ),
        }
    }
}

impl Upload {
    fn append(&mut self, next: &Self) -> bool {
        if (self.to, self.from, self.class) == (next.to, next.from, next.class)
            && self.at.checked_add(self.len) == Some(next.at)
            && self.offset.checked_add(self.len) == Some(next.offset)
            && let Some(length) = self.len.checked_add(next.len)
        {
            self.len = length;
            return true;
        }
        false
    }
}

/// Keep one open run per destination within this drain. As in copy_spans,
/// sources are immutable and destinations do not alias. Interleaving can
/// therefore change order across buffers, never within one buffer.
fn emit_interleaved(
    n: usize,
    upload: impl Fn(usize) -> Upload,
    mut copy: impl FnMut(usize, u64, u64, u64),
) {
    let mut runs = smallvec::SmallVec::<[(usize, Upload); DESTINATIONS]>::new();
    for index in 0..n {
        let next = upload(index);
        if let Some((first, current)) = runs.iter_mut().find(|(_, c)| c.to == next.to) {
            if !current.append(&next) {
                copy(*first, current.at, current.offset, current.len);
                *first = index;
                *current = next;
            }
        } else {
            runs.push((index, next));
        }
    }
    for (first, current) in runs {
        copy(first, current.at, current.offset, current.len);
    }
}

fn emit(
    mut uploads: impl Iterator<Item = (usize, Upload)>,
    mut copy: impl FnMut(usize, u64, u64, u64),
) {
    let Some((mut first, mut current)) = uploads.next() else { return };
    for (index, next) in uploads {
        if !current.append(&next) {
            copy(first, current.at, current.offset, current.len);
            first = index;
            current = next;
        }
    }
    copy(first, current.at, current.offset, current.len);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_uploads_fold_only_matching_adjacent_ranges() {
        let info = |index| Upload {
            to: 0,
            from: 1,
            at: (index * 4) as u64,
            offset: (index * 4) as u64,
            len: 4,
            class: usize::from(index == 2),
        };
        let plan = prepare(3, info);
        assert!(matches!(plan, Plan::Direct(3)));
        let mut sent = Vec::new();
        plan.emit(info, |index, at, offset, len| sent.push((index, at, offset, len)));
        assert_eq!(sent, [(0, 0, 0, 8), (2, 8, 8, 4)]);
    }

    #[test]
    fn interleaved_uploads_need_disjoint_preordered_destinations() {
        let info = |index: usize| Upload {
            to: index % 2,
            from: 2,
            at: (index / 2 * 4) as u64,
            offset: (index * 4) as u64,
            len: 4,
            class: 0,
        };
        assert!(matches!(prepare(16, info), Plan::Interleaved(16)));
        let overlapping = |index| {
            let mut c = info(index);
            if index == 14 {
                c.at -= 2;
            }
            c
        };
        let plan = prepare(16, overlapping);
        assert!(matches!(plan, Plan::Spans(_)));
        let mut sent = Vec::new();
        plan.emit(overlapping, |index, at, offset, len| {
            if index == 12 || index == 14 {
                sent.push((index, at, offset, len));
            }
        });
        assert_eq!(sent, [(12, 24, 48, 2), (14, 26, 56, 4)]);
    }

    #[test]
    fn alternating_buffers_fold_within_a_drain_without_bridging_gaps() {
        let info = |i: usize| Upload {
            to: i % 2,
            from: 2 + i % 2,
            at: (i / 2 * 4) as u64,
            offset: (i / 2 * 4 + if i == 5 { 4 } else { 0 }) as u64,
            len: 4,
            class: 0,
        };
        let mut sent = Vec::new();
        prepare(6, info).emit(info, |i, at, offset, len| sent.push((i, at, offset, len)));
        sent.sort_unstable();
        assert_eq!(sent, [(0, 0, 0, 12), (1, 0, 0, 8), (5, 8, 12, 4)]);
    }

    #[test]
    fn late_overlap_skips_a_second_destination_scan() {
        let reads = std::cell::Cell::new(0);
        let plan = prepare(1024, |i| {
            reads.set(reads.get() + 1);
            Upload { to: 1, from: 2, at: i.min(1022) as u64, offset: i as u64, len: 1, class: 0 }
        });
        assert!(matches!(plan, Plan::Spans(_)));
        assert_eq!(reads.get(), 2 * 1024); // linear prefix and sort keys only
    }

    #[test]
    fn mixed_drains_match_the_last_source_for_every_byte() {
        // Exercise scratch reuse, ties, covered writes, holes and adjacent
        // pieces of a shared source. A surviving byte is emitted exactly once.
        let mut seed = 73u32;
        let mut random = |n| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize % n
        };
        for count in [0, 1, 2, 7, 64, 1024, 3, 128] {
            for destinations in [1, 2, DESTINATIONS + 1] {
                let mut expected = vec![[None; 128]; destinations];
                let mut items = Vec::new();
                for _ in 0..count {
                    let (to, from, class) = (random(destinations), random(3), random(4));
                    let (at, len, offset) = (random(112), random(17), random(512));
                    items.push((to, from, class, at as u64, len as u64, offset as u64));
                    for byte in 0..len {
                        expected[to][at + byte] = Some((from, class, offset + byte));
                    }
                }
                let info = |i: usize| {
                    let (to, from, class, at, len, offset) = items[i];
                    Upload { to, from, class, at, len, offset }
                };
                let mut actual = vec![[None; 128]; destinations];
                prepare(count, info).emit(info, |i, at, offset, len| {
                    let u = info(i);
                    assert_ne!(len, 0);
                    for byte in 0..len {
                        let value = (u.from, u.class, (offset + byte) as usize);
                        assert!(actual[u.to][(at + byte) as usize].replace(value).is_none());
                    }
                });
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn written_bytes_are_met_only_where_they_overlap() {
        let up = |to, at, len| Upload { to, from: 9, at, offset: 0, len, class: 0 };
        let mut written = Written::default();
        assert!(!written.meets(1, |_| up(1, 0, 8)));
        let copies = [(1, 16, 8), (1, 0, 8), (1, 24, 4), (2, 0, 0)];
        written.add(copies.len(), |i| up(copies[i].0, copies[i].1, copies[i].2));
        // 0..8 and 16..28 of buffer 1; the empty upload names no byte of 2.
        assert_eq!(written.0, [(1, 0, 8), (1, 16, 28)]);
        for (to, at, len, met) in [
            (1, 8, 8, false), (1, 7, 1, true), (1, 7, 2, true), (1, 8, 9, true), (1, 27, 1, true), (1, 28, 100, false),
            (1, 4, 0, false), (0, 0, 64, false), (2, 0, 64, false), (1, 0, u64::MAX, true),
        ] {
            assert_eq!(written.meets(1, |_| up(to, at, len)), met, "{to} {at} {len}");
        }
        // The gap closed: one range.
        written.add(1, |_| up(1, 6, 12));
        assert_eq!(written.0, [(1, 0, 28)]);
        written.clear();
        assert!(!written.meets(1, |_| up(1, 0, 8)));
    }

    #[test]
    fn many_interleaved_destinations_fall_back_to_sorted_spans() {
        let n = DESTINATIONS + 1;
        let info = |i: usize| Upload {
            to: i % n, from: n, at: (i / n) as u64, offset: i as u64, len: 1, class: 0,
        };
        assert!(matches!(prepare(n * 2, info), Plan::Spans(_)));
    }
}
