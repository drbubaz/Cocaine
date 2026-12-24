//! Prelude helper lists batched into as few `ExecuteCommandLists` as a
//! submission allows (`LARP_SUBMIT_PRELUDE_MERGE`).
//!
//! [`prepend`] is ported from larp-more-better v0.6.3
//! `crates/larp-gpu/src/host/submit_batch.rs` (GPL-3.0-or-later).
//!
//! A submission's helper lists on the graphics queue (`object_send`,
//! `texture_drain`, `mips_send`, `readback_up_send`, the heap scatter) are
//! independent of each other and of the title's lists ahead of which they
//! run. An asynchronous graphics submission of the title already prepends
//! them to its first group ([`Batching::Prepend`]). The others (the present
//! copies' own submissions and the compute queue's) used to send each
//! helper as an `ExecuteCommandLists` of one list, a gap on the card between
//! each. With the switch on they are gathered the same way and sent together
//! in one call, ahead of the submission's lists, before any signal the
//! compute queue goes behind ([`Batching::Flush`]): no list changes queue,
//! no list moves past a fence mark, and every flush point that sent the
//! gathered lists before a CPU wait still does.
//!
//! On (default) unless `LARP_SUBMIT_PRELUDE_MERGE=0` / `off`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether helper lists of submissions that cannot take them into their own
/// first group are sent together ([`Batching::Flush`]).
pub(super) fn merge_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(
        &ON,
        "LARP_SUBMIT_PRELUDE_MERGE",
        "prelude helper lists sent in one batch",
    )
}

/// How a submission sends its graphics-queue helper lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Batching {
    /// One `ExecuteCommandLists` per helper list, as each is recorded.
    Separate,
    /// Gathered and prepended to the submission's first group.
    Prepend,
    /// Gathered and sent in one `ExecuteCommandLists` ahead of the
    /// submission's lists.
    Flush,
}

impl Batching {
    /// Whether the helpers are gathered at all.
    pub(super) fn gathers(self) -> bool {
        self != Self::Separate
    }
}

/// [`Batching`] for a submission: sent ahead (`late`), for the present
/// copies (`own`), to the graphics queue (`graphics`), with coalesced sends
/// on (`coalesce`, `LARP_COALESCE_SENDS`) and the merge on (`merge`).
/// A synchronous submission keeps its helpers separate.
pub(super) fn batching(
    late: bool,
    own: bool,
    graphics: bool,
    coalesce: bool,
    merge: bool,
) -> Batching {
    if !late || !coalesce {
        Batching::Separate
    } else if graphics && !own {
        Batching::Prepend
    } else if merge {
        Batching::Flush
    } else {
        Batching::Separate
    }
}

/// Append already-admitted DIRECT lists to the last prelude batch inside one
/// submission. Group ends are fence marks, including repeated marks for empty
/// groups, and stay at precisely the same command-list boundaries.
pub(super) fn prepend<T>(preludes: &mut Vec<T>, lists: &mut Vec<T>, ends: &mut [usize]) -> usize {
    let prefix = preludes.len();
    // The host reserves twice the number of title runs and reuses the
    // resulting vector on the next submission. Keep that storage when
    // appending to the short-lived prelude would otherwise reallocate.
    if lists.len() > preludes.capacity() - prefix && prefix <= lists.capacity() - lists.len() {
        lists.append(preludes);
        lists.rotate_right(prefix);
        std::mem::swap(preludes, lists);
    } else {
        preludes.append(lists);
    }
    for end in ends {
        *end += prefix;
    }
    prefix
}

static MERGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl super::HostList {
    /// Snapshot just the submission's candidate keys while looking for
    /// readback writes. Do not clone every written texture to find out
    /// that none of them has a mapped destination. Release the list lock
    /// before consulting the texture registry (which can lock lists).
    pub(crate) fn copyback_candidates(&self, textures: &mut smallvec::SmallVec<[usize; 64]>) -> bool {
        let deferred = self.deferred();
        textures.extend(deferred.wrote.keys().copied());
        !deferred.readbacks.is_empty()
    }
}

/// A [`Batching::Flush`] sent `lists` helper lists in one call.
pub(super) fn merged(lists: usize) {
    count_merged(&MERGED, lists);
}

fn count_merged(counts: &[AtomicU64; 2], lists: usize) {
    if lists > 1 {
        counts[0].fetch_add(1, Relaxed);
        counts[1].fetch_add(lists as u64 - 1, Relaxed);
    }
}

/// Batches merged and `ExecuteCommandLists` calls saved since the last
/// report.
pub(super) fn take_merged() -> [u64; 2] {
    MERGED.each_ref().map(|v| v.swap(0, Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_preludes_join_the_first_group_without_reordering() {
        let mut preludes = vec!["object", "mip", "texture"];
        let mut lists = vec!["title 0", "title 1", "readback"];
        let mut ends = [];
        assert_eq!(prepend(&mut preludes, &mut lists, &mut ends), 3);
        assert!(lists.is_empty());
        assert_eq!(
            preludes,
            ["object", "mip", "texture", "title 0", "title 1", "readback"]
        );
    }

    #[test]
    fn large_groups_reuse_title_storage_and_preserve_every_fence() {
        for count in 1..=64 {
            for prefix in 1..=8 {
                let mut helpers = (0..prefix).collect::<Vec<_>>();
                let mut lists = Vec::with_capacity(count + prefix);
                let storage = lists.as_ptr();
                lists.extend(prefix..prefix + count);
                let mut ends = [0, count / 2, count / 2, count];
                assert_eq!(prepend(&mut helpers, &mut lists, &mut ends), prefix);
                assert!(lists.is_empty());
                assert_eq!(helpers.as_ptr(), storage);
                assert!(helpers.into_iter().eq(0..prefix + count));
                assert_eq!(ends, [prefix, prefix + count / 2, prefix + count / 2, prefix + count]);
            }
        }
    }

    #[test]
    fn every_bottom_of_pipe_fence_still_follows_the_same_list() {
        let mut preludes = vec![1, 2];
        let mut lists = vec![3, 4, 5, 6];
        let mut ends = [0, 2, 2, 3];
        prepend(&mut preludes, &mut lists, &mut ends);
        assert_eq!(ends, [2, 4, 4, 5]);
        let mut start = 0;
        let groups = ends
            .into_iter()
            .chain([preludes.len()])
            .map(|end| {
                let batch = &preludes[start..end];
                start = end;
                batch
            })
            .collect::<Vec<_>>();
        assert_eq!(groups, [&[1, 2][..], &[3, 4], &[], &[5], &[6]]);
    }

    #[test]
    fn only_asynchronous_title_graphics_submissions_prepend() {
        assert_eq!(batching(true, false, true, true, true), Batching::Prepend);
        assert_eq!(batching(true, false, true, true, false), Batching::Prepend);
    }

    #[test]
    fn present_copies_and_compute_submissions_flush_one_batch_when_merged() {
        // The present copies' own submission never takes helpers into its lists.
        assert_eq!(batching(true, true, true, true, true), Batching::Flush);
        // The compute queue cannot run graphics helper lists.
        assert_eq!(batching(true, false, false, true, true), Batching::Flush);
        // Off: each helper is sent on its own, as before.
        assert_eq!(batching(true, true, true, true, false), Batching::Separate);
        assert_eq!(
            batching(true, false, false, true, false),
            Batching::Separate
        );
    }

    #[test]
    fn synchronous_or_uncoalesced_submissions_stay_separate() {
        for (own, graphics, merge) in [
            (false, true, true),
            (true, true, true),
            (false, false, true),
        ] {
            assert_eq!(
                batching(false, own, graphics, true, merge),
                Batching::Separate
            );
            assert_eq!(
                batching(true, own, graphics, false, merge),
                Batching::Separate
            );
        }
        assert!(!Batching::Separate.gathers());
        assert!(Batching::Prepend.gathers() && Batching::Flush.gathers());
    }

    #[test]
    fn merged_counts_saved_calls_only_for_real_batches() {
        let counts = [const { AtomicU64::new(0) }; 2];
        for lists in [0, 1, 4, 2] {
            count_merged(&counts, lists);
        }
        assert_eq!(counts.each_ref().map(|v| v.load(Relaxed)), [2, 4]);
    }
}
