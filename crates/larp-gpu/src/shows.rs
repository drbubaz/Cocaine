//! Diagnostics: what each host descriptor shows, and the descriptors that
//! show a host object the host has destroyed.
//!
//! A descriptor holds no reference: a slot that shows a texture stays as
//! it was written when the texture is destroyed, and a program that reads
//! it then reads memory the card has unmapped, a page fault of the card.
//! The layer keeps a slot's texture alive by a reference beside the slot
//! (`crate::descriptor::host`, `HostHeap::kept`; a list's and a staged
//! view's own). This record does not rest on those references: every
//! write of a view descriptor tells it the object written ([`wrote`]), and
//! the host tells it each such object's end (`crate::host::watch_shown`).
//! A descriptor that shows the object then is one the references missed:
//! it is said with the place that wrote it ([`gone`]), counted until it is
//! written again, and said again when a stage's list of slots names it
//! ([`listed`]): that stage's program reads the destroyed object.
//!
//! A list's single slots (`HostHeap::raw_at_fast` without the slot's own
//! reference) are the list's until its submission has run: the list holds
//! what they show (`crate::draw`'s held buffers, the host list's scratch
//! chunks) and gives the slots back after that submission's fence
//! (`State::tables_done`), without writing them. Nothing reads such a slot
//! again before it is taken and written anew. An object only lists ever
//! showed that way, let go of by the host once every list that used it has
//! run (a list's scratch chunk, `crate::host`), is told here first
//! ([`lists_done_with`]): its single-slot records end there, and only a
//! descriptor of another kind that still shows it at its end is said.
//!
//! In a build without diagnostics the functions are empty.

use windows::Win32::Graphics::Direct3D12::{D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource};

#[cfg(feature = "diagnostics")]
pub(crate) use on::{WHAT, gone, heap, line, listed, stale_any};

/// The descriptor at `at` was written by `by`: a view of `object`, or one
/// of no host object (a null view, a constant view, a structure's).
#[inline]
pub(crate) fn wrote(at: D3D12_CPU_DESCRIPTOR_HANDLE, object: Option<&ID3D12Resource>, by: &'static str) {
    #[cfg(feature = "diagnostics")]
    on::wrote(at.ptr, object, by);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, object, by);
}

/// `object` is let go of by the host after every list that used it has run
/// (their submissions' fences reached): the lists' single slots that show
/// it are theirs no more, and are not read before they are written again.
/// Called before the host's last reference goes.
#[inline]
pub(crate) fn lists_done_with(object: &ID3D12Resource) {
    #[cfg(feature = "diagnostics")]
    on::lists_done_with(object);
    #[cfg(not(feature = "diagnostics"))]
    let _ = object;
}

/// The record itself: no locks, no host calls, so that its rules can be
/// tested in any build.
#[cfg(any(test, feature = "diagnostics"))]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod record {
    use crate::host::FastMap;

    /// A descriptor's last write of an object.
    #[derive(Clone, Copy)]
    pub(super) struct Shown {
        pub(super) object: usize,
        pub(super) by: &'static str,
        pub(super) frame: u64,
    }

    /// A descriptor that shows a destroyed object.
    pub(super) struct Stale {
        pub(super) shape: std::sync::Arc<str>,
        pub(super) by: &'static str,
        /// The frames of the write and of the object's end.
        pub(super) frames: [u64; 2],
        /// Whether a list that names it was said.
        pub(super) said: bool,
    }

    /// A host view heap's slots, for a descriptor's place: its first
    /// handle, the handles' step, and where its title slots, its lists'
    /// single slots and its staged views end.
    #[derive(Clone, Copy)]
    pub(super) struct Heap {
        pub(super) cpu: usize,
        pub(super) step: usize,
        pub(super) ends: [u32; 3],
    }

    /// Which part of a heap a descriptor is in.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) enum Region {
        Title,
        Single,
        Staged,
    }

    impl Region {
        fn name(self) -> &'static str {
            match self {
                Region::Title => "a title slot",
                Region::Single => "a single slot of a list's",
                Region::Staged => "a staged view's slot",
            }
        }
    }

    /// What a write did to the record.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) struct Wrote {
        /// The descriptor showed a destroyed object until now.
        pub(super) rewrote_stale: bool,
        /// The object's first descriptor (its end is to be told).
        pub(super) first: bool,
    }

    #[derive(Default)]
    pub(super) struct Record {
        /// By descriptor handle.
        pub(super) shown: FastMap<usize, Shown>,
        /// By object, from its first write into a descriptor to its end:
        /// the descriptors that show it now.
        pub(super) objects: FastMap<usize, u32>,
        pub(super) stale: FastMap<usize, Stale>,
        pub(super) heaps: Vec<Heap>,
    }

    /// The slot index and region of the descriptor at `at`, if it is in one
    /// of `heaps`.
    pub(super) fn locate(heaps: &[Heap], at: usize) -> Option<(u32, Region)> {
        heaps.iter().find_map(|h| {
            let index = at.checked_sub(h.cpu)? / h.step.max(1);
            if index as u64 >= u64::from(h.ends[2]) {
                return None;
            }
            let index = index as u32;
            let region = match index {
                i if i < h.ends[0] => Region::Title,
                i if i < h.ends[1] => Region::Single,
                _ => Region::Staged,
            };
            Some((index, region))
        })
    }

    /// Where the descriptor at `at` is.
    pub(super) fn place(heaps: &[Heap], at: usize) -> String {
        match locate(heaps, at) {
            Some((index, region)) => format!("slot {index} ({})", region.name()),
            None => format!("a descriptor of another heap at {at:#x}"),
        }
    }

    impl Record {
        /// A host view heap was made (see `on::heap`). Returns the stale
        /// descriptors left.
        pub(super) fn heap(&mut self, cpu: usize, step: u32, ends: [u32; 3]) -> usize {
            let range = cpu..cpu + step as usize * ends[2] as usize;
            let Record { shown, objects, stale, heaps } = self;
            shown.retain(|at, s| {
                let out = !range.contains(at);
                if !out && let Some(n) = objects.get_mut(&s.object) {
                    *n = n.saturating_sub(1);
                }
                out
            });
            stale.retain(|at, _| !range.contains(at));
            heaps.retain(|h| !range.contains(&h.cpu));
            heaps.push(Heap { cpu, step: step as usize, ends });
            stale.len()
        }

        /// The descriptor at `at` now shows the object `raw` (0: none).
        pub(super) fn wrote(&mut self, at: usize, raw: usize, by: &'static str, frame: u64) -> Wrote {
            let rewrote_stale = self.stale.remove(&at).is_some();
            let mut wrote = Wrote { rewrote_stale, first: false };
            let old = if raw == 0 { self.shown.remove(&at) } else { self.shown.insert(at, Shown { object: raw, by, frame }) };
            if old.is_some_and(|o| o.object == raw) {
                return wrote;
            }
            if let Some(n) = old.and_then(|o| self.objects.get_mut(&o.object)) {
                *n = n.saturating_sub(1);
            }
            if raw == 0 {
                return wrote;
            }
            match self.objects.get_mut(&raw) {
                Some(n) => *n += 1,
                None => {
                    self.objects.insert(raw, 1);
                    wrote.first = true;
                }
            }
            wrote
        }

        /// The lists that showed `object` in their single slots have all
        /// run: those records end. Returns how many did.
        pub(super) fn lists_done_with(&mut self, object: usize) -> usize {
            let Some(count) = self.objects.get(&object).copied() else {
                return 0;
            };
            if count == 0 {
                return 0;
            }
            let Record { shown, objects, heaps, .. } = self;
            let before = shown.len();
            shown.retain(|&at, s| {
                s.object != object || !matches!(locate(heaps, at), Some((_, Region::Single)))
            });
            let ended = before - shown.len();
            if let Some(n) = objects.get_mut(&object) {
                *n = n.saturating_sub(ended as u32);
            }
            ended
        }

        /// The host destroyed `object` (`shape`): the descriptors that show
        /// it become stale; their places, for the error line. `None` if no
        /// descriptor showed it.
        pub(super) fn gone(&mut self, object: usize, shape: &str, frame: u64) -> Option<Vec<String>> {
            if self.objects.remove(&object).is_none_or(|n| n == 0) {
                return None;
            }
            let at: Vec<(usize, Shown)> =
                self.shown.iter().filter(|(_, s)| s.object == object).map(|(&at, &s)| (at, s)).collect();
            if at.is_empty() {
                return None;
            }
            let shape: std::sync::Arc<str> = shape.into();
            let mut said = Vec::with_capacity(at.len());
            for (at, s) in at {
                self.shown.remove(&at);
                said.push(format!("{}, written {} in frame {}", place(&self.heaps, at), s.by, s.frame));
                self.stale.insert(at, Stale { shape: shape.clone(), by: s.by, frames: [s.frame, frame], said: false });
            }
            Some(said)
        }
    }
}

#[cfg(feature = "diagnostics")]
mod on {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    use windows::core::Interface;

    use super::record::{Record, place};

    /// What `crate::host`'s note of an object's end carries for this record.
    pub(crate) const WHAT: &str = "an object a descriptor showed";

    static RECORD: Mutex<Option<Record>> = Mutex::new(None);
    /// The stale descriptors now ([`Record::stale`]'s length).
    static STALE: AtomicUsize = AtomicUsize::new(0);
    /// Since the start: objects destroyed while a descriptor showed them,
    /// those descriptors, the ones written again since, binds whose list
    /// named one, and lists' single-slot records ended by their lists'
    /// completion ([`lists_done_with`]).
    static N: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    const N_OBJECTS: usize = 0;
    const N_SLOTS: usize = 1;
    const N_REWRITTEN: usize = 2;
    const N_LISTED: usize = 3;
    const N_LISTS_DONE: usize = 4;
    /// The lines said of each kind.
    const SAID_MOST: u64 = 600;

    fn record() -> std::sync::MutexGuard<'static, Option<Record>> {
        RECORD.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A host view heap was made: its first handle, the handles' step, and
    /// the ends of its title slots, single slots and staged views.
    /// The heap starts null: what the record has of handles in its range
    /// (a heap made before in the same memory) is dropped.
    pub(crate) fn heap(cpu: usize, step: u32, ends: [u32; 3]) {
        let mut guard = record();
        let stale = guard.get_or_insert_with(Default::default).heap(cpu, step, ends);
        STALE.store(stale, Relaxed);
    }

    pub(super) fn wrote(at: usize, object: Option<&ID3D12Resource>, by: &'static str) {
        let frame = crate::frame::current();
        let raw = object.map_or(0, |o| o.as_raw() as usize);
        let first = {
            let mut guard = record();
            let r = guard.get_or_insert_with(Default::default);
            let wrote = r.wrote(at, raw, by, frame);
            if wrote.rewrote_stale {
                STALE.store(r.stale.len(), Relaxed);
                N[N_REWRITTEN].fetch_add(1, Relaxed);
            }
            wrote.first
        };
        // The object's first descriptor: its end is told from here on. (The
        // caller holds the object, so it does not end before this.)
        if first && let Some(object) = object {
            // SAFETY: a plain query of a live object.
            let d = unsafe { object.GetDesc() };
            crate::host::watch_shown(
                object,
                format!(
                    "{}x{}x{} levels={} format={} flags={:#x} dimension={}, object {raw:#x}",
                    d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0, d.Dimension.0
                ),
            );
        }
    }

    /// See [`super::lists_done_with`].
    pub(super) fn lists_done_with(object: &ID3D12Resource) {
        let raw = object.as_raw() as usize;
        let mut guard = record();
        let Some(r) = guard.as_mut() else { return };
        let ended = r.lists_done_with(raw);
        N[N_LISTS_DONE].fetch_add(ended as u64, Relaxed);
    }

    /// The host destroyed `object` (`shape`: what it was). Called from the
    /// host's destruction of the object, on whatever thread let go of its
    /// last reference: nothing of the layer's is locked here but the record.
    pub(crate) fn gone(object: usize, shape: &str) {
        let frame = crate::frame::current();
        let mut said = {
            let mut guard = record();
            let Some(r) = guard.as_mut() else { return };
            let Some(said) = r.gone(object, shape, frame) else { return };
            STALE.store(r.stale.len(), Relaxed);
            said
        };
        N[N_OBJECTS].fetch_add(1, Relaxed);
        N[N_SLOTS].fetch_add(said.len() as u64, Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < SAID_MOST {
            let n = said.len();
            said.truncate(12);
            tracing::error!(
                "descriptors of destroyed objects: the host destroyed {shape} in frame {frame} while {n} descriptor(s) showed \
                 it: {}",
                said.join("; ")
            );
        }
    }

    /// Whether any descriptor shows a destroyed object now.
    pub(crate) fn stale_any() -> bool {
        STALE.load(Relaxed) != 0
    }

    /// A bind of `program` reads the list of slots `words` (a word with its
    /// top bit set is no slot); `cpu` gives a slot's handle. Said for each
    /// stale descriptor a list names, once.
    pub(crate) fn listed(words: &[u32], cpu: impl Fn(u32) -> usize, program: impl FnOnce() -> String) {
        if !stale_any() {
            return;
        }
        let frame = crate::frame::current();
        let mut said = Vec::new();
        let mut named = 0;
        {
            let mut guard = record();
            let Some(r) = guard.as_mut() else { return };
            for (k, &word) in words.iter().enumerate() {
                if word & (1 << 31) != 0 {
                    continue;
                }
                let at = cpu(word);
                let Some(s) = r.stale.get_mut(&at) else { continue };
                named += 1;
                if !s.said {
                    s.said = true;
                    said.push(format!(
                        "entry {k}: {} shows {}, written {} in frame {}, destroyed in frame {}",
                        place(&r.heaps, at),
                        s.shape,
                        s.by,
                        s.frames[0],
                        s.frames[1]
                    ));
                }
            }
        }
        if named == 0 {
            return;
        }
        N[N_LISTED].fetch_add(1, Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if !said.is_empty() && SAID.fetch_add(1, Relaxed) < SAID_MOST {
            tracing::error!(
                "descriptors of destroyed objects: in frame {frame} a bind of program {} reads a list of slots that names \
                 {named} of them (each said at its first bind): {}",
                program(),
                said.join("; ")
            );
        }
    }

    /// The report's line: the counts since the start and the stale
    /// descriptors now, by where they are and what wrote them.
    pub(crate) fn line() {
        let n: [u64; 5] = std::array::from_fn(|i| N[i].load(Relaxed));
        if n[N_OBJECTS] == 0 {
            return;
        }
        let (now, kinds) = {
            let guard = record();
            let Some(r) = guard.as_ref() else { return };
            let mut kinds: std::collections::BTreeMap<(String, &'static str), u32> = std::collections::BTreeMap::new();
            for (&at, s) in &r.stale {
                let place = place(&r.heaps, at);
                let region = place.split_once('(').map_or(place.as_str(), |p| p.1.trim_end_matches(')')).to_owned();
                *kinds.entry((region, s.by)).or_default() += 1;
            }
            (r.stale.len(), kinds)
        };
        let kinds: Vec<String> = kinds.into_iter().map(|((region, by), n)| format!("{n} {region} written {by}")).collect();
        tracing::debug!(
            "  descriptors of destroyed objects (must be 0): since the start {} objects destroyed while {} descriptors showed \
             them, {} of those written again since, {} binds whose list of slots named one; {} lists' single-slot records \
             ended with their lists; now {now}: {}",
            n[N_OBJECTS],
            n[N_SLOTS],
            n[N_REWRITTEN],
            n[N_LISTED],
            n[N_LISTS_DONE],
            if kinds.is_empty() { "none".to_owned() } else { kinds.join(", ") }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::record::{Record, Region, locate};

    /// One view heap: title slots 0..100, a list's single slots 100..200,
    /// staged views 200..300, handles 32 bytes apart from 0x1000.
    const CPU: usize = 0x1000;
    const STEP: u32 = 32;
    fn at(slot: usize) -> usize {
        CPU + slot * STEP as usize
    }
    fn record() -> Record {
        let mut r = Record::default();
        assert_eq!(r.heap(CPU, STEP, [100, 200, 300]), 0);
        r
    }
    const CHUNK: usize = 0xC0FFEE;
    const TEXTURE: usize = 0xBEEF;

    #[test]
    fn places_of_the_three_regions() {
        let r = record();
        assert_eq!(locate(&r.heaps, at(5)), Some((5, Region::Title)));
        assert_eq!(locate(&r.heaps, at(150)), Some((150, Region::Single)));
        assert_eq!(locate(&r.heaps, at(250)), Some((250, Region::Staged)));
        assert_eq!(locate(&r.heaps, at(300)), None);
    }

    /// The Wave 3 `-Diag` report: a list scratch chunk (4 MiB, 256 KiB) was
    /// shown through single slots of lists that had run, and the host let
    /// go of it after they had: no stale descriptor once the lists are done
    /// with it, and a write of the same slot later starts afresh.
    #[test]
    fn a_chunk_let_go_after_its_lists_ran_leaves_no_stale_single_slot() {
        let mut r = record();
        for slot in [150, 151, 160] {
            r.wrote(at(slot), CHUNK, "as a buffer view", 6434);
        }
        assert_eq!(r.objects[&CHUNK], 3);
        assert_eq!(r.lists_done_with(CHUNK), 3);
        assert_eq!(r.objects[&CHUNK], 0);
        assert!(r.gone(CHUNK, "4194304x1x1", 6436).is_none());
        assert!(r.stale.is_empty());
        assert!(r.shown.is_empty());
        // The slot is taken by another list and written with another object.
        let w = r.wrote(at(150), TEXTURE, "as a buffer view", 6440);
        assert!(w.first && !w.rewrote_stale);
    }

    /// Without the lists being done with it (the bug as it was), the same
    /// end is said: 3 stale single slots.
    #[test]
    fn without_lists_done_the_end_is_said_as_before() {
        let mut r = record();
        for slot in [150, 151, 160] {
            r.wrote(at(slot), CHUNK, "as a buffer view", 6434);
        }
        let said = r.gone(CHUNK, "4194304x1x1", 6436).expect("said");
        assert_eq!(said.len(), 3);
        assert!(said.iter().all(|s| s.contains("a single slot of a list's") && s.contains("frame 6434")));
        assert_eq!(r.stale.len(), 3);
    }

    /// A title slot or a staged view that still shows the chunk is not a
    /// list's to give back: its end is still said (a genuine use after free).
    #[test]
    fn other_regions_still_report_a_destroyed_object() {
        let mut r = record();
        r.wrote(at(150), CHUNK, "as a buffer view", 10);
        r.wrote(at(5), CHUNK, "as a buffer view", 10);
        r.wrote(at(250), CHUNK, "as a buffer view", 10);
        assert_eq!(r.lists_done_with(CHUNK), 1);
        assert_eq!(r.objects[&CHUNK], 2);
        let said = r.gone(CHUNK, "262144x1x1", 12).expect("said");
        assert_eq!(said.len(), 2);
        assert!(said.iter().any(|s| s.contains("a title slot")));
        assert!(said.iter().any(|s| s.contains("a staged view's slot")));
        assert!(r.stale.contains_key(&at(5)) && r.stale.contains_key(&at(250)));
        assert!(!r.stale.contains_key(&at(150)));
    }

    /// Other objects' single slots are untouched, and an object never shown
    /// is a no-op.
    #[test]
    fn lists_done_with_touches_only_its_object() {
        let mut r = record();
        r.wrote(at(150), CHUNK, "as a buffer view", 1);
        r.wrote(at(151), TEXTURE, "as a buffer view", 1);
        assert_eq!(r.lists_done_with(0xDEAD), 0);
        assert_eq!(r.lists_done_with(CHUNK), 1);
        assert_eq!(r.lists_done_with(CHUNK), 0);
        assert_eq!(r.objects[&TEXTURE], 1);
        assert!(r.gone(TEXTURE, "texture", 2).is_some());
    }

    #[test]
    fn rewriting_a_slot_moves_its_count_and_clears_its_staleness() {
        let mut r = record();
        assert!(r.wrote(at(5), TEXTURE, "a", 1).first);
        assert!(r.gone(TEXTURE, "t", 2).is_some());
        assert_eq!(r.stale.len(), 1);
        let w = r.wrote(at(5), CHUNK, "b", 3);
        assert!(w.rewrote_stale && w.first);
        assert!(r.stale.is_empty());
        // Same object again: nothing changes.
        assert_eq!(r.wrote(at(5), CHUNK, "b", 4), super::record::Wrote { rewrote_stale: false, first: false });
        // A null write lets go of the count.
        r.wrote(at(5), 0, "null", 5);
        assert_eq!(r.objects[&CHUNK], 0);
        assert!(r.gone(CHUNK, "c", 6).is_none());
    }

    #[test]
    fn a_new_heap_over_old_handles_drops_their_records() {
        let mut r = record();
        r.wrote(at(5), TEXTURE, "a", 1);
        r.wrote(at(150), CHUNK, "b", 1);
        assert!(r.gone(TEXTURE, "t", 2).is_some());
        assert_eq!(r.heap(CPU, STEP, [100, 200, 300]), 0);
        assert!(r.shown.is_empty());
        assert_eq!(r.objects[&CHUNK], 0);
        assert_eq!(r.heaps.len(), 1);
    }
}
