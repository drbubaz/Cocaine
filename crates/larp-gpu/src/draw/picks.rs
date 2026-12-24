//! What the pass over the buffer views shaders pick by index
//! (`State::heap_buffers`) keeps of each title slot from pass to pass, and
//! the ways it asks for slots: by the view table's entry a slot's record
//! names, by the title memory its view watches, and per host copy, the span
//! its views read.
//!
//! The three are apart: each keeps its own part of every slot, in pages by
//! slot, and no part reads another's. A pass that looks at tens of thousands
//! of slots at once (the title writes some 58,000 in one frame at respawns
//! and new areas) keeps the three on three threads (`Picks::parts`). As one
//! map of slots with ordered maps and sets under it, updated by one thread
//! while every list waited to close, such a pass took 25 to 31 ms.

use std::sync::Arc;

use super::{HeldSplit, HoldKind, meets};
use crate::host::FastMap;

/// No entry, no slot, no place.
const NONE: u32 = u32::MAX;

/// What was found of one title slot.
pub(super) struct Picked<T = crate::shadow::Shadow> {
    /// The host copy the slot's view reads and the range `[from, to)` it
    /// reads there; none while its memory has no copy.
    pub(super) copy: Option<(Arc<T>, u64, u64)>,
    /// The title memory whose host copies decide `copy`
    /// (`descriptor::host::buffer_copy_watched`).
    pub(super) watch: (u64, u64),
    /// The view table's entry the slot's record names, if it names one.
    pub(super) entry: Option<u32>,
}

/// Values by a small number, in pages made as they are first written: slots
/// and entries lie apart in a wide range.
struct Paged<V> {
    pages: Vec<Option<Box<[V]>>>,
    /// What a number never written holds.
    fresh: V,
}

const PAGE: usize = 1024;

impl<V: Copy> Paged<V> {
    fn new(fresh: V) -> Self {
        Self { pages: Vec::new(), fresh }
    }

    #[inline]
    fn get(&self, i: u32) -> V {
        match self.pages.get(i as usize / PAGE) {
            Some(Some(page)) => page[i as usize % PAGE],
            _ => self.fresh,
        }
    }

    #[inline]
    fn at(&mut self, i: u32) -> &mut V {
        let page = i as usize / PAGE;
        if self.pages.len() <= page {
            self.pages.resize_with(page + 1, || None);
        }
        let fresh = self.fresh;
        &mut self.pages[page].get_or_insert_with(|| vec![fresh; PAGE].into())[i as usize % PAGE]
    }
}

/// Which slots' records name each entry of the view table: asked only by the
/// whole entry. A slot is under one entry at a time, so each entry's slots
/// are a list threaded through the slots, and putting or taking a slot
/// touches its neighbours alone however many slots share the entry.
pub(super) struct EntrySlots {
    /// By entry: the first slot of its list.
    first: Paged<u32>,
    /// By slot: the entry it is under, the slots before and after it.
    links: Paged<EntryLink>,
}

#[derive(Clone, Copy)]
struct EntryLink {
    entry: u32,
    before: u32,
    after: u32,
}

impl Default for EntrySlots {
    fn default() -> Self {
        Self { first: Paged::new(NONE), links: Paged::new(EntryLink { entry: NONE, before: NONE, after: NONE }) }
    }
}

impl EntrySlots {
    /// Puts `slot` under `entry`, or under none.
    pub(super) fn set(&mut self, slot: u32, entry: Option<u32>) {
        let entry = entry.unwrap_or(NONE);
        let EntryLink { entry: under, before, after } = self.links.get(slot);
        if under == entry {
            return;
        }
        if under != NONE {
            if after != NONE {
                self.links.at(after).before = before;
            }
            if before != NONE {
                self.links.at(before).after = after;
            } else {
                *self.first.at(under) = after;
            }
        }
        let after = if entry == NONE { NONE } else { std::mem::replace(self.first.at(entry), slot) };
        if after != NONE {
            self.links.at(after).before = slot;
        }
        *self.links.at(slot) = EntryLink { entry, before: NONE, after };
    }

    /// The slots whose record names `entry`, in no order.
    pub(super) fn of(&self, entry: u32) -> impl Iterator<Item = u32> + '_ {
        let next = |slot: u32| (slot != NONE).then_some(slot);
        std::iter::successors(next(self.first.get(entry)), move |&slot| next(self.links.get(slot).after))
    }
}

/// Which slots' views watch title memory that changed. A slot is in one list
/// alone, by the size of its watch and where it begins, so a look at a range
/// goes through the lists of the places it meets and of the one before.
pub(super) struct WatchSlots {
    /// By slot: its watch and its place in `lists`.
    places: Paged<WatchPlace>,
    lists: Vec<Vec<Watch>>,
    /// Per size of [`WATCH_SHIFTS`]: the list of the watches that begin in
    /// each place of that size.
    begins: [FastMap<u64, u32>; WATCH_SHIFTS.len()],
}

#[derive(Clone, Copy)]
struct WatchPlace {
    watch: (u64, u64),
    list: u32,
    at: u32,
}

#[derive(Clone, Copy)]
struct Watch {
    from: u64,
    to: u64,
    slot: u32,
}

/// The sizes of places (as shifts) watches are listed by: a watch is listed
/// by the first that holds its length, so it ends in the place it begins in
/// or in the next. Most are a few KiB; one longer than the last size is in
/// [`WatchSlots::LONG`].
const WATCH_SHIFTS: [u32; 3] = [20, 24, 28];

impl Default for WatchSlots {
    fn default() -> Self {
        Self {
            places: Paged::new(WatchPlace { watch: (0, 0), list: NONE, at: 0 }),
            lists: vec![Vec::new(), Vec::new()],
            begins: Default::default(),
        }
    }
}

impl WatchSlots {
    /// The list of watches of no memory, which nothing meets.
    const EMPTY: u32 = 0;
    /// The list of watches longer than every place.
    const LONG: u32 = 1;

    /// The list a watch belongs to.
    fn list_of(&mut self, (from, to): (u64, u64)) -> u32 {
        if to <= from {
            return Self::EMPTY;
        }
        let Some(size) = WATCH_SHIFTS.iter().position(|&shift| to - from <= 1 << shift) else {
            return Self::LONG;
        };
        let lists = &mut self.lists;
        *self.begins[size].entry(from >> WATCH_SHIFTS[size]).or_insert_with(|| {
            lists.push(Vec::new());
            lists.len() as u32 - 1
        })
    }

    /// Lists `slot` by `watch`, or not at all.
    pub(super) fn set(&mut self, slot: u32, watch: Option<(u64, u64)>) {
        let was = self.places.get(slot);
        if was.list != NONE {
            if Some(was.watch) == watch {
                return;
            }
            let list = &mut self.lists[was.list as usize];
            list.swap_remove(was.at as usize);
            if let Some(moved) = list.get(was.at as usize) {
                self.places.at(moved.slot).at = was.at;
            }
        } else if watch.is_none() {
            return;
        }
        let now = match watch {
            Some(watch) => {
                let list = self.list_of(watch);
                let into = &mut self.lists[list as usize];
                into.push(Watch { from: watch.0, to: watch.1, slot });
                WatchPlace { watch, list, at: into.len() as u32 - 1 }
            }
            None => WatchPlace { watch: (0, 0), list: NONE, at: 0 },
        };
        *self.places.at(slot) = now;
    }

    /// The watch of `slot`, if it has a pick.
    #[cfg(any(test, feature = "diagnostics"))]
    fn get(&self, slot: u32) -> Option<(u64, u64)> {
        let place = self.places.get(slot);
        (place.list != NONE).then_some(place.watch)
    }

    /// Every slot with a pick, in no order.
    pub(super) fn slots(&self) -> impl Iterator<Item = u32> + '_ {
        self.lists.iter().flatten().map(|watch| watch.slot)
    }

    /// Appends the slots whose watches meet the sorted, disjoint `changes`,
    /// each once.
    pub(super) fn meeting(&self, changes: &[(u64, u64)], out: &mut Vec<u32>) {
        fn look(list: &[Watch], changes: &[(u64, u64)], out: &mut Vec<u32>) {
            match changes {
                [] => {}
                &[(from, to)] => {
                    out.extend(list.iter().filter(|w| w.from < to && w.to > from).map(|w| w.slot));
                }
                _ => out.extend(list.iter().filter(|w| meets(changes, (w.from, w.to))).map(|w| w.slot)),
            }
        }
        look(&self.lists[Self::LONG as usize], changes, out);
        for (begins, shift) in self.begins.iter().zip(WATCH_SHIFTS) {
            // The first place no change before this one looked at.
            let mut next = 0;
            for (i, &(from, to)) in changes.iter().enumerate() {
                if to <= from {
                    continue;
                }
                let first = (from >> shift).saturating_sub(1).max(next);
                let last = (to - 1) >> shift;
                if first > last {
                    continue;
                }
                next = last + 1;
                // A change before this one that meets a watch looked at its
                // place already; one past the place after it meets none.
                let mut place = |place: u64, list: u32| {
                    let end = u128::from(place + 2) << shift;
                    let rest = &changes[i..];
                    let most = rest.partition_point(|c| u128::from(c.0) < end);
                    look(&self.lists[list as usize], &rest[..most], out);
                };
                if last - first < begins.len() as u64 {
                    for at in first..=last {
                        if let Some(&list) = begins.get(&at) {
                            place(at, list);
                        }
                    }
                } else {
                    for (&at, &list) in begins.iter().filter(|(at, _)| (first..=last).contains(*at)) {
                        place(at, list);
                    }
                }
            }
        }
    }

    /// [`WatchSlots::meeting`] with every watch tested
    /// (`LARP_FAST_HEAP_PASS=0`, and the lists' oracle in tests).
    pub(super) fn meeting_linear(&self, changes: &[(u64, u64)], out: &mut Vec<u32>) {
        for watch in self.lists[1..].iter().flatten() {
            if meets(changes, (watch.from, watch.to)) {
                out.push(watch.slot);
            }
        }
    }
}

/// Per host copy that slots' views read, the span they cover: from the
/// lowest beginning to the highest end. A pass refreshes each copy over it.
pub(super) struct CopySpans<T> {
    /// By slot: what its view reads and its place in the copy's `views`.
    places: Paged<SpanPlace>,
    spans: Vec<Span<T>>,
    /// The span of each copy, by the copy's address (the span holds it).
    by_copy: FastMap<usize, u32>,
    /// Spans of no copy, to use again.
    free: Vec<u32>,
    /// Spans to work out again ([`Span::changed`]).
    changed: Vec<u32>,
    /// The slots whose view reads a copy.
    views: u32,
    /// `(copy, from, to)` of every span, until one changes. A pass already
    /// using the old slice owns its own reference.
    published: Option<Arc<[(Arc<T>, u64, u64)]>>,
    /// `published` sorted by what the pass does with each copy
    /// ([`HeldSplit`], `LARP_HEAP_HELD_SNAP`): made anew with it.
    held_split: Option<Arc<HeldSplit<T>>>,
}

#[derive(Clone, Copy)]
struct SpanPlace {
    copy: usize,
    from: u64,
    to: u64,
    span: u32,
    at: u32,
}

struct Span<T> {
    copy: Option<Arc<T>>,
    /// As last worked out ([`CopySpans::settle`]).
    from: u64,
    to: u64,
    /// One of its ends may have moved since.
    changed: bool,
    views: Vec<SpanView>,
}

#[derive(Clone, Copy)]
struct SpanView {
    from: u64,
    to: u64,
    slot: u32,
}

impl<T> Default for CopySpans<T> {
    fn default() -> Self {
        Self {
            places: Paged::new(SpanPlace { copy: 0, from: 0, to: 0, span: NONE, at: 0 }),
            spans: Vec::new(),
            by_copy: Default::default(),
            free: Vec::new(),
            changed: Vec::new(),
            views: 0,
            published: None,
            held_split: None,
        }
    }
}

impl<T> CopySpans<T> {
    /// Notes that `slot`'s view reads `[from, to)` of a copy, or none.
    pub(super) fn set(&mut self, slot: u32, copy: Option<(&Arc<T>, u64, u64)>) {
        let was = self.places.get(slot);
        let key = copy.map_or(0, |(copy, ..)| Arc::as_ptr(copy) as usize);
        if was.span != NONE {
            let span = &mut self.spans[was.span as usize];
            // The view was at an end of the span: it may be shorter now.
            let mut moved = was.from == span.from || was.to == span.to;
            if let Some((_, from, to)) = copy
                && key == was.copy
            {
                if (from, to) == (was.from, was.to) {
                    return;
                }
                moved |= from < span.from || to > span.to;
                span.views[was.at as usize] = SpanView { from, to, slot };
                *self.places.at(slot) = SpanPlace { from, to, ..was };
            } else {
                span.views.swap_remove(was.at as usize);
                moved |= span.views.is_empty();
                if let Some(last) = span.views.get(was.at as usize) {
                    self.places.at(last.slot).at = was.at;
                }
                self.views -= 1;
            }
            if moved && !std::mem::replace(&mut span.changed, true) {
                self.changed.push(was.span);
            }
            if key == was.copy {
                return;
            }
        }
        let Some((copy, from, to)) = copy else {
            if was.span != NONE {
                self.places.at(slot).span = NONE;
            }
            return;
        };
        let at = *self.by_copy.entry(key).or_insert_with(|| {
            let at = self.free.pop().unwrap_or_else(|| {
                self.spans.push(Span { copy: None, from: 0, to: 0, changed: false, views: Vec::new() });
                self.spans.len() as u32 - 1
            });
            let span = &mut self.spans[at as usize];
            // No view is within it: the first looks at it again.
            (span.copy, span.from, span.to) = (Some(copy.clone()), u64::MAX, 0);
            at
        });
        let span = &mut self.spans[at as usize];
        span.views.push(SpanView { from, to, slot });
        *self.places.at(slot) = SpanPlace { copy: key, from, to, span: at, at: span.views.len() as u32 - 1 };
        self.views += 1;
        if (from < span.from || to > span.to) && !std::mem::replace(&mut span.changed, true) {
            self.changed.push(at);
        }
    }

    /// Works out the spans whose ends may have moved and lets go of the
    /// copies no view reads any more. A pass asks for the spans once its
    /// slots are kept, and with that settles them.
    fn settle(&mut self) {
        let mut stale = false;
        for at in self.changed.drain(..) {
            let span = &mut self.spans[at as usize];
            span.changed = false;
            if span.views.is_empty() {
                if let Some(copy) = span.copy.take() {
                    self.by_copy.remove(&(Arc::as_ptr(&copy) as usize));
                }
                // The few copies thousands of slots read keep no storage.
                span.views.shrink_to(64);
                self.free.push(at);
                stale = true;
                continue;
            }
            let ends = span.views.iter().fold((u64::MAX, 0), |(from, to), v| (v.from.min(from), v.to.max(to)));
            if ends != (span.from, span.to) {
                (span.from, span.to) = ends;
                stale = true;
            }
        }
        if stale {
            self.published = None;
            self.held_split = None;
        }
    }

    /// `(copy, from, to)` of every span, made anew only when one was added,
    /// removed or moved an end.
    pub(super) fn published(&mut self) -> Arc<[(Arc<T>, u64, u64)]> {
        self.settle();
        self.published
            .get_or_insert_with(|| {
                let spans = self.spans.iter();
                spans.filter_map(|span| Some((span.copy.clone()?, span.from, span.to))).collect::<Vec<_>>().into()
            })
            .clone()
    }

    /// The published spans sorted by `kind` ([`HeldSplit`]), made again only
    /// when the published spans were.
    pub(super) fn held_split(&mut self, kind: impl Fn(&T) -> HoldKind) -> Arc<HeldSplit<T>> {
        let spans = self.published();
        self.held_split.get_or_insert_with(|| Arc::new(HeldSplit::of(&spans, kind))).clone()
    }

    /// The whole span of every copy a view of one of `slots` reads now, each
    /// copy once (a delta pass, `HeapPassScope::Delta`): the span of all the
    /// copy's views, not only those in `slots`, as a full pass refreshes it.
    /// A slot that reads no copy names none.
    pub(super) fn touched(&mut self, slots: &[u32]) -> Vec<(Arc<T>, u64, u64)> {
        self.settle();
        let mut seen = crate::host::FastSet::<u32>::default();
        let spans = slots.iter().map(|&slot| self.places.get(slot).span);
        spans
            .filter(|&at| at != NONE && seen.insert(at))
            .filter_map(|at| self.spans.get(at as usize))
            .filter_map(|span| Some((span.copy.clone()?, span.from, span.to)))
            .collect()
    }

    /// The slots whose view reads a copy.
    pub(super) fn views(&self) -> u32 {
        self.views
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn get(&self, slot: u32) -> Option<(Arc<T>, u64, u64)> {
        let place = self.places.get(slot);
        let span = self.spans.get(place.span as usize)?;
        Some((span.copy.clone()?, place.from, place.to))
    }
}

/// The pass's slots of one host heap, with what names the ones to look at
/// again: a release by the entry of the view it ends, a change of host
/// copies by the memory it is told for.
pub(super) struct Picks<T = crate::shadow::Shadow> {
    pub(super) passes: u64,
    /// The counts of copy changes (`descriptor::stage::seq`) and of ended
    /// views (`descriptor::ended_count`) the last pass began at.
    pub(super) seq: u64,
    pub(super) ended: u64,
    /// Where the sweep's next share begins.
    #[cfg(feature = "diagnostics")]
    pub(super) cursor: u32,
    pub(super) entries: EntrySlots,
    pub(super) watches: WatchSlots,
    pub(super) spans: CopySpans<T>,
    /// The pass's slot list, kept for its capacity: a full look names some
    /// 80,000 slots, and growing a fresh list to that every pass is waste.
    pub(super) scratch: Vec<u32>,
    /// Reusable per-slot output of a parallel pass.
    pub(super) out: Vec<ResolvedSlot<T>>,
}

impl<T> Default for Picks<T> {
    fn default() -> Self {
        Self {
            passes: 0,
            seq: 0,
            ended: 0,
            #[cfg(feature = "diagnostics")]
            cursor: 0,
            entries: Default::default(),
            watches: Default::default(),
            spans: Default::default(),
            scratch: Vec::new(),
            out: Vec::new(),
        }
    }
}

/// What a look at one slot gave.
pub(super) enum ResolvedSlot<T> {
    /// Held descriptor: what is kept of it stays until the drain publishes
    /// its removal.
    Held,
    /// Resolved descriptor (possibly `None` if removed or without a copy).
    Resolved(Option<Picked<T>>),
}

impl<T> Default for ResolvedSlot<T> {
    fn default() -> Self {
        Self::Held
    }
}

impl<T> Picks<T> {
    /// Keeps `now` of `slot`; none: the slot holds no buffer view.
    pub(super) fn update(&mut self, slot: u32, now: Option<Picked<T>>) {
        let now = now.as_ref();
        self.entries.set(slot, now.and_then(|p| p.entry));
        self.watches.set(slot, now.map(|p| p.watch));
        self.spans.set(slot, now.and_then(|p| p.copy.as_ref()).map(|(copy, from, to)| (copy, *from, *to)));
    }

    /// [`Picks::update`] that takes the slot out and puts it again even
    /// where nothing changed (`LARP_FAST_HEAP_PASS=0`).
    pub(super) fn replace_always(&mut self, slot: u32, now: Option<Picked<T>>) {
        self.update(slot, None);
        self.update(slot, now);
    }

    /// The parts to keep the outcome of a look at many slots in, each on a
    /// thread of its own: call [`Part::keep`] once for each.
    pub(super) fn parts(&mut self) -> [Part<'_, T>; 3] {
        [Part::Spans(&mut self.spans), Part::Watches(&mut self.watches), Part::Entries(&mut self.entries)]
    }

    /// What is kept of `slot`.
    #[cfg(any(test, feature = "diagnostics"))]
    pub(super) fn get(&self, slot: u32) -> Option<Picked<T>> {
        let watch = self.watches.get(slot)?;
        let entry = self.entries.links.get(slot).entry;
        Some(Picked { copy: self.spans.get(slot), watch, entry: (entry != NONE).then_some(entry) })
    }

    /// What a look at a slot no event named found changed, as an index of
    /// `HEAP_SWEEP_FOUND`: `before` and `now` what was kept of the slot
    /// and what is, `alive` whether its record names a view now.
    #[cfg(feature = "diagnostics")]
    pub(super) fn unheard(before: Option<&Picked<T>>, alive: bool, now: Option<&Picked<T>>) -> Option<usize> {
        let had = before.and_then(|p| p.copy.as_ref());
        let has = now.and_then(|p| p.copy.as_ref());
        match (had, has) {
            (_, None) if before.is_some() && !alive => Some(0),
            (Some(_), None) => Some(1),
            (None, Some(_)) => Some(2),
            (Some(a), Some(b)) if !Arc::ptr_eq(&a.0, &b.0) => Some(3),
            (Some(a), Some(b)) if (a.1, a.2) != (b.1, b.2) => Some(4),
            _ => None,
        }
    }
}

/// One of the three parts of [`Picks`].
pub(super) enum Part<'a, T> {
    Spans(&'a mut CopySpans<T>),
    Watches(&'a mut WatchSlots),
    Entries(&'a mut EntrySlots),
}

impl<T> Part<'_, T> {
    /// Keeps this part of what was found of each of `slots`. Together the
    /// three parts keep what [`Picks::update`] does.
    pub(super) fn keep(&mut self, slots: &[u32], found: &[ResolvedSlot<T>]) {
        let found = slots.iter().zip(found).filter_map(|(&slot, found)| match found {
            ResolvedSlot::Held => None,
            ResolvedSlot::Resolved(now) => Some((slot, now.as_ref())),
        });
        match self {
            Self::Spans(spans) => found.for_each(|(slot, now)| {
                spans.set(slot, now.and_then(|p| p.copy.as_ref()).map(|(copy, from, to)| (copy, *from, *to)));
            }),
            Self::Watches(watches) => found.for_each(|(slot, now)| watches.set(slot, now.map(|p| p.watch))),
            Self::Entries(entries) => found.for_each(|(slot, now)| entries.set(slot, now.and_then(|p| p.entry))),
        }
    }
}
