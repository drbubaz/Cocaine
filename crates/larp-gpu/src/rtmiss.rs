//! Diagnostics (`LARP_RT_MISS_TRACE=1`, off by default): which bottom levels
//! the instance pass did not find, and what became of each before. The pass
//! writes the title addresses it misses into a ring behind the counts
//! ([`crate::rt`]); this keeps the last events of every address and says
//! them with the periodic completeness line.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

/// Names the pass can leave between two looks (a power of two).
pub(crate) const RING: u32 = 64;
/// Events kept of one address.
const KEPT: usize = 10;
/// Addresses said in one look, and how often each is said at most.
const SAID_NOW: usize = 12;
const SAID_EACH: u32 = 4;

#[derive(Clone, Copy)]
struct Event {
    frame: u64,
    what: &'static str,
    detail: u64,
}

#[derive(Default)]
struct Trace {
    events: HashMap<u64, VecDeque<Event>>,
    said: HashMap<u64, u32>,
}

static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_RT_MISS_TRACE").is_ok_and(|v| v.trim() == "1"))
}

/// Something happened to the structure at `at` (`detail`: a list, a build or
/// a line of `rt.rs`, as `what` says).
#[inline]
pub(crate) fn note(at: u64, what: &'static str, detail: u64) {
    if on() {
        keep(at, Event { frame: crate::frame::current(), what, detail });
    }
}

/// [`note`], but not again while it is the last thing noted of `at`: what comes
/// back every frame would push out the event it began with.
#[inline]
pub(crate) fn note_once(at: u64, what: &'static str, detail: u64) {
    if on() {
        keep_once(at, Event { frame: crate::frame::current(), what, detail });
    }
}

#[cold]
fn keep_once(at: u64, event: Event) {
    let last = {
        let trace = TRACE.lock().unwrap_or_else(|e| e.into_inner());
        trace.as_ref().and_then(|t| t.events.get(&at)?.back().copied())
    };
    if last.is_none_or(|e| e.what != event.what) {
        keep(at, event);
    }
}

#[cold]
fn keep(at: u64, event: Event) {
    let mut trace = TRACE.lock().unwrap_or_else(|e| e.into_inner());
    let events = trace.get_or_insert_default().events.entry(at).or_default();
    if events.len() == KEPT {
        events.pop_front();
    }
    events.push_back(event);
}

/// Says the addresses of `missed` with their events; `state` tells what the
/// map holds of one now.
pub(crate) fn report(mut missed: Vec<u64>, state: impl Fn(u64) -> String) {
    missed.retain(|&at| at != 0);
    missed.sort_unstable();
    missed.dedup();
    let frame = crate::frame::current();
    let mut lines = Vec::new();
    {
        let mut trace = TRACE.lock().unwrap_or_else(|e| e.into_inner());
        let Trace { events, said } = trace.get_or_insert_default();
        for &at in &missed {
            let times = said.entry(at).or_default();
            if lines.len() == SAID_NOW || *times == SAID_EACH {
                continue;
            }
            *times += 1;
            let past = events.get(&at).map_or_else(
                || "never seen".to_owned(),
                |e| e.iter().map(|e| format!("{} {} [{}]", e.frame, e.what, e.detail)).collect::<Vec<_>>().join("; "),
            );
            lines.push((at, past));
        }
    }
    for (at, past) in lines {
        tracing::warn!(frame, names = missed.len(), "ray tracing: missed {at:#x}: {}; events: {past}", state(at));
    }
}

#[test]
fn a_repeat_of_the_last_event_is_kept_once() {
    for (frame, what) in [(1, "refused"), (2, "again"), (3, "again"), (4, "refused")] {
        keep_once(0x78, Event { frame, what, detail: frame });
    }
    let trace = TRACE.lock().unwrap();
    let frames: Vec<u64> = trace.as_ref().unwrap().events[&0x78].iter().map(|e| e.frame).collect();
    assert_eq!(frames, [1, 2, 4]);
}

#[test]
fn an_address_keeps_its_last_events() {
    for i in 0..KEPT as u64 + 3 {
        keep(0x77, Event { frame: i, what: "x", detail: i });
    }
    let trace = TRACE.lock().unwrap();
    let events = &trace.as_ref().unwrap().events[&0x77];
    assert_eq!((events.len(), events[0].frame), (KEPT, 3));
}
