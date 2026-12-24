//! `LARP_CUT_LOG=1` (off): what a camera cut or a change of mode does to the
//! frames after it. Marked in the log are the title's reset of the upscaler (a
//! camera cut), the title's camera going from the player's to a scene's and
//! back (`larp-hle` `vehicle.rs`), the upscaler standing still and going on
//! again (a menu, a film, a loading screen), another render or output size,
//! frame generation, Ray Reconstruction or neural rendering going on or off,
//! and a stop of [`STOP`] or longer. [`AFTER`] presents later, or at the next
//! mark, a second line says how long the frames took and what was made, reset,
//! left out and waited for in them.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Instant, SystemTime};

use smallvec::SmallVec;

/// Presents a mark is followed for.
const AFTER: usize = 60;
/// Presents before it that it is compared with.
const BEFORE: usize = 30;
/// Presents in a row without the upscaler after which it stands still.
const STILL: u64 = 4;
/// Microseconds from one present to the next that are a stop.
const STOP: u32 = 250_000;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::renderopt::enabled("LARP_CUT_LOG"))
}

/// What [`counts`] reads, by its place there.
const NAMES: [&str; 18] = [
    "frames by Ray Reconstruction",
    "frames without its guides",
    "frames sent up plain",
    "frames with the last picture kept",
    "changes of denoiser",
    "upscaler histories begun again",
    "DLSS features made",
    "DLSS features let go",
    "presents without inputs for frame generation",
    "presents it stayed off after them",
    "resets of frame generation",
    "pipelines compiled",
    "pipelines loaded",
    "draws left out",
    "draws with the base pipeline",
    "us of waits for pipelines",
    "ray tracing bottom levels built",
    "ray tracing bottom levels updated",
];

type Counts = [u64; NAMES.len()];

/// Microseconds the title's threads waited for pipelines.
static WAITED: AtomicU64 = AtomicU64::new(0);

fn counts() -> Counts {
    let [by_rr, missed, changed] = crate::rr::cut_counts();
    let [made, let_go, begun, plain, kept] = crate::dlss::cut_counts();
    let [no_inputs, stayed_off, fg_resets] = crate::dlssfg::cut_counts();
    let [compiled, loaded, ..] = crate::pipeline::host_counts();
    let [left_out, base] = crate::pipeline::cut_counts();
    let [built, updated] = crate::rt::cut_counts();
    [
        by_rr, missed, plain, kept, changed, begun, made, let_go, no_inputs, stayed_off, fg_resets, compiled, loaded,
        left_out, base, WAITED.load(Relaxed), built, updated,
    ]
}

/// Frames generated to each of the title's; whether Ray Reconstruction and
/// neural rendering are asked for.
type Mode = [u32; 3];

/// Memory made or let go for one use.
struct Memory {
    what: &'static str,
    gone: bool,
    times: u64,
    bytes: u64,
}

/// Since the last present.
static MEMORY: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

fn tally(all: &mut Vec<Memory>, new: Memory) {
    match all.iter_mut().find(|m| (m.what, m.gone) == (new.what, new.gone)) {
        Some(m) => {
            m.times += new.times;
            m.bytes += new.bytes;
        }
        None => all.push(new),
    }
}

fn memory(what: &'static str, gone: bool, bytes: u64) {
    if on() {
        tally(&mut MEMORY.lock().unwrap_or_else(|e| e.into_inner()), Memory { what, gone, times: 1, bytes });
    }
}

/// A resource or a heap of `bytes` was made for `what`.
pub(crate) fn made(what: &'static str, bytes: u64) {
    memory(what, false, bytes);
}

/// One was destroyed.
pub(crate) fn gone(what: &'static str, bytes: u64) {
    memory(what, true, bytes);
}

/// One present: the microseconds since the one before it, and its draws.
type Present = (u32, u32);

/// A mark being followed.
struct Open {
    number: u32,
    why: String,
    /// The guides its upscaler found.
    guides: String,
    at: SystemTime,
    /// The middle ones of the presents before it.
    usual: Present,
    presents: Vec<Present>,
    counted: Counts,
    memory: Vec<Memory>,
}

#[derive(Default)]
struct Log {
    before: VecDeque<Present>,
    /// As of the last present.
    counts: Option<Counts>,
    mode: Option<Mode>,
    sizes: Option<[[u32; 2]; 2]>,
    /// The frame the upscaler was last recorded in, the last one the title
    /// reset it in, and whether it stands still.
    upscaled: u64,
    cut: u64,
    still: bool,
    open: Option<Open>,
    marks: u32,
}

fn middle(of: impl Iterator<Item = u32>) -> u32 {
    let mut all: Vec<u32> = of.collect();
    all.sort_unstable();
    all.get(all.len() / 2).copied().unwrap_or(0)
}

/// Hours, minutes, seconds and milliseconds (UTC), as the log's own lines.
fn clock(at: SystemTime) -> String {
    let ms = at.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_millis()) % 86_400_000;
    format!("{:02}:{:02}:{:02}.{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1_000 % 60, ms % 1_000)
}

impl Log {
    /// Follows the presents from here on for `why`: what to say now. Several
    /// signs within two presents are one change.
    fn mark(&mut self, why: &str, guides: &str) -> Vec<String> {
        if let Some(open) = self.open.as_mut().filter(|open| open.presents.len() < 2) {
            open.why = format!("{}, {why}", open.why);
            open.guides.push_str(guides);
            return vec![format!("cut log {}: and {why}", open.number)];
        }
        let mut said: Vec<String> = self.end().into_iter().collect();
        self.marks += 1;
        said.push(format!("cut log {}: {why}", self.marks));
        self.open = Some(Open {
            number: self.marks,
            why: why.to_owned(),
            guides: guides.to_owned(),
            at: SystemTime::now(),
            usual: (middle(self.before.iter().map(|p| p.0)), middle(self.before.iter().map(|p| p.1))),
            presents: Vec::with_capacity(AFTER),
            counted: Counts::default(),
            memory: Vec::new(),
        });
        said
    }

    /// The upscaler is being recorded in frame `now`: why that is a mark, if
    /// it is one.
    fn upscaling(&mut self, now: u64, cut: bool, sizes: [[u32; 2]; 2]) -> Option<String> {
        let last = std::mem::replace(&mut self.upscaled, now);
        let mut why = Vec::new();
        // A reset asked for again and again is one.
        if cut && std::mem::replace(&mut self.cut, now) + 1 < now {
            why.push("a camera cut".to_owned());
        }
        if std::mem::take(&mut self.still) {
            why.push(format!("the upscaler goes on after {} presents", now.saturating_sub(last + 1)));
        }
        if self.sizes.replace(sizes).is_some_and(|was| was != sizes) {
            let [render, output] = sizes;
            why.push(format!("now {}x{} to {}x{}", render[0], render[1], output[0], output[1]));
        }
        (!why.is_empty()).then(|| why.join(", "))
    }

    /// Frame `now` was presented; `counts` as of now, `memory` since the
    /// present before it.
    fn frame(&mut self, now: u64, present: Present, mode: Mode, counts: Counts, memory: Vec<Memory>) -> Vec<String> {
        let mut why = Vec::new();
        if present.0 >= STOP {
            why.push(format!("a stop of {} ms", present.0 / 1_000));
        }
        if !self.still && self.upscaled != 0 && now >= self.upscaled + STILL {
            self.still = true;
            why.push("the upscaler stands still".to_owned());
        }
        if self.mode.replace(mode).is_some_and(|was| was != mode) {
            let [generated, rr, nr] = mode;
            let is = |on: u32| if on != 0 { "on" } else { "off" };
            why.push(format!("now {generated} frames generated to each, Ray Reconstruction {}, neural rendering {}", is(rr), is(nr)));
        }
        let mut said = if why.is_empty() { Vec::new() } else { self.mark(&why.join(", "), "") };
        let before = self.counts.replace(counts).unwrap_or(counts);
        self.before.push_back(present);
        if self.before.len() > BEFORE {
            self.before.pop_front();
        }
        if let Some(open) = &mut self.open {
            open.presents.push(present);
            for (counted, (now, before)) in open.counted.iter_mut().zip(counts.into_iter().zip(before)) {
                // Less than before: the log's own lines took what was counted.
                *counted += now.checked_sub(before).unwrap_or(now);
            }
            for new in memory {
                tally(&mut open.memory, new);
            }
            if open.presents.len() >= AFTER {
                said.extend(self.end());
            }
        }
        said
    }

    /// The line of the mark followed so far.
    fn end(&mut self) -> Option<String> {
        let open = self.open.take()?;
        let ms = |us: u32| f64::from(us) / 1e3;
        let listed = |all: Vec<String>| if all.is_empty() { "nothing".to_owned() } else { all.join(", ") };
        let (usual, draws) = open.usual;
        let times = || open.presents.iter().map(|p| p.0);
        let late: Vec<u32> = times().filter(|&t| t > usual + usual / 4).collect();
        let (at, longest) = times().enumerate().max_by_key(|&(_, t)| t).unwrap_or_default();
        let first: Vec<String> = times().take(12).map(|t| format!("{:.0}", ms(t))).collect();
        let counted = NAMES.iter().zip(open.counted).filter(|&(_, n)| n != 0).map(|(name, n)| format!("{name} {n}"));
        let memory = |gone: bool| {
            let of = open.memory.iter().filter(|m| m.gone == gone);
            listed(of.map(|m| format!("{} {} ({:.1} MB)", m.what, m.times, m.bytes as f64 / f64::from(1 << 20))).collect())
        };
        Some(format!(
            "cut log {} ({} at {}): {} presents, {:.1} ms each before it, then {}; {} longer by over a quarter, {:.0} ms too \
             long in all, the longest {:.1} ms as number {}; draws {} before it, {} in the first, {} usual after; {}{}; memory \
             made: {}; let go: {}",
            open.number,
            open.why,
            clock(open.at),
            open.presents.len(),
            ms(usual),
            first.join(" "),
            late.len(),
            late.iter().map(|&t| ms(t - usual)).sum::<f64>(),
            ms(longest),
            at + 1,
            draws,
            open.presents.first().map_or(0, |p| p.1),
            middle(open.presents.iter().map(|p| p.1)),
            open.guides,
            listed(counted.collect()),
            memory(false),
            memory(true),
        ))
    }
}

static LOG: Mutex<Option<Log>> = Mutex::new(None);

fn log() -> MutexGuard<'static, Option<Log>> {
    LOG.lock().unwrap_or_else(|e| e.into_inner())
}

fn say(lines: Vec<String>) {
    for line in lines {
        tracing::info!("{line}");
    }
}

/// When a marked frame's upscaler was recorded ahead of the frame's own
/// G-buffer, and the targets it knew: until that one is bound.
static AWAITED: Mutex<Option<(Instant, SmallVec<[usize; 8]>)>> = Mutex::new(None);
static AWAITS: AtomicBool = AtomicBool::new(false);

/// The title's upscaler dispatch is being recorded; nothing is reset yet.
pub(crate) fn upscaling(cut: bool, render: [u32; 2], output: [u32; 2]) {
    if !on() {
        return;
    }
    let now = crate::queue::presented() + 1;
    let mut log = log();
    let log = log.get_or_insert_with(Log::default);
    let Some(why) = log.upscaling(now, cut, [render, output]) else { return };
    if !crate::rr::asked() {
        return say(log.mark(&why, ""));
    }
    let bound = crate::rr::gbuffer::latest();
    let guides = match &bound {
        None => "no G-buffer known at the upscaler; ".to_owned(),
        Some(b) if b.frame >= now => "the frame's G-buffer bound before the upscaler; ".to_owned(),
        Some(b) => format!("at the upscaler the G-buffer last bound {} presents ago; ", now - b.frame),
    };
    say(log.mark(&why, &guides));
    if bound.as_ref().is_none_or(|b| b.frame < now) {
        let known = bound.map(|b| b.slots).unwrap_or_default();
        *AWAITED.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), known));
        AWAITS.store(true, Relaxed);
    }
}

/// The title bound its G-buffer, `targets` in the order of its slots.
pub(crate) fn gbuffer(targets: impl Iterator<Item = usize>) {
    if !AWAITS.load(Relaxed) || !AWAITS.swap(false, Relaxed) {
        return;
    }
    let Some((since, known)) = AWAITED.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    let after = since.elapsed().as_secs_f64() * 1e3;
    let which = if targets.eq(known) { "the same" } else { "other" };
    if let Some(open) = log().as_mut().and_then(|log| log.open.as_mut()) {
        open.guides.push_str(&format!("the next one bound {after:.1} ms after it, {which} targets; "));
    }
}

/// A frame of the title's was presented, `us` after the one before it, with
/// `draws` draws and `waited` microseconds of waits for pipelines.
pub(crate) fn frame(us: u32, draws: u64, waited: u64) {
    if !on() {
        return;
    }
    WAITED.fetch_add(waited, Relaxed);
    let mode = [crate::dlssfg::generated_each(), crate::rr::asked().into(), crate::dlss::nr::asked().into()];
    let counts = counts();
    let memory = std::mem::take(&mut *MEMORY.lock().unwrap_or_else(|e| e.into_inner()));
    let mut log = log();
    let log = log.get_or_insert_with(Log::default);
    say(log.frame(crate::queue::presented(), (us, draws as u32), mode, counts, memory));
}

/// The title's camera changed to one of `whose`.
pub fn camera(whose: &str) {
    if on() {
        say(log().get_or_insert_with(Log::default).mark(&format!("the title's camera: {whose}"), ""));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: [[u32; 2]; 2] = [[2560, 1440], [3840, 2160]];

    fn present(log: &mut Log, now: u64, ms: u32, draws: u32) -> Vec<String> {
        log.frame(now, (ms * 1_000, draws), Mode::default(), Counts::default(), Vec::new())
    }

    /// `n` presents of 40 ms, the upscaler in each: the frame after them.
    fn play(log: &mut Log, from: u64, n: u64) -> u64 {
        for frame in from..from + n {
            assert_eq!(log.upscaling(frame, false, SIZES), None);
            assert!(present(log, frame, 40, 8_000).is_empty());
        }
        from + n
    }

    #[test]
    fn a_cut_is_followed_for_its_presents() {
        let mut log = Log::default();
        let at = play(&mut log, 1, 40);
        let why = log.upscaling(at, true, SIZES).unwrap();
        assert_eq!(why, "a camera cut");
        assert_eq!(log.mark(&why, "no G-buffer known at the upscaler; "), ["cut log 1: a camera cut"]);
        let mut counts = Counts::default();
        counts[6] = 2;
        let memory = vec![Memory { what: "texture objects", gone: false, times: 3, bytes: 3 << 20 }];
        assert!(log.frame(at, (75_000, 16_000), Mode::default(), counts, memory).is_empty());
        // Asked for again in the next frame: the same cut.
        assert_eq!(log.upscaling(at + 1, true, SIZES), None);
        for frame in at + 1..at + AFTER as u64 - 1 {
            // The counters begin at 0 again here, as after the log's lines.
            assert!(present(&mut log, frame, 40, 9_000).is_empty());
            log.upscaling(frame + 1, false, SIZES);
        }
        let said = present(&mut log, at + AFTER as u64 - 1, 40, 9_000);
        assert_eq!(said.len(), 1, "{said:?}");
        for part in [
            "): 60 presents, 40.0 ms each before it, then 75 40 40 ",
            "; 1 longer by over a quarter, 35 ms too long in all, the longest 75.0 ms as number 1; draws 8000 before it, 16000 in \
             the first, 9000 usual after; no G-buffer known at the upscaler; DLSS features made 2; memory made: texture objects 3 \
             (3.0 MB); let go: nothing",
        ] {
            assert!(said[0].contains(part), "{part}: {}", said[0]);
        }
        assert!(log.open.is_none());
    }

    #[test]
    fn signs_of_one_change_go_together_and_the_next_mark_ends_the_last() {
        let mut log = Log::default();
        let at = play(&mut log, 1, 40);
        log.mark("a camera cut", "");
        assert_eq!(log.mark("the title's camera: non_gameplay", ""), ["cut log 1: and the title's camera: non_gameplay"]);
        assert_eq!(present(&mut log, at, 300, 9_000), ["cut log 1: and a stop of 300 ms"]);
        assert!(present(&mut log, at + 1, 40, 9_000).is_empty());
        let said = log.mark("a camera cut", "");
        assert_eq!(said.len(), 2);
        assert!(said[0].starts_with("cut log 1 (a camera cut, the title's camera: non_gameplay, a stop of 300 ms at "), "{}", said[0]);
        assert!(said[0].contains("): 2 presents, "), "{}", said[0]);
        assert_eq!(said[1], "cut log 2: a camera cut");
    }

    #[test]
    fn the_upscaler_standing_still_and_going_on_and_new_modes_are_marks() {
        let mut log = Log::default();
        let at = play(&mut log, 1, 40);
        for frame in at..at + STILL - 1 {
            assert!(present(&mut log, frame, 16, 4).is_empty());
        }
        assert_eq!(present(&mut log, at + STILL - 1, 16, 4), ["cut log 1: the upscaler stands still"]);
        assert!(present(&mut log, at + STILL, 16, 4).is_empty(), "said once");
        let why = log.upscaling(at + 100, false, [[1920, 1080], SIZES[1]]);
        assert_eq!(why.as_deref(), Some("the upscaler goes on after 100 presents, now 1920x1080 to 3840x2160"));
        let said = log.frame(at + 100, (40_000, 4), [1, 1, 0], Counts::default(), Vec::new());
        assert_eq!(said.last().unwrap(), "cut log 2: now 1 frames generated to each, Ray Reconstruction on, neural rendering off");
    }

    #[test]
    fn memory_of_one_use_is_added_up() {
        let mut all = Vec::new();
        for (gone, bytes) in [(false, 10), (true, 5), (false, 20)] {
            tally(&mut all, Memory { what: "ray tracing", gone, times: 1, bytes });
        }
        let all: Vec<_> = all.iter().map(|m| (m.gone, m.times, m.bytes)).collect();
        assert_eq!(all, [(false, 2, 30), (true, 1, 5)]);
    }

    #[test]
    fn the_clock_is_the_logs() {
        let at = SystemTime::UNIX_EPOCH + std::time::Duration::from_millis(86_400_000 * 3 + 3_723_045);
        assert_eq!(clock(at), "01:02:03.045");
    }
}
