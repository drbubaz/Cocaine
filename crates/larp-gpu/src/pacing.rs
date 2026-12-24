//! Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! Shown-frame cap (`LARP_FRAME_CAP`): one owner paces the base frame so
//! base x (generated + 1) stays at the shown limit, Reflex's frame limiter
//! when the driver takes it, else the frame clock.

use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

pub const ENV: &str = "LARP_FRAME_CAP";

// Only the local FSR worker spaces a generated/real pair. Streamline
// schedules its own presents and must never enter this wait. Bound the
// HIGHEST-priority tail even when a legacy setting asks for milliseconds.
pub(crate) const MAX_FG_SPIN: Duration = Duration::from_micros(500);

pub(crate) fn fg_wait_parts(remaining: Duration, requested: Duration) -> (Duration, Duration) {
    let spin = remaining.min(requested).min(MAX_FG_SPIN);
    (remaining - spin, spin)
}

/// An optional background throttle is a title-clock constraint, so it
/// participates in owner selection instead of adding a second limiter.
fn parse_unfocused_fps(raw: Option<&str>) -> Option<u32> {
    raw?.trim()
        .parse()
        .ok()
        .filter(|fps| (1..=1000).contains(fps))
}

pub(crate) fn title_interval(base: Duration, focused: bool) -> Duration {
    static BACKGROUND: OnceLock<Option<Duration>> = OnceLock::new();
    if focused {
        return base;
    }
    let background = BACKGROUND.get_or_init(|| {
        parse_unfocused_fps(std::env::var("LARP_UNFOCUSED_FPS").ok().as_deref())
            .map(|fps| Duration::from_nanos(1_000_000_000u64.div_ceil(u64::from(fps))))
    });
    base.max(background.unwrap_or_default())
}

/// The frame times a generator is told, in milliseconds: shorter ones are held to the low end, and a gap past the
/// high end (a loading screen, a pause, a window drag) starts the estimate anew rather than counting as a frame.
pub(crate) const FRAME_TIME_MS: std::ops::RangeInclusive<f32> = 1.0..=250.0;
/// The share of a new frame time taken into the estimate (one eighth: about the last eight frames).
const FRAME_TIME_WEIGHT: f32 = 0.125;
/// A frame time counts no further than this factor from the estimate. One 40 ms streaming hitch at a steady 26 ms
/// moves the estimate by under 1 ms (not the 1.75 ms an unclamped eighth would), so the generated frames that pace
/// off it keep their cadence; a lasting change of rate still moves it by up to about 3% a frame (settled in some thirty frames).
const FRAME_TIME_SPREAD: f32 = 1.25;

/// A smoothed frame time that a single long or short frame cannot throw off, for a generator that paces its frames
/// off the title's rate (XeSS FG's `frameRenderTime`, [`crate::xefg`]).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FrameTime {
    last: Option<Instant>,
    /// 0: not known yet.
    smoothed_ms: f32,
}

impl FrameTime {
    /// A frame begins at `now` (once a frame, at the same point of each): the smoothed time of the frames before it
    /// in milliseconds, within [`FRAME_TIME_MS`], or 0 while not known (the first frame, the first after a gap).
    pub(crate) fn tick(&mut self, now: Instant) -> f32 {
        let Some(last) = self.last.replace(now) else {
            return 0.0;
        };
        let ms = now.saturating_duration_since(last).as_secs_f32() * 1000.0;
        if ms > *FRAME_TIME_MS.end() {
            self.smoothed_ms = 0.0;
            return 0.0;
        }
        let ms = ms.max(*FRAME_TIME_MS.start());
        self.smoothed_ms = if self.smoothed_ms == 0.0 { ms } else { smooth_frame_time(self.smoothed_ms, ms) };
        self.smoothed_ms
    }
}

/// `estimate` moved toward `sample`, the sample first held within [`FRAME_TIME_SPREAD`] of the estimate.
fn smooth_frame_time(estimate: f32, sample: f32) -> f32 {
    let held = sample.clamp(estimate / FRAME_TIME_SPREAD, estimate * FRAME_TIME_SPREAD);
    (estimate + FRAME_TIME_WEIGHT * (held - estimate)).clamp(*FRAME_TIME_MS.start(), *FRAME_TIME_MS.end())
}

const MIN_SHOWN_MILLIHZ: u32 = 10_000;
const MAX_SHOWN_MILLIHZ: u32 = 1_000_000;
const MAX_MULTIPLIER: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapRequest {
    Off,
    Auto,
    ShownMilliHz(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refresh {
    pub num: u32,
    pub den: u32,
}

impl Refresh {
    pub const fn hz(hz: u32) -> Self {
        Self { num: hz, den: 1 }
    }

    fn valid(self) -> bool {
        self.num != 0 && self.den != 0 && self.num > self.den
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapPolicy {
    pub min_base_millihz: u32,
    pub max_base_millihz: u32,
}

impl Default for CapPolicy {
    fn default() -> Self {
        Self {
            min_base_millihz: 1_000,
            max_base_millihz: MAX_SHOWN_MILLIHZ,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub multiplier: u32,
    pub base_millihz: u64,
    pub shown_millihz: u64,
    pub interval_us: u32,
    pub fallback_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unresolved {
    Off,
    NoRefresh,
    BadMultiplier,
    BaseOutOfRange,
}

impl Unresolved {
    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::NoRefresh => "no_refresh",
            Self::BadMultiplier => "bad_multiplier",
            Self::BaseOutOfRange => "base_out_of_range",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Off,
    Title,
    Reflex,
    FallbackClock,
}

impl Owner {
    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Title => "title",
            Self::Reflex => "reflex",
            Self::FallbackClock => "clock",
        }
    }
}

pub fn parse_request(raw: Option<&str>) -> Result<CapRequest, String> {
    let Some(text) = raw.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(CapRequest::Off);
    };
    if text.eq_ignore_ascii_case("off") {
        return Ok(CapRequest::Off);
    }
    if text.eq_ignore_ascii_case("auto") {
        return Ok(CapRequest::Auto);
    }
    let invalid = || {
        format!(
            "{ENV}={text:?} is not off, auto or a shown frame rate of 10 to 1000 with up to three decimals"
        )
    };
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    if whole.is_empty()
        || whole.len() > 4
        || fraction.len() > 3
        || !whole.bytes().all(|b| b.is_ascii_digit())
        || !fraction.bytes().all(|b| b.is_ascii_digit())
        || (text.contains('.') && fraction.is_empty())
    {
        return Err(invalid());
    }
    let whole: u32 = whole.parse().map_err(|_| invalid())?;
    let mut milli = 0u32;
    for (place, digit) in fraction.bytes().enumerate() {
        milli += u32::from(digit - b'0') * 10u32.pow(2 - place as u32);
    }
    let shown = whole
        .checked_mul(1000)
        .and_then(|w| w.checked_add(milli))
        .ok_or_else(invalid)?;
    if (MIN_SHOWN_MILLIHZ..=MAX_SHOWN_MILLIHZ).contains(&shown) {
        Ok(CapRequest::ShownMilliHz(shown))
    } else {
        Err(invalid())
    }
}

fn ceil_div(num: u128, den: u128) -> Option<u128> {
    if den == 0 {
        return None;
    }
    num.checked_add(den - 1).map(|n| n / den)
}

pub fn resolve_cap(
    request: CapRequest,
    display: Option<Refresh>,
    multiplier: u32,
    policy: CapPolicy,
) -> Result<Resolved, Unresolved> {
    if !(1..=MAX_MULTIPLIER).contains(&multiplier) {
        return Err(Unresolved::BadMultiplier);
    }
    let m = u128::from(multiplier);
    let (base_num, base_den) = match request {
        CapRequest::Off => return Err(Unresolved::Off),
        CapRequest::Auto => {
            let r = display.filter(|r| r.valid()).ok_or(Unresolved::NoRefresh)?;
            let (num, den) = (u128::from(r.num), u128::from(r.den));
            let eff_num = (3600 * num * den)
                .checked_sub(num * num)
                .ok_or(Unresolved::BaseOutOfRange)?;
            let eff_den = 3600 * den * den;
            // Floor (R - R²/3600) / multiplier only once, at the base FPS.
            (eff_num / (eff_den * m), 1u128)
        }
        CapRequest::ShownMilliHz(shown) => (u128::from(shown), m * 1000),
    };
    let base_millihz = (base_num * 1000) / base_den;
    if base_millihz < u128::from(policy.min_base_millihz)
        || base_millihz > u128::from(policy.max_base_millihz)
    {
        return Err(Unresolved::BaseOutOfRange);
    }
    let interval_us = ceil_div(1_000_000 * base_den, base_num).ok_or(Unresolved::BaseOutOfRange)?;
    let fallback_ns =
        ceil_div(1_000_000_000 * base_den, base_num).ok_or(Unresolved::BaseOutOfRange)?;
    Ok(Resolved {
        multiplier,
        base_millihz: base_millihz as u64,
        shown_millihz: (base_num * 1000 * m / base_den) as u64,
        interval_us: u32::try_from(interval_us).map_err(|_| Unresolved::BaseOutOfRange)?,
        fallback_ns: u64::try_from(fallback_ns).map_err(|_| Unresolved::BaseOutOfRange)?,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnerInputs {
    pub resolved: bool,
    pub vendor_pacer: bool,
    pub dynamic_target: bool,
    pub reflex_can_limit: bool,
    pub title_interval_ns: u64,
    pub cap_interval_ns: u64,
}

pub const UNLIMITED_TITLE_NS: u64 = 1_000_000;

pub fn choose_owner(i: OwnerInputs) -> Owner {
    if !i.resolved || i.vendor_pacer || i.dynamic_target {
        Owner::Off
    } else if i.title_interval_ns >= i.cap_interval_ns {
        Owner::Title
    } else if i.reflex_can_limit && i.title_interval_ns <= UNLIMITED_TITLE_NS {
        Owner::Reflex
    } else {
        Owner::FallbackClock
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapPlan {
    pub epoch: u64,
    pub requested_m: u32,
    pub effective_m: u32,
    pub refresh: Option<Refresh>,
    pub resolved: Result<Resolved, Unresolved>,
    pub owner: Owner,
}

impl CapPlan {
    pub fn reflex_interval_us(&self) -> u32 {
        match (self.owner, self.resolved) {
            (Owner::Reflex, Ok(r)) => r.interval_us,
            _ => 0,
        }
    }

    pub fn clock_override(&self) -> Option<Duration> {
        match (self.owner, self.resolved) {
            (Owner::FallbackClock, Ok(r)) => Some(Duration::from_nanos(r.fallback_ns)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Observed {
    pub refresh: Option<Refresh>,
    pub requested_generated: u32,
    pub confirmed_generated: u32,
    pub vendor_pacer: bool,
    pub dynamic_target: bool,
    pub reflex_can_limit: bool,
    pub title_interval_ns: u64,
}

pub fn policy_generated(
    request: CapRequest,
    refresh: Option<Refresh>,
    asked: u32,
    min_base_fps: u32,
) -> u32 {
    if min_base_fps == 0 || asked == 0 {
        return asked;
    }
    let Ok(single) = resolve_cap(request, refresh, 1, CapPolicy::default()) else {
        return asked;
    };
    // The floor is in whole FPS. For Auto, floor(x / m) >= floor_fps
    // iff floor(x) >= m * floor_fps. Manual caps obey the same inequality
    // in millihertz. A larger multiplier can only lower the validated base.
    let floor = u64::from(min_base_fps) * 1000;
    let max_m = (single.base_millihz / floor).min(u64::from(MAX_MULTIPLIER));
    asked.min(max_m.saturating_sub(1) as u32)
}

pub fn plan(request: CapRequest, seen: Observed, epoch: u64, policy: CapPolicy) -> CapPlan {
    let requested_m = seen.requested_generated.saturating_add(1);
    let effective_m = seen
        .requested_generated
        .max(seen.confirmed_generated)
        .saturating_add(1);
    let resolved = resolve_cap(request, seen.refresh, effective_m, policy);
    let owner = choose_owner(OwnerInputs {
        resolved: resolved.is_ok(),
        vendor_pacer: seen.vendor_pacer,
        dynamic_target: seen.dynamic_target,
        reflex_can_limit: seen.reflex_can_limit,
        title_interval_ns: seen.title_interval_ns,
        cap_interval_ns: resolved.map_or(0, |r| r.fallback_ns),
    });
    CapPlan {
        epoch,
        requested_m,
        effective_m,
        refresh: seen.refresh,
        resolved,
        owner,
    }
}

fn millihz_text(millihz: u64) -> String {
    if millihz.is_multiple_of(1000) {
        format!("{}", millihz / 1000)
    } else {
        let text = format!("{}.{:03}", millihz / 1000, millihz % 1000);
        text.trim_end_matches('0').to_owned()
    }
}

fn refresh_text(refresh: Option<Refresh>, exact: bool) -> String {
    match refresh {
        None => "unknown".to_owned(),
        Some(r) if exact => format!("{}/{}", r.num, r.den),
        Some(r) => format!("~{}/{}", r.num, r.den),
    }
}

fn request_text(request: CapRequest) -> String {
    match request {
        CapRequest::Off => "off".to_owned(),
        CapRequest::Auto => "auto".to_owned(),
        CapRequest::ShownMilliHz(m) => millihz_text(u64::from(m)),
    }
}

pub fn plan_line(
    kind: &str,
    request: CapRequest,
    generator: &str,
    backend: &str,
    p: &CapPlan,
) -> String {
    plan_line_from(kind, request, (generator, backend), p, true)
}

fn plan_line_from(
    kind: &str,
    request: CapRequest,
    (generator, backend): (&str, &str),
    p: &CapPlan,
    exact: bool,
) -> String {
    let (base, shown, interval, reason) = match p.resolved {
        Ok(r) => (
            millihz_text(r.base_millihz),
            millihz_text(r.shown_millihz),
            r.interval_us,
            "ok",
        ),
        Err(why) => ("none".to_owned(), "none".to_owned(), 0, why.as_str()),
    };
    format!(
        "{kind} R={} generator={generator} backend={backend} cap={} requested={}x effective={}x n={} base_cap={base} shown_cap={shown} interval_us={interval} limiter={} reason={reason} epoch={}",
        refresh_text(p.refresh, exact),
        request_text(request),
        p.requested_m,
        p.effective_m,
        p.effective_m - 1,
        p.owner.as_str(),
        p.epoch,
    )
}

static REQUEST: OnceLock<CapRequest> = OnceLock::new();

#[inline(never)]
pub fn request() -> CapRequest {
    #[cfg(test)]
    if let Some(forced) = *testing::REQUEST
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
    {
        return forced;
    }
    *REQUEST.get_or_init(|| match parse_request(std::env::var(ENV).ok().as_deref()) {
        Ok(request) => request,
        Err(why) => {
            tracing::warn!("frame cap: {why}; the cap stays off");
            CapRequest::Off
        }
    })
}

pub fn active() -> bool {
    request() != CapRequest::Off
}

static REFRESH: AtomicU64 = AtomicU64::new(0);
const ESTIMATED: u64 = 1 << 63;

fn pack_refresh(r: Option<Refresh>) -> u64 {
    r.filter(|r| r.valid())
        .map_or(0, |r| u64::from(r.num) << 32 | u64::from(r.den))
}

fn unpack_refresh(v: u64) -> Option<Refresh> {
    let v = v & !ESTIMATED;
    (v != 0).then_some(Refresh {
        num: (v >> 32) as u32,
        den: v as u32,
    })
}

pub(crate) fn observe_refresh(r: Option<Refresh>, exact: bool) {
    let packed = pack_refresh(r);
    REFRESH.store(
        if packed != 0 && !exact {
            packed | ESTIMATED
        } else {
            packed
        },
        Relaxed,
    );
}

pub(crate) fn refresh() -> Option<Refresh> {
    unpack_refresh(REFRESH.load(Relaxed))
}

pub(crate) fn refresh_exact() -> bool {
    REFRESH.load(Relaxed) & ESTIMATED == 0
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FgCounts {
    pub requested: u32,
    pub accepted: u32,
    pub dynamic: bool,
}

impl FgCounts {
    const fn pack(self) -> u64 {
        (self.requested as u64 & 0xFF)
            | (self.accepted as u64 & 0xFF) << 8
            | (self.dynamic as u64) << 16
    }

    const fn unpack(v: u64) -> Self {
        Self {
            requested: (v & 0xFF) as u32,
            accepted: (v >> 8 & 0xFF) as u32,
            dynamic: v >> 16 & 1 != 0,
        }
    }
}

static FG: AtomicU64 = AtomicU64::new(0);

fn note_fg(change: impl Fn(FgCounts) -> FgCounts) {
    if active() {
        let _ = FG.fetch_update(Relaxed, Relaxed, |v| {
            let next = change(FgCounts::unpack(v)).pack();
            (next != v).then_some(next)
        });
    }
}

pub(crate) fn note_requested(requested: u32) {
    note_fg(|c| FgCounts { requested, ..c });
}

pub(crate) fn note_accepted(accepted: u32, dynamic: bool) {
    note_fg(|c| FgCounts {
        accepted,
        dynamic,
        ..c
    });
}

pub(crate) fn note_off() {
    note_fg(|_| FgCounts {
        requested: 0,
        accepted: 0,
        dynamic: false,
    });
}

pub(crate) fn fg() -> FgCounts {
    FgCounts::unpack(FG.load(Relaxed))
}

pub(crate) const ARMED_ANY: u32 = u32::MAX;
const HOLD_REPORT_PRESENTS: u32 = 4;
static ARMED: AtomicU32 = AtomicU32::new(0);
static HELD: AtomicU32 = AtomicU32::new(0);
static HELD_RECENT: Mutex<transitions::Recent> = Mutex::new(transitions::Recent::new());

pub(crate) fn armed_generated(p: &CapPlan, enforced_ns: u64) -> u32 {
    match (p.owner, p.resolved) {
        (Owner::Off, _) | (_, Err(_)) => ARMED_ANY,
        (_, Ok(r)) if enforced_ns >= r.fallback_ns => r.multiplier - 1,
        _ => 0,
    }
}

pub(crate) fn arm(generated: u32) {
    ARMED.store(generated, Relaxed);
}

pub(crate) fn gate_upshift(accepted: u32, wanted: u32) -> u32 {
    if wanted <= accepted || !active() || ARMED.load(Relaxed) >= wanted {
        HELD.store(0, Relaxed);
        return wanted;
    }
    if HELD.fetch_add(1, Relaxed) == HOLD_REPORT_PRESENTS - 1 {
        report_held(accepted, wanted);
    }
    accepted
}

fn report_held(accepted: u32, wanted: u32) {
    let narrow = |n: u32| u8::try_from(n).unwrap_or(u8::MAX);
    let frame = crate::reflex::presenting_frame();
    let record = transitions::Record {
        cause: transitions::Cause::Held,
        ok: false,
        prior: narrow(accepted),
        attempted: narrow(wanted),
        accepted: narrow(accepted),
        prior_streak: 0,
        new_streak: 0,
        grace: 0,
        frame,
        code: 0,
        status: 0,
    };
    if let Ok(mut recent) = HELD_RECENT.try_lock() {
        transitions::RING.push(&record, &mut recent, frame);
    }
}

static EPOCH: AtomicU64 = AtomicU64::new(0);

type Names = (&'static str, &'static str);

struct Last {
    request: CapRequest,
    seen: Observed,
    names: Names,
    plan: CapPlan,
}

static LAST: Mutex<Option<Last>> = Mutex::new(None);
static LAST_REFLEX_CAP_FPS: AtomicU16 = AtomicU16::new(0);

pub(crate) fn last_reflex_cap_fps() -> u16 {
    LAST_REFLEX_CAP_FPS.load(Relaxed)
}

pub(crate) fn refresh_plan(request: CapRequest, seen: Observed, names: Names) -> (CapPlan, bool) {
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(l) = last.as_ref()
        && l.request == request
        && l.seen == seen
        && l.names == names
    {
        return (l.plan, false);
    }
    let previous = last.as_ref().map(|l| (l.plan, l.names));
    let mut next = plan(request, seen, EPOCH.load(Relaxed), CapPolicy::default());
    let changed = previous.is_none_or(|(p, n)| {
        (p.resolved, p.owner, p.effective_m, n)
            != (next.resolved, next.owner, next.effective_m, names)
    });
    if changed {
        next.epoch = EPOCH.fetch_add(1, Relaxed) + 1;
    } else if let Some((p, _)) = previous {
        next.epoch = p.epoch;
    }
    let cap = match (next.owner, next.resolved) {
        (Owner::Reflex, Ok(r)) => ((r.shown_millihz + 500) / 1000) as u16,
        _ => 0,
    };
    LAST_REFLEX_CAP_FPS.store(cap, Relaxed);
    *last = Some(Last {
        request,
        seen,
        names,
        plan: next,
    });
    (next, changed)
}

static BOOT_SAID: AtomicBool = AtomicBool::new(false);

pub(crate) fn say_plan(request: CapRequest, names: Names, p: &CapPlan) {
    let kind = if BOOT_SAID.swap(true, Relaxed) {
        "fg_cap"
    } else {
        "fg_boot"
    };
    tracing::info!(
        "{}",
        plan_line_from(kind, request, names, p, refresh_exact())
    );
}

pub(crate) fn boot_said() -> bool {
    BOOT_SAID.load(Relaxed)
}

/// Evaluates `LARP_FRAME_CAP` against the current exact/estimated display
/// refresh rate and updates Reflex's frame limit when Reflex owns pacing.
/// Zero-cost no-op when `LARP_FRAME_CAP` is off.
pub(crate) fn update_frame_cap(generated_each: u32, vendor_pacer: bool, title_interval_ns: u64) {
    let req = request();
    if req == CapRequest::Off {
        return;
    }
    let names = ("larp", "reflex");
    let seen = Observed {
        refresh: refresh(),
        requested_generated: generated_each,
        confirmed_generated: generated_each,
        vendor_pacer,
        dynamic_target: false,
        reflex_can_limit: true,
        title_interval_ns,
    };
    let (plan, changed) = refresh_plan(req, seen, names);
    if changed {
        say_plan(req, names, &plan);
        if let (Owner::Reflex, Ok(r)) = (plan.owner, plan.resolved) {
            crate::reflex::frame_limit(Duration::from_micros(u64::from(r.interval_us)));
        }
    }
}

/// Display refresh rate detection for `LARP_FRAME_CAP` and whole-refresh VSync.
/// Adapted from larp-more-better v0.8.0 (GPL-3.0-or-later).
pub(crate) mod outputrate {
    use super::Refresh;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use std::sync::{Mutex, PoisonError};

    static WINDOW: AtomicUsize = AtomicUsize::new(0);

    #[inline(never)]
    pub(crate) fn note_window(hwnd: usize) {
        if super::active() {
            WINDOW.store(hwnd, Relaxed);
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Reading {
        Exact(Refresh),
        Estimated(Refresh),
        Failed,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Step {
        Keep,
        Publish(Refresh, bool),
        Clear,
    }

    const FIRST_RETRY_TICKS: u64 = 30;
    const MOST_RETRY_TICKS: u64 = 1800;

    #[derive(Debug, Default)]
    struct Tracker {
        output: Option<(usize, u64)>,
        settled: bool,
        tick: u64,
        retry_at: u64,
        backoff: u64,
        stale: bool,
    }

    impl Tracker {
        const fn new() -> Self {
            Self { output: None, settled: false, tick: 0, retry_at: 0, backoff: 0, stale: false }
        }

        fn on_tick(&mut self, output: (usize, u64), resolve: &mut dyn FnMut(usize) -> Reading) -> Step {
            self.tick += 1;
            if output.0 == 0 {
                return Step::Keep;
            }
            if self.output != Some(output) {
                self.output = Some(output);
                self.settled = false;
                self.backoff = 0;
                self.retry_at = 0;
                self.stale = true;
            }
            if self.settled || self.tick < self.retry_at {
                return Step::Keep;
            }
            let reading = resolve(output.0);
            self.settled = matches!(reading, Reading::Exact(_));
            if !self.settled {
                self.backoff = (self.backoff * 2).clamp(FIRST_RETRY_TICKS, MOST_RETRY_TICKS);
                self.retry_at = self.tick + self.backoff;
            }
            let stale = std::mem::replace(&mut self.stale, false);
            match reading {
                Reading::Exact(r) => Step::Publish(r, true),
                Reading::Estimated(r) => Step::Publish(r, false),
                Reading::Failed if stale => Step::Clear,
                Reading::Failed => Step::Keep,
            }
        }
    }

    static TRACKER: Mutex<Tracker> = Mutex::new(Tracker::new());

    pub(crate) fn on_tick() {
        if !super::active() {
            return;
        }
        let output = (WINDOW.load(Relaxed), crate::host::display_revision());
        let mut tracker = TRACKER.lock().unwrap_or_else(PoisonError::into_inner);
        step(&mut tracker, output, &mut resolve);
    }

    fn step(tracker: &mut Tracker, output: (usize, u64), resolve: &mut dyn FnMut(usize) -> Reading) {
        let before = super::refresh().zip(Some(super::refresh_exact()));
        match tracker.on_tick(output, resolve) {
            Step::Publish(refresh, exact) if before != Some((refresh, exact)) => {
                super::observe_refresh(Some(refresh), exact);
                tracing::info!(
                    num = refresh.num,
                    den = refresh.den,
                    source = if exact { "display_config" } else { "display_settings_estimate" },
                    "fg_cap: output refresh"
                );
            }
            Step::Clear if before.is_some() => {
                super::observe_refresh(None, true);
                tracing::warn!("fg_cap: the output changed and its refresh could not be read; the cap waits for a reading");
            }
            _ => {}
        }
    }

    pub(crate) fn exact_refresh(hwnd: usize) -> Option<Refresh> {
        static READ: Mutex<Option<((usize, u64), Option<Refresh>)>> = Mutex::new(None);
        let output = (hwnd, crate::host::display_revision());
        let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
        match *read {
            Some((seen, refresh)) if seen == output => refresh,
            _ => {
                let refresh = monitor_device(hwnd).and_then(|device| display_config_refresh(&device));
                *read = Some((output, refresh));
                refresh
            }
        }
    }

    fn resolve(hwnd: usize) -> Reading {
        let Some(device) = monitor_device(hwnd) else { return Reading::Failed };
        if let Some(r) = display_config_refresh(&device) {
            return Reading::Exact(r);
        }
        display_settings_refresh(&device).map_or(Reading::Failed, Reading::Estimated)
    }

    fn monitor_device(hwnd: usize) -> Option<[u16; 32]> {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::Graphics::Gdi::{
            GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MONITORINFOEXW, MonitorFromWindow,
        };
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
        // SAFETY: plain GDI monitor query; `info.monitorInfo.cbSize` is set.
        let known = unsafe {
            GetMonitorInfoW(
                MonitorFromWindow(HWND(hwnd as *mut _), MONITOR_DEFAULTTONEAREST),
                std::ptr::from_mut(&mut info).cast::<MONITORINFO>(),
            )
        };
        known.as_bool().then_some(info.szDevice)
    }

    fn same_device(a: &[u16; 32], b: &[u16; 32]) -> bool {
        let end = |n: &[u16; 32]| n.iter().position(|&c| c == 0).unwrap_or(n.len());
        let (a, b) = (&a[..end(a)], &b[..end(b)]);
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| {
                char::from_u32(u32::from(*x)).map(|c| c.to_ascii_lowercase())
                    == char::from_u32(u32::from(*y)).map(|c| c.to_ascii_lowercase())
            })
    }

    const QDC_ONLY_ACTIVE_PATHS: u32 = 2;
    const DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME: i32 = 1;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigRational {
        numerator: u32,
        denominator: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigPathSourceInfo {
        adapter_id: [u32; 2],
        id: u32,
        mode_info_idx: u32,
        status_flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigPathTargetInfo {
        adapter_id: [u32; 2],
        id: u32,
        mode_info_idx: u32,
        output_technology: i32,
        rotation: i32,
        scaling: i32,
        refresh_rate: DisplayConfigRational,
        scan_line_ordering: i32,
        target_available: i32,
        status_flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigPathInfo {
        source_info: DisplayConfigPathSourceInfo,
        target_info: DisplayConfigPathTargetInfo,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigModeInfo {
        info_type: i32,
        id: u32,
        adapter_id: [u32; 2],
        payload: [u64; 6],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigDeviceInfoHeader {
        kind: i32,
        size: u32,
        adapter_id: [u32; 2],
        id: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DisplayConfigSourceDeviceName {
        header: DisplayConfigDeviceInfoHeader,
        view_gdi_device_name: [u16; 32],
    }

    impl Default for DisplayConfigSourceDeviceName {
        fn default() -> Self {
            Self {
                header: DisplayConfigDeviceInfoHeader::default(),
                view_gdi_device_name: [0; 32],
            }
        }
    }

    // Exact Win32 ABI sizes verified against windows-0.61.3 Win32::Devices::Display.
    const _: () = {
        assert!(size_of::<DisplayConfigPathInfo>() == 72);
        assert!(size_of::<DisplayConfigModeInfo>() == 64);
        assert!(size_of::<DisplayConfigDeviceInfoHeader>() == 20);
        assert!(size_of::<DisplayConfigSourceDeviceName>() == 84);
    };

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetDisplayConfigBufferSizes(
            flags: u32,
            num_path_array_elements: *mut u32,
            num_mode_info_array_elements: *mut u32,
        ) -> i32;
        fn QueryDisplayConfig(
            flags: u32,
            num_path_array_elements: *mut u32,
            path_array: *mut DisplayConfigPathInfo,
            num_mode_info_array_elements: *mut u32,
            mode_info_array: *mut DisplayConfigModeInfo,
            current_topology_id: *mut i32,
        ) -> i32;
        fn DisplayConfigGetDeviceInfo(request_packet: *mut DisplayConfigDeviceInfoHeader) -> i32;
    }

    fn display_config_refresh(device: &[u16; 32]) -> Option<Refresh> {
        let (mut paths_len, mut modes_len) = (0u32, 0u32);
        // SAFETY: standard two-call user32 QueryDisplayConfig sequence using
        // ABI-verified repr(C) structs matching Win32::Devices::Display.
        unsafe {
            if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut paths_len, &mut modes_len) != 0 {
                return None;
            }
            let mut paths = vec![DisplayConfigPathInfo::default(); paths_len as usize];
            let mut modes = vec![DisplayConfigModeInfo::default(); modes_len as usize];
            if QueryDisplayConfig(
                QDC_ONLY_ACTIVE_PATHS,
                &mut paths_len,
                paths.as_mut_ptr(),
                &mut modes_len,
                modes.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != 0
            {
                return None;
            }
            paths.truncate(paths_len as usize);
            paths.iter().find_map(|path| {
                let mut name = DisplayConfigSourceDeviceName {
                    header: DisplayConfigDeviceInfoHeader {
                        kind: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                        size: size_of::<DisplayConfigSourceDeviceName>() as u32,
                        adapter_id: path.source_info.adapter_id,
                        id: path.source_info.id,
                    },
                    ..Default::default()
                };
                if DisplayConfigGetDeviceInfo((&raw mut name).cast()) != 0
                    || !same_device(&name.view_gdi_device_name, device)
                {
                    return None;
                }
                let rate = path.target_info.refresh_rate;
                rational(rate.numerator, rate.denominator)
            })
        }
    }

    fn display_settings_refresh(device: &[u16; 32]) -> Option<Refresh> {
        use windows::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
        use windows::core::PCWSTR;
        let mut mode = DEVMODEW { dmSize: size_of::<DEVMODEW>() as u16, ..Default::default() };
        // SAFETY: `device` is null-terminated by `GetMonitorInfoW`.
        let read = unsafe { EnumDisplaySettingsW(PCWSTR(device.as_ptr()), ENUM_CURRENT_SETTINGS, &mut mode) };
        (read.as_bool() && mode.dmDisplayFrequency > 1).then(|| Refresh::hz(mode.dmDisplayFrequency))
    }

    fn rational(num: u32, den: u32) -> Option<Refresh> {
        (num != 0 && den != 0 && num / den > 1).then_some(Refresh { num, den })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn script(readings: Vec<Reading>) -> (impl FnMut(usize) -> Reading, std::rc::Rc<std::cell::Cell<usize>>) {
            let calls = std::rc::Rc::new(std::cell::Cell::new(0));
            let seen = calls.clone();
            (
                move |_| {
                    let i = seen.get();
                    seen.set(i + 1);
                    readings.get(i).copied().unwrap_or(Reading::Failed)
                },
                calls,
            )
        }

        const NTSC: Refresh = Refresh { num: 144_000, den: 1001 };

        #[test]
        fn an_exact_rate_is_read_once_per_window_and_display_change() {
            let (mut resolve, calls) = script(vec![Reading::Exact(NTSC), Reading::Exact(Refresh::hz(120))]);
            let mut t = Tracker::new();
            assert_eq!(t.on_tick((0, 0), &mut resolve), Step::Keep);
            assert_eq!(t.on_tick((7, 0), &mut resolve), Step::Publish(NTSC, true));
            for _ in 0..500 {
                assert_eq!(t.on_tick((7, 0), &mut resolve), Step::Keep);
            }
            assert_eq!(calls.get(), 1);
            assert_eq!(t.on_tick((7, 1), &mut resolve), Step::Publish(Refresh::hz(120), true));
            assert_eq!(calls.get(), 2);
        }

        #[test]
        fn a_transient_failure_is_retried_and_an_estimate_is_labeled_until_the_exact_rate_arrives() {
            let (mut resolve, calls) =
                script(vec![Reading::Failed, Reading::Estimated(Refresh::hz(144)), Reading::Exact(NTSC)]);
            let mut t = Tracker::new();
            assert_eq!(t.on_tick((7, 0), &mut resolve), Step::Clear);
            let mut got = Vec::new();
            for _ in 0..(FIRST_RETRY_TICKS * 4) {
                match t.on_tick((7, 0), &mut resolve) {
                    Step::Keep => {}
                    step => got.push(step),
                }
            }
            assert_eq!(got, [Step::Publish(Refresh::hz(144), false), Step::Publish(NTSC, true)]);
            assert_eq!(calls.get(), 3);
        }

        #[test]
        fn a_changed_output_that_cannot_be_read_clears_the_published_rate_until_a_reading_returns() {
            let _one = super::super::testing::TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
            super::super::testing::reset();
            let (mut resolve, calls) = script(vec![
                Reading::Exact(Refresh::hz(240)),
                Reading::Failed,
                Reading::Failed,
                Reading::Exact(Refresh::hz(60)),
            ]);
            let mut t = Tracker::new();
            step(&mut t, (7, 0), &mut resolve);
            assert_eq!((super::super::refresh(), super::super::refresh_exact()), (Some(Refresh::hz(240)), true));
            step(&mut t, (7, 1), &mut resolve);
            assert_eq!(super::super::refresh(), None);
            let mut seen = Vec::new();
            for _ in 0..(FIRST_RETRY_TICKS * 3) {
                step(&mut t, (7, 1), &mut resolve);
                seen.push(super::super::refresh());
            }
            assert_eq!(calls.get(), 4);
            assert!(seen.iter().take_while(|r| r.is_none()).count() >= usize::try_from(FIRST_RETRY_TICKS).unwrap());
            assert_eq!(seen.last().copied().flatten(), Some(Refresh::hz(60)));
            assert!(super::super::refresh_exact());
            super::super::testing::reset();
        }

        #[test]
        fn retries_back_off_but_never_stop() {
            let (mut resolve, calls) = script(Vec::new());
            let mut t = Tracker::new();
            for _ in 0..(MOST_RETRY_TICKS * 4) {
                t.on_tick((7, 0), &mut resolve);
            }
            let early = calls.get();
            assert!(early > 3 && early < 16, "{early} reads");
            for _ in 0..(MOST_RETRY_TICKS * 4) {
                t.on_tick((7, 0), &mut resolve);
            }
            assert_eq!(calls.get(), early + 4);
        }

        #[test]
        fn device_names_match_without_case_and_rates_need_a_real_ratio() {
            let mut a = [0u16; 32];
            let mut b = [0u16; 32];
            for (i, c) in r"\\.\DISPLAY1".encode_utf16().enumerate() {
                a[i] = c;
            }
            for (i, c) in r"\\.\display1".encode_utf16().enumerate() {
                b[i] = c;
            }
            assert!(same_device(&a, &b));
            b[11] = u16::from(b'2');
            assert!(!same_device(&a, &b));
            assert_eq!(rational(144_000, 1001), Some(NTSC));
            assert_eq!(rational(0, 1), None);
            assert_eq!(rational(60, 0), None);
            assert_eq!(rational(1, 1), None);
        }
    }
}

pub(crate) mod transitions {
    use std::sync::atomic::{
        AtomicU64,
        Ordering::{Acquire, Relaxed, Release},
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub(crate) enum Cause {
        Enabled = 0,
        Toggle = 1,
        TagGap = 2,
        ApiRejected = 3,
        Reset = 4,
        Readback = 5,
        Multiplier = 6,
        Held = 7,
    }

    impl Cause {
        #[cfg(test)]
        pub(crate) const ALL_FOR_TESTS: [Self; 8] = Self::ALL;
        const ALL: [Self; 8] = [
            Self::Enabled,
            Self::Toggle,
            Self::TagGap,
            Self::ApiRejected,
            Self::Reset,
            Self::Readback,
            Self::Multiplier,
            Self::Held,
        ];

        fn as_str(self) -> &'static str {
            match self {
                Self::Enabled => "enabled",
                Self::Toggle => "toggle",
                Self::TagGap => "tag_gap",
                Self::ApiRejected => "api_rejected",
                Self::Reset => "reset",
                Self::Readback => "readback",
                Self::Multiplier => "multiplier",
                Self::Held => "upshift_held",
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Record {
        pub cause: Cause,
        pub ok: bool,
        pub prior: u8,
        pub attempted: u8,
        pub accepted: u8,
        pub prior_streak: u8,
        pub new_streak: u8,
        pub grace: u8,
        pub frame: u64,
        pub code: i32,
        pub status: u32,
    }

    impl Record {
        pub(crate) fn signature(&self) -> u64 {
            self.pack()[2] & 0xFFFF_FFFF
        }

        fn pack(&self) -> [u64; 3] {
            [
                self.frame,
                u64::from(self.code as u32) | u64::from(self.status) << 32,
                self.cause as u64
                    | u64::from(self.ok) << 7
                    | u64::from(self.prior) << 8
                    | u64::from(self.attempted) << 16
                    | u64::from(self.accepted) << 24
                    | u64::from(self.prior_streak) << 32
                    | u64::from(self.new_streak) << 40,
            ]
        }

        fn unpack(w: [u64; 3], grace: u8) -> Self {
            Self {
                cause: Cause::ALL[(w[2] & 0x7F) as usize % Cause::ALL.len()],
                ok: w[2] >> 7 & 1 != 0,
                prior: (w[2] >> 8) as u8,
                attempted: (w[2] >> 16) as u8,
                accepted: (w[2] >> 24) as u8,
                prior_streak: (w[2] >> 32) as u8,
                new_streak: (w[2] >> 40) as u8,
                grace,
                frame: w[0],
                code: w[1] as u32 as i32,
                status: (w[1] >> 32) as u32,
            }
        }
    }

    fn multiplier(generated: u8) -> String {
        if generated == 0 {
            "off".to_owned()
        } else {
            format!("{}x", u32::from(generated) + 1)
        }
    }

    pub(crate) fn line(r: &Record, repeats: u64) -> String {
        format!(
            "{} reason={} prior={} attempted={} accepted={} untagged_streak={}->{} grace={} frame={} code={} status={:#x} repeats={repeats}",
            if r.ok {
                "fg_transition"
            } else {
                "fg_transition_failed"
            },
            r.cause.as_str(),
            multiplier(r.prior),
            multiplier(r.attempted),
            multiplier(r.accepted),
            r.prior_streak,
            r.new_streak,
            r.grace,
            r.frame,
            r.code,
            r.status,
        )
    }

    const SLOTS: usize = 16;
    const WINDOW: u64 = 240;

    pub(crate) struct Ring {
        slots: [[AtomicU64; 4]; SLOTS],
        head: AtomicU64,
        tail: AtomicU64,
        dropped: AtomicU64,
        coalesced: AtomicU64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Recent {
        signatures: [u64; 2],
        at: u64,
        seen: bool,
    }

    impl Recent {
        pub(crate) const fn new() -> Self {
            Self {
                signatures: [0; 2],
                at: 0,
                seen: false,
            }
        }
    }

    impl Ring {
        pub(crate) const fn new() -> Self {
            Self {
                slots: [const { [const { AtomicU64::new(0) }; 4] }; SLOTS],
                head: AtomicU64::new(0),
                tail: AtomicU64::new(0),
                dropped: AtomicU64::new(0),
                coalesced: AtomicU64::new(0),
            }
        }

        pub(crate) fn push(&self, r: &Record, recent: &mut Recent, presents: u64) -> bool {
            let signature = r.signature();
            if recent.seen
                && presents.saturating_sub(recent.at) < WINDOW
                && recent.signatures.contains(&signature)
            {
                self.coalesced.fetch_add(1, Relaxed);
                return false;
            }
            *recent = Recent {
                signatures: [recent.signatures[1], signature],
                at: presents,
                seen: true,
            };
            let head = self.head.load(Relaxed);
            if head - self.tail.load(Acquire) >= SLOTS as u64 {
                self.dropped.fetch_add(1, Relaxed);
                return false;
            }
            let slot = &self.slots[(head % SLOTS as u64) as usize];
            let [a, b, c] = r.pack();
            slot[0].store(a, Relaxed);
            slot[1].store(b, Relaxed);
            slot[2].store(c, Relaxed);
            slot[3].store(
                u64::from(r.grace) | self.coalesced.swap(0, Relaxed) << 8,
                Relaxed,
            );
            self.head.store(head + 1, Release);
            true
        }

        pub(crate) fn drain(&self, mut each: impl FnMut(Record, u64)) -> u64 {
            let head = self.head.load(Acquire);
            let mut tail = self.tail.load(Relaxed);
            while tail < head {
                let slot = &self.slots[(tail % SLOTS as u64) as usize];
                let extra = slot[3].load(Relaxed);
                each(
                    Record::unpack(
                        [
                            slot[0].load(Relaxed),
                            slot[1].load(Relaxed),
                            slot[2].load(Relaxed),
                        ],
                        extra as u8,
                    ),
                    extra >> 8,
                );
                tail += 1;
            }
            self.tail.store(tail, Release);
            self.dropped.swap(0, Relaxed)
        }
    }

    pub(crate) static RING: Ring = Ring::new();

    pub(crate) fn say_queued() {
        let dropped = RING.drain(|r, repeats| tracing::info!("{}", line(&r, repeats)));
        if dropped != 0 {
            tracing::warn!(
                dropped,
                "fg_transition: records dropped while the queue was full"
            );
        }
    }
}

#[cfg(test)]
pub(crate) mod counting {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
    }

    fn count() {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
    }

    struct Counting;

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            count();
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            count();
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            count();
            unsafe { System.realloc(ptr, layout, size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;

    pub(crate) fn allocations<R>(f: impl FnOnce() -> R) -> (R, u64) {
        let before = ALLOCATIONS.with(Cell::get);
        let r = f();
        (r, ALLOCATIONS.with(Cell::get) - before)
    }
}

#[cfg(test)]
pub(crate) mod testing {
    pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    pub(crate) static REQUEST: std::sync::Mutex<Option<super::CapRequest>> =
        std::sync::Mutex::new(None);

    pub(crate) fn force(request: Option<super::CapRequest>) {
        *REQUEST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = request;
    }

    pub(crate) fn reset() {
        *super::LAST.lock().unwrap() = None;
        super::EPOCH.store(0, super::Relaxed);
        super::LAST_REFLEX_CAP_FPS.store(0, super::Relaxed);
        super::REFRESH.store(0, super::Relaxed);
        super::FG.store(0, super::Relaxed);
        super::ARMED.store(0, super::Relaxed);
        super::HELD.store(0, super::Relaxed);
        super::BOOT_SAID.store(false, super::Relaxed);
        *super::HELD_RECENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = super::transitions::Recent::new();
    }

    pub(crate) fn drain_records() -> Vec<super::transitions::Record> {
        let mut records = Vec::new();
        super::transitions::RING.drain(|r, _| records.push(r));
        records
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fg_wait_caps_the_tail_and_preserves_the_deadline() {
        let us = Duration::from_micros;
        for remaining in [0, 1, 499, 500, 501, 8_333, 50_000] {
            for requested in [0, 100, 500, 750, 3000, u64::MAX] {
                let (sleep, spin) = fg_wait_parts(us(remaining), us(requested));
                assert_eq!(sleep + spin, us(remaining));
                assert_eq!(spin, us(remaining.min(requested).min(500)));
            }
        }
    }

    #[test]
    fn dlss_2x_vendor_pacing_never_arms_a_second_limiter() {
        for reflex in [true, false] {
            for title_ns in [UNLIMITED_TITLE_NS, 16_666_667, 33_333_334] {
                let mut seen = seen(1, 1, reflex, title_ns);
                seen.vendor_pacer = true;
                let p = plan(CapRequest::Auto, seen, 1, CapPolicy::default());
                assert_eq!(p.resolved.unwrap().multiplier, 2);
                assert_eq!(p.owner, Owner::Off);
                assert_eq!((p.reflex_interval_us(), p.clock_override()), (0, None));
            }
        }
    }

    fn auto(hz: Refresh, m: u32) -> Resolved {
        resolve_cap(CapRequest::Auto, Some(hz), m, CapPolicy::default()).unwrap()
    }

    #[test]
    fn parse_accepts_off_auto_and_shown_decimals_and_rejects_the_rest() {
        assert_eq!(parse_request(None), Ok(CapRequest::Off));
        assert_eq!(parse_request(Some("")), Ok(CapRequest::Off));
        assert_eq!(parse_request(Some("  ")), Ok(CapRequest::Off));
        assert_eq!(parse_request(Some("OFF")), Ok(CapRequest::Off));
        assert_eq!(parse_request(Some(" Auto ")), Ok(CapRequest::Auto));
        assert_eq!(
            parse_request(Some("138")),
            Ok(CapRequest::ShownMilliHz(138_000))
        );
        assert_eq!(
            parse_request(Some("137.5")),
            Ok(CapRequest::ShownMilliHz(137_500))
        );
        assert_eq!(
            parse_request(Some("59.94")),
            Ok(CapRequest::ShownMilliHz(59_940))
        );
        assert_eq!(
            parse_request(Some("10")),
            Ok(CapRequest::ShownMilliHz(10_000))
        );
        assert_eq!(
            parse_request(Some("1000.000")),
            Ok(CapRequest::ShownMilliHz(1_000_000))
        );
        for bad in [
            "9.999", "1000.001", "0", "-60", "60.", ".5", "60.1234", "1e2", "60fps", "nan", "inf",
            "99999",
        ] {
            assert!(parse_request(Some(bad)).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn no_cap_means_no_override_even_with_refresh_and_generation() {
        let off = parse_request(None).unwrap();
        for n in 0..=5 {
            let p = plan(off, seen(n, n, true, 1_000_000), 0, CapPolicy::default());
            assert_eq!(p.owner, Owner::Off);
            assert_eq!(p.clock_override(), None);
            assert_eq!(p.reflex_interval_us(), 0);
            assert_eq!(armed_generated(&p, 0), ARMED_ANY);
        }
        for raw in [None, Some("0"), Some("off"), Some("false"), Some("1001")] {
            assert_eq!(parse_unfocused_fps(raw), None);
        }
        assert_eq!(parse_unfocused_fps(Some(" 30 ")), Some(30));
        assert_eq!(title_interval(Duration::ZERO, true), Duration::ZERO);
        assert_eq!(auto(Refresh::hz(360), 6).base_millihz, 54_000);
    }

    #[test]
    fn auto_matches_the_blueprint_refresh_table() {
        let rows = [
            (60, 1, 59_000, 16_950),
            (120, 2, 58_000, 17_242),
            (144, 2, 69_000, 14_493),
            (165, 2, 78_000, 12_821),
            (240, 3, 74_000, 13_514),
            (240, 2, 112_000, 8_929),
            (360, 5, 64_000, 15_625),
        ];
        for (hz, m, base, interval) in rows {
            let r = auto(Refresh::hz(hz), m);
            assert_eq!(
                (r.base_millihz, r.interval_us),
                (base, interval),
                "{hz} Hz at {m}x"
            );
            assert_eq!(r.shown_millihz, base * u64::from(m));
            assert_eq!(r.fallback_ns, (1_000_000_000_000u64).div_ceil(base));
        }
    }

    #[test]
    fn auto_keeps_rational_refresh_exact_until_the_floor() {
        let ntsc60 = Refresh {
            num: 60_000,
            den: 1001,
        };
        let ntsc120 = Refresh {
            num: 120_000,
            den: 1001,
        };
        assert_eq!(auto(ntsc60, 1).base_millihz, 58_000);
        assert_eq!(auto(ntsc120, 1).base_millihz, 115_000);
        assert_eq!(auto(ntsc120, 2).base_millihz, 57_000);
        assert_eq!(auto(ntsc120, 2).interval_us, 17_544);
        assert_eq!(
            auto(Refresh { num: 288, den: 2 }, 2),
            auto(Refresh::hz(144), 2)
        );
    }

    #[test]
    fn manual_divides_the_shown_limit_without_rounding_the_base() {
        let r = resolve_cap(
            CapRequest::ShownMilliHz(137_500),
            None,
            2,
            CapPolicy::default(),
        )
        .unwrap();
        assert_eq!(r.base_millihz, 68_750);
        assert_eq!(r.interval_us, 14_546);
        assert_eq!(r.fallback_ns, 14_545_455);
        let r = resolve_cap(
            CapRequest::ShownMilliHz(59_940),
            None,
            1,
            CapPolicy::default(),
        )
        .unwrap();
        assert_eq!((r.interval_us, r.fallback_ns), (16_684, 16_683_351));
        let r = resolve_cap(
            CapRequest::ShownMilliHz(1_000_000),
            None,
            1,
            CapPolicy::default(),
        )
        .unwrap();
        assert_eq!((r.interval_us, r.fallback_ns), (1_000, 1_000_000));
        let r = resolve_cap(
            CapRequest::ShownMilliHz(138_000),
            None,
            3,
            CapPolicy::default(),
        )
        .unwrap();
        assert_eq!((r.base_millihz, r.interval_us), (46_000, 21_740));
        let r = resolve_cap(
            CapRequest::ShownMilliHz(100_000),
            None,
            3,
            CapPolicy::default(),
        )
        .unwrap();
        assert_eq!(
            (r.base_millihz, r.shown_millihz, r.interval_us),
            (33_333, 100_000, 30_000)
        );
        assert_eq!(millihz_text(r.shown_millihz), "100");
    }

    #[test]
    fn unresolvable_requests_fail_closed() {
        let p = CapPolicy::default();
        assert_eq!(
            resolve_cap(CapRequest::Off, Some(Refresh::hz(144)), 2, p),
            Err(Unresolved::Off)
        );
        assert_eq!(
            resolve_cap(CapRequest::Auto, None, 2, p),
            Err(Unresolved::NoRefresh)
        );
        assert_eq!(
            resolve_cap(CapRequest::Auto, Some(Refresh { num: 1, den: 1 }), 1, p),
            Err(Unresolved::NoRefresh)
        );
        assert_eq!(
            resolve_cap(CapRequest::Auto, Some(Refresh { num: 144, den: 0 }), 1, p),
            Err(Unresolved::NoRefresh)
        );
        assert_eq!(
            resolve_cap(CapRequest::Auto, Some(Refresh::hz(144)), 0, p),
            Err(Unresolved::BadMultiplier)
        );
        assert_eq!(
            resolve_cap(CapRequest::Auto, Some(Refresh::hz(144)), 7, p),
            Err(Unresolved::BadMultiplier)
        );
        assert_eq!(
            resolve_cap(
                CapRequest::ShownMilliHz(10_000),
                None,
                6,
                CapPolicy {
                    min_base_millihz: 2_000,
                    ..p
                }
            ),
            Err(Unresolved::BaseOutOfRange)
        );
        assert_eq!(
            resolve_cap(
                CapRequest::Auto,
                Some(Refresh {
                    num: u32::MAX,
                    den: 1
                }),
                1,
                p
            ),
            Err(Unresolved::BaseOutOfRange)
        );
    }

    fn seen(requested: u32, confirmed: u32, reflex: bool, title_ns: u64) -> Observed {
        Observed {
            refresh: Some(Refresh::hz(240)),
            requested_generated: requested,
            confirmed_generated: confirmed,
            vendor_pacer: false,
            dynamic_target: false,
            reflex_can_limit: reflex,
            title_interval_ns: title_ns,
        }
    }

    #[test]
    fn upshift_arms_the_lower_base_before_the_driver_confirms_and_holds_it_through_a_downshift() {
        let unlimited = 1_000_000;
        let two = plan(
            CapRequest::Auto,
            seen(1, 1, true, unlimited),
            1,
            CapPolicy::default(),
        );
        assert_eq!((two.effective_m, two.reflex_interval_us()), (2, 8_929));
        let warming = plan(
            CapRequest::Auto,
            seen(2, 1, true, unlimited),
            2,
            CapPolicy::default(),
        );
        assert_eq!(
            (warming.effective_m, warming.reflex_interval_us()),
            (3, 13_514)
        );
        let confirmed = plan(
            CapRequest::Auto,
            seen(2, 2, true, unlimited),
            3,
            CapPolicy::default(),
        );
        assert_eq!(confirmed.reflex_interval_us(), 13_514);
        let asking_down = plan(
            CapRequest::Auto,
            seen(1, 2, true, unlimited),
            4,
            CapPolicy::default(),
        );
        assert_eq!(asking_down.reflex_interval_us(), 13_514);
        let down = plan(
            CapRequest::Auto,
            seen(1, 1, true, unlimited),
            5,
            CapPolicy::default(),
        );
        assert_eq!(down.reflex_interval_us(), 8_929);
    }

    #[test]
    fn exactly_one_owner_paces_and_reflex_and_the_clock_never_both_hold_an_interval() {
        for resolved in [false, true] {
            for vendor_pacer in [false, true] {
                for dynamic_target in [false, true] {
                    for reflex_can_limit in [false, true] {
                        for title_interval_ns in [0, 1_000_000, 13_513_513, 13_514_000, 16_666_667]
                        {
                            let i = OwnerInputs {
                                resolved,
                                vendor_pacer,
                                dynamic_target,
                                reflex_can_limit,
                                title_interval_ns,
                                cap_interval_ns: 13_513_514,
                            };
                            let owner = choose_owner(i);
                            let p = CapPlan {
                                epoch: 1,
                                requested_m: 3,
                                effective_m: 3,
                                refresh: Some(Refresh::hz(240)),
                                resolved: if resolved {
                                    Ok(auto(Refresh::hz(240), 3))
                                } else {
                                    Err(Unresolved::NoRefresh)
                                },
                                owner,
                            };
                            assert!(
                                !(p.reflex_interval_us() != 0 && p.clock_override().is_some()),
                                "{i:?}"
                            );
                            if !resolved || vendor_pacer || dynamic_target {
                                assert_eq!(owner, Owner::Off);
                            } else if title_interval_ns >= 13_513_514 {
                                assert_eq!(
                                    owner,
                                    Owner::Title,
                                    "a stricter title cap stays the sole owner"
                                );
                            } else if reflex_can_limit && title_interval_ns <= UNLIMITED_TITLE_NS {
                                assert_eq!(
                                    (owner, p.reflex_interval_us()),
                                    (Owner::Reflex, 13_514)
                                );
                            } else {
                                assert_eq!(
                                    (owner, p.clock_override()),
                                    (Owner::FallbackClock, Some(Duration::from_nanos(13_513_514)))
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_title_pin_or_focus_throttle_keeps_reflex_from_arming_a_second_schedule() {
        let pinned = Observed {
            refresh: Some(Refresh::hz(60)),
            ..seen(0, 0, true, 8_333_333)
        };
        let p = plan(
            CapRequest::ShownMilliHz(60_000),
            pinned,
            1,
            CapPolicy::default(),
        );
        assert_eq!(
            (p.owner, p.reflex_interval_us(), p.clock_override()),
            (
                Owner::FallbackClock,
                0,
                Some(Duration::from_nanos(16_666_667))
            )
        );
        let unfocused = Observed {
            title_interval_ns: 33_333_000,
            ..pinned
        };
        let p = plan(
            CapRequest::ShownMilliHz(60_000),
            unfocused,
            2,
            CapPolicy::default(),
        );
        assert_eq!(
            (p.owner, p.reflex_interval_us(), p.clock_override()),
            (Owner::Title, 0, None)
        );
        let free = Observed {
            title_interval_ns: 1_000_000,
            ..pinned
        };
        let p = plan(
            CapRequest::ShownMilliHz(60_000),
            free,
            3,
            CapPolicy::default(),
        );
        assert_eq!(
            (p.owner, p.reflex_interval_us(), p.clock_override()),
            (Owner::Reflex, 16_667, None)
        );
    }

    #[test]
    fn fallback_clock_keeps_fractional_nanoseconds() {
        let p = plan(
            CapRequest::ShownMilliHz(137_500),
            Observed {
                refresh: None,
                ..seen(1, 1, false, 1_000_000)
            },
            1,
            CapPolicy::default(),
        );
        assert_eq!(p.owner, Owner::FallbackClock);
        assert_eq!(p.reflex_interval_us(), 0);
        assert_eq!(p.clock_override(), Some(Duration::from_nanos(14_545_455)));
    }

    #[test]
    fn plan_lines_name_every_field() {
        let p = plan(
            CapRequest::Auto,
            Observed {
                refresh: Some(Refresh::hz(144)),
                ..seen(1, 1, true, 1_000_000)
            },
            7,
            CapPolicy::default(),
        );
        assert_eq!(
            plan_line("fg_boot", CapRequest::Auto, "skodar", "skodar_sl", &p),
            "fg_boot R=144/1 generator=skodar backend=skodar_sl cap=auto requested=2x effective=2x n=1 base_cap=69 shown_cap=138 interval_us=14493 limiter=reflex reason=ok epoch=7"
        );
        let p = plan(
            CapRequest::ShownMilliHz(137_500),
            Observed {
                refresh: None,
                ..seen(1, 1, false, 1_000_000)
            },
            2,
            CapPolicy::default(),
        );
        assert_eq!(
            plan_line(
                "fg_cap",
                CapRequest::ShownMilliHz(137_500),
                "skodar",
                "nvapi",
                &p
            ),
            "fg_cap R=unknown generator=skodar backend=nvapi cap=137.5 requested=2x effective=2x n=1 base_cap=68.75 shown_cap=137.5 interval_us=14546 limiter=clock reason=ok epoch=2"
        );
        assert_eq!(
            plan_line_from(
                "fg_boot",
                CapRequest::Auto,
                ("dlss_sl", "streamline"),
                &plan(
                    CapRequest::Auto,
                    Observed {
                        refresh: Some(Refresh::hz(60)),
                        ..seen(0, 0, false, 1_000_000)
                    },
                    3,
                    CapPolicy::default()
                ),
                false
            ),
            "fg_boot R=~60/1 generator=dlss_sl backend=streamline cap=auto requested=1x effective=1x n=0 base_cap=59 shown_cap=59 interval_us=16950 limiter=clock reason=ok epoch=3"
        );
    }

    #[test]
    fn refresh_plan_bumps_the_epoch_only_when_the_paced_result_or_names_change() {
        let _one = testing::TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        testing::reset();
        let (a, changed) = refresh_plan(
            CapRequest::Off,
            seen(1, 1, true, 2_000_000),
            ("skodar", "skodar_sl"),
        );
        assert_eq!((a.epoch, changed, a.reflex_interval_us()), (1, true, 0));
        let (b, changed) = refresh_plan(
            CapRequest::Off,
            seen(1, 1, true, 1_000_000),
            ("skodar", "skodar_sl"),
        );
        assert_eq!((b.epoch, changed), (1, false));
        // Same observations as the prior plan, but a new request must invalidate it.
        let (c, changed) = refresh_plan(
            CapRequest::Auto,
            seen(1, 1, true, 1_000_000),
            ("skodar", "skodar_sl"),
        );
        assert_eq!((c.epoch, changed, c.reflex_interval_us()), (2, true, 8_929));
        assert_eq!(c.resolved.unwrap().base_millihz, 112_000);
        assert_eq!(last_reflex_cap_fps(), 224);
        let (d, changed) = refresh_plan(
            CapRequest::Auto,
            seen(1, 1, true, 1_000_000),
            ("skodar", "nvapi"),
        );
        assert_eq!((d.epoch, changed), (3, true));
        refresh_plan(
            CapRequest::Auto,
            seen(1, 1, false, 1_000_000),
            ("skodar", "nvapi"),
        );
        assert_eq!(last_reflex_cap_fps(), 0);
        testing::reset();
    }

    #[test]
    fn generated_policy_matches_search_across_fractional_caps_and_floors() {
        let policy = CapPolicy::default();
        for request in [CapRequest::Off, CapRequest::Auto, CapRequest::ShownMilliHz(119_999),
            CapRequest::ShownMilliHz(120_000), CapRequest::ShownMilliHz(u32::MAX)] {
            for refresh in [None, Some(Refresh::hz(144)), Some(Refresh { num: 60000, den: 1001 })] {
                for asked in [0, 1, 3, 5, u32::MAX] {
                    for floor in [0, 1, 20, 30, 40, 60, u32::MAX] {
                        let expected = if floor == 0 || resolve_cap(request, refresh, 1, policy).is_err() {
                            asked
                        } else {
                            (1..=asked.min(MAX_MULTIPLIER - 1)).rev().find(|&g| {
                                resolve_cap(request, refresh, g + 1, policy)
                                    .is_ok_and(|r| r.base_millihz >= u64::from(floor) * 1000)
                            }).unwrap_or(0)
                        };
                        assert_eq!(policy_generated(request, refresh, asked, floor), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn the_policy_keeps_the_hard_base_floor_under_the_shown_ceiling() {
        let auto = CapRequest::Auto;
        assert_eq!(policy_generated(auto, Some(Refresh::hz(144)), 2, 60), 1);
        let two = resolve_cap(auto, Some(Refresh::hz(144)), 2, CapPolicy::default()).unwrap();
        assert_eq!((two.base_millihz, two.shown_millihz), (69_000, 138_000));
        assert_eq!(policy_generated(auto, Some(Refresh::hz(120)), 2, 60), 0);
        assert_eq!(policy_generated(auto, Some(Refresh::hz(120)), 1, 60), 0);
        assert_eq!(policy_generated(auto, Some(Refresh::hz(240)), 3, 60), 2);
        assert_eq!(policy_generated(auto, Some(Refresh::hz(144)), 2, 0), 2);
        assert_eq!(policy_generated(auto, None, 2, 60), 2);
        assert_eq!(
            policy_generated(CapRequest::ShownMilliHz(138_000), None, 2, 60),
            1
        );
        assert_eq!(
            policy_generated(CapRequest::ShownMilliHz(138_000), None, 0, 60),
            0
        );
        assert_eq!(
            policy_generated(CapRequest::Off, Some(Refresh::hz(144)), 2, 60),
            2
        );
    }

    #[test]
    fn the_pacer_follows_the_accepted_count_and_holds_the_higher_while_pending() {
        let manual = CapRequest::ShownMilliHz(138_000);
        let seen_fg = |c: FgCounts| Observed {
            refresh: None,
            requested_generated: c.requested,
            confirmed_generated: c.accepted,
            dynamic_target: c.dynamic,
            ..seen(0, 0, false, 1_000_000)
        };
        let base = |c: FgCounts| {
            plan(manual, seen_fg(c), 1, CapPolicy::default())
                .resolved
                .map(|r| r.base_millihz)
        };
        assert_eq!(
            base(FgCounts {
                requested: 2,
                accepted: 2,
                dynamic: false
            }),
            Ok(46_000)
        );
        assert_eq!(
            base(FgCounts {
                requested: 2,
                accepted: 1,
                dynamic: false
            }),
            Ok(46_000)
        );
        assert_eq!(
            base(FgCounts {
                requested: 1,
                accepted: 2,
                dynamic: false
            }),
            Ok(46_000)
        );
        assert_eq!(
            base(FgCounts {
                requested: 1,
                accepted: 1,
                dynamic: false
            }),
            Ok(69_000)
        );
        assert_eq!(
            base(FgCounts {
                requested: 0,
                accepted: 0,
                dynamic: false
            }),
            Ok(138_000)
        );
        let dynamic = plan(
            manual,
            seen_fg(FgCounts {
                requested: 2,
                accepted: 2,
                dynamic: true,
            }),
            1,
            CapPolicy::default(),
        );
        assert_eq!(dynamic.owner, Owner::Off);
        for c in [
            FgCounts {
                requested: 5,
                accepted: 3,
                dynamic: true,
            },
            FgCounts::default(),
            FgCounts {
                requested: 0,
                accepted: 2,
                dynamic: false,
            },
        ] {
            assert_eq!(FgCounts::unpack(c.pack()), c);
        }
    }

    #[test]
    fn fg_counts_publish_only_while_the_cap_is_on() {
        let _one = testing::TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        testing::reset();
        testing::force(Some(CapRequest::Off));
        note_requested(2);
        note_accepted(2, true);
        assert_eq!(fg(), FgCounts::default());
        testing::force(Some(CapRequest::Auto));
        note_requested(2);
        note_accepted(1, false);
        assert_eq!(
            fg(),
            FgCounts {
                requested: 2,
                accepted: 1,
                dynamic: false
            }
        );
        testing::force(None);
        testing::reset();
    }

    #[test]
    fn an_upshift_waits_until_the_slower_base_is_enforced_and_reports_the_delay_once() {
        let _one = testing::TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        testing::reset();
        testing::drain_records();
        testing::force(Some(CapRequest::Auto));
        let at = |m: u32| {
            plan(
                CapRequest::Auto,
                Observed {
                    refresh: Some(Refresh::hz(240)),
                    ..seen(m - 1, m - 1, true, 1_000_000)
                },
                1,
                CapPolicy::default(),
            )
        };
        let three = at(3);
        let three_ns = three.resolved.unwrap().fallback_ns;
        let two_ns = at(2).resolved.unwrap().fallback_ns;
        assert!(two_ns < three_ns);
        assert_eq!(gate_upshift(0, 1), 0);
        arm(armed_generated(&three, two_ns));
        assert_eq!(armed_generated(&three, two_ns), 0);
        let held: Vec<u32> = (0..64).map(|_| gate_upshift(1, 2)).collect();
        assert_eq!(held, [1; 64]);
        let delays: Vec<_> = testing::drain_records()
            .into_iter()
            .filter(|r| r.cause == transitions::Cause::Held)
            .collect();
        assert_eq!(delays.len(), 1);
        assert_eq!(
            (
                delays[0].ok,
                delays[0].prior,
                delays[0].attempted,
                delays[0].accepted
            ),
            (false, 1, 2, 1)
        );
        assert_eq!(
            transitions::line(&delays[0], 0)
                .split(' ')
                .take(4)
                .collect::<Vec<_>>(),
            [
                "fg_transition_failed",
                "reason=upshift_held",
                "prior=2x",
                "attempted=3x"
            ]
        );
        arm(armed_generated(&three, three_ns));
        assert_eq!(gate_upshift(1, 2), 2);
        assert_eq!(gate_upshift(2, 1), 1);
        arm(0);
        assert_eq!(gate_upshift(1, 2), 1);
        arm(armed_generated(
            &plan(
                CapRequest::Off,
                seen(1, 1, true, 1_000_000),
                1,
                CapPolicy::default(),
            ),
            0,
        ));
        assert_eq!(gate_upshift(1, 2), 2);
        testing::force(Some(CapRequest::Off));
        arm(0);
        assert_eq!(gate_upshift(0, 3), 3);
        testing::force(None);
        testing::reset();
    }

    fn record(cause: transitions::Cause, frame: u64) -> transitions::Record {
        transitions::Record {
            cause,
            ok: true,
            prior: 1,
            attempted: 0,
            accepted: 0,
            prior_streak: 0,
            new_streak: 3,
            grace: 2,
            frame,
            code: 0,
            status: 0,
        }
    }

    #[test]
    fn transitions_queue_without_formatting_coalesce_alternation_and_drop_when_full() {
        use transitions::{Cause, Recent, Ring, line};
        let ring = Ring::new();
        let mut recent = Recent::new();
        assert!(ring.push(&record(Cause::TagGap, 10), &mut recent, 10));
        let on = transitions::Record {
            cause: Cause::Enabled,
            prior: 0,
            attempted: 1,
            accepted: 1,
            ..record(Cause::Enabled, 11)
        };
        assert!(ring.push(&on, &mut recent, 11));
        for f in 12..40 {
            let r = if f % 2 == 0 {
                record(Cause::TagGap, f)
            } else {
                on
            };
            assert!(!ring.push(&r, &mut recent, f));
        }
        let up = transitions::Record {
            cause: Cause::Multiplier,
            prior: 1,
            attempted: 2,
            accepted: 2,
            ..on
        };
        assert!(ring.push(&up, &mut recent, 41));
        assert!(ring.push(&record(Cause::TagGap, 400), &mut recent, 400));
        let mut lines = Vec::new();
        assert_eq!(ring.drain(|r, repeats| lines.push(line(&r, repeats))), 0);
        assert_eq!(
            lines,
            [
                "fg_transition reason=tag_gap prior=2x attempted=off accepted=off untagged_streak=0->3 grace=2 frame=10 code=0 status=0x0 repeats=0",
                "fg_transition reason=enabled prior=off attempted=2x accepted=2x untagged_streak=0->3 grace=2 frame=11 code=0 status=0x0 repeats=0",
                "fg_transition reason=multiplier prior=2x attempted=3x accepted=3x untagged_streak=0->3 grace=2 frame=11 code=0 status=0x0 repeats=28",
                "fg_transition reason=tag_gap prior=2x attempted=off accepted=off untagged_streak=0->3 grace=2 frame=400 code=0 status=0x0 repeats=0",
            ]
        );
        let failed = transitions::Record {
            cause: Cause::Reset,
            ok: false,
            prior: 2,
            attempted: 0,
            accepted: 2,
            code: -7,
            ..record(Cause::Reset, 5)
        };
        let mut recent = Recent::new();
        for f in 0..20 {
            let r = transitions::Record {
                cause: Cause::ALL_FOR_TESTS[f % Cause::ALL_FOR_TESTS.len()],
                frame: f as u64,
                ..failed
            };
            ring.push(&r, &mut recent, 1_000 * f as u64);
        }
        let mut seen = Vec::new();
        assert_eq!(ring.drain(|r, _| seen.push(r)), 4);
        assert_eq!(seen.len(), 16);
        assert_eq!(
            seen[0],
            transitions::Record {
                cause: Cause::Enabled,
                frame: 0,
                ..failed
            }
        );
        assert_eq!(
            line(&seen[4], 0),
            "fg_transition_failed reason=reset prior=3x attempted=off accepted=3x untagged_streak=0->3 grace=2 frame=4 code=-7 status=0x0 repeats=0"
        );
    }

    #[test]
    fn the_present_side_of_the_cap_never_allocates() {
        let _one = testing::TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        testing::reset();
        let ring = transitions::Ring::new();
        let mut recent = transitions::Recent::new();
        let up = transitions::Record {
            cause: transitions::Cause::Multiplier,
            prior: 1,
            attempted: 2,
            accepted: 2,
            ..record(transitions::Cause::Multiplier, 7)
        };
        let mut allocations = Vec::with_capacity(2);
        for request in [CapRequest::Off, CapRequest::Auto] {
            testing::force(Some(request));
            let warm = (fg(), gate_upshift(1, 2));
            let (_, counted) = counting::allocations(|| {
                note_requested(2);
                note_accepted(1, false);
                let gated = gate_upshift(fg().accepted, fg().requested);
                let queued = (0..40)
                    .map(|f| ring.push(&up, &mut recent, f))
                    .filter(|&q| q)
                    .count();
                (
                    gated,
                    queued,
                    policy_generated(request, Some(Refresh::hz(144)), 2, 60),
                )
            });
            allocations.push((request, counted, warm));
        }
        testing::force(None);
        testing::reset();
        let counted: Vec<_> = allocations
            .iter()
            .map(|&(request, counted, _)| (request, counted))
            .collect();
        assert_eq!(
            counted,
            [(CapRequest::Off, 0), (CapRequest::Auto, 0)],
            "{allocations:?}"
        );
        let (_, control) = counting::allocations(|| transitions::line(&up, 0));
        assert!(control > 0);
    }

    #[test]
    fn the_frame_time_shrugs_off_one_hitch_and_follows_a_lasting_change() {
        let ms = |v: f32| Duration::from_secs_f32(v / 1000.0);
        let mut at = Instant::now();
        let mut t = FrameTime::default();
        // The first frame has no frame before it.
        assert_eq!(t.tick(at), 0.0);
        let mut step = |t: &mut FrameTime, v: f32| {
            at += ms(v);
            t.tick(at)
        };
        // A steady 38.7 FPS base (the RTX 5070 4K report): the estimate is the frame time.
        for _ in 0..30 {
            step(&mut t, 25.8);
        }
        let steady = step(&mut t, 25.8);
        assert!((steady - 25.8).abs() < 0.01, "{steady}");
        // One 40 ms streaming frame: under 1 ms off, and the next ten frames stay within it.
        let hitch = step(&mut t, 40.0);
        assert!(hitch > steady && hitch - steady < 1.0, "{hitch}");
        for _ in 0..10 {
            let after = step(&mut t, 25.8);
            assert!((after - steady).abs() < 1.0, "{after}");
        }
        // Unclamped, the eighth of one hitch would have moved it 1.75 ms.
        assert!(smooth_frame_time(25.8, 40.0) - 25.8 < 0.82);
        assert!(25.8 - smooth_frame_time(25.8, 1.0) < 0.65);
        // A lasting change of rate (to 40 ms) is followed within thirty frames.
        let mut last = 0.0;
        for _ in 0..30 {
            last = step(&mut t, 40.0);
        }
        assert!((last - 40.0).abs() < 1.0, "{last}");
        // A gap past 250 ms (a pause, a loading screen) is not a frame: unknown, then seeded anew.
        assert_eq!(step(&mut t, 400.0), 0.0);
        assert!((step(&mut t, 16.7) - 16.7).abs() < 0.01);
        // Within range always: a frame time under 1 ms counts as 1 ms.
        let mut fast = FrameTime::default();
        fast.tick(at);
        assert_eq!(fast.tick(at), *FRAME_TIME_MS.start());
        for (estimate, sample) in [(1.0, 0.0), (250.0, 250.0), (250.0, 1e9), (1.0, f32::MAX)] {
            assert!(FRAME_TIME_MS.contains(&smooth_frame_time(estimate, sample)), "{estimate} {sample}");
        }
    }

    #[test]
    fn refresh_round_trips_through_its_packed_word() {
        for r in [
            Refresh::hz(60),
            Refresh {
                num: 60_000,
                den: 1001,
            },
            Refresh {
                num: 120_000,
                den: 1001,
            },
        ] {
            assert_eq!(unpack_refresh(pack_refresh(Some(r))), Some(r));
        }
        assert_eq!(unpack_refresh(pack_refresh(None)), None);
        assert_eq!(
            unpack_refresh(pack_refresh(Some(Refresh { num: 0, den: 1 }))),
            None
        );
    }
}
