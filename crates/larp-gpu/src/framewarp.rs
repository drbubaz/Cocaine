//! Native compute Frame Warp with optional NVIDIA Reflex 2 (`nvngx_latewarp.dll`, NGX Feature ID 15).
//!
//! The look latch and pad polls publish coherent watermarks. At presentation,
//! estimate only the motion newer than the rendered view, with a radial angle
//! budget and an orbit inferred from recent camera positions. Keep UI unwarped.
//!
//! Attribution:
//! - Native compute, pose fixes and Ada support adapted from larp-more-better
//!   v0.6.3 (GPL-3.0-or-later).
//! - The online axis calibrator and trust gate are ported from
//!   `chasmlol/reflex2-framewarp-reshade`.
//! - The camera tuning controls, mirrored margins and field experiment adapt
//!   `tomk134/vodka-fw` v0.7.0-fw4 (`02792df`, GPL-3.0-or-later).
//! - The stick velocity predictor (`cam_rate`, `stick_mean`), the mouse
//!   slow-pan smoother (`mouse_rate`, exact/rate blend), warp timing
//!   normalization (`span`), `slow_fade`, the eased calibrator weight and the
//!   enabled-mode defaults are adapted from `tomk134/vodka-fw` Build 21
//!   (commit `0ede3b2`, `patches/vodka-v0.7.3-framewarp.patch`,
//!   GPL-3.0-or-later) by tomk134 (`tomgks#1371` on Fluxer). VODKA keeps its
//!   own analytic field, fence-leased margin and tag-failure policy, and
//!   clears every predictor state on resets and missed presents.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::dlssfg::View;
use crate::host::Host;

pub(crate) mod field;
mod margin;
pub(crate) mod mfg;
mod ngx;
mod pose;

use ngx::{NgxLatewarpState, to_f32_16};

/// Selection mode (`settings.ini` `frame_warp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    /// Disabled (default): zero overhead.
    Off = 0,
    /// Native by default. LARP_FRAME_WARP_BACKEND=ngx requests NGX with native fallback.
    On = 1,
}

impl Mode {
    pub fn from_u8(v: u8) -> Self {
        if v == 0 { Self::Off } else { Self::On }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "disabled" | "default" => Some(Self::Off),
            "1" | "on" | "true" | "yes" | "enabled" | "auto" | "nvidia" | "reflex2" | "reflex 2"
            | "native" | "latewarp" | "ngx" => Some(Self::On),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::On => "Reflex 2",
        }
    }
}

/// Active mode (off until selected in settings.ini).
static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static ENV_INIT: OnceLock<CameraTuning> = OnceLock::new();

// Adapted from tomk134/vodka-fw v0.7.0-fw4 (02792df) with the Build 21
// defaults (0ede3b2), both GPL-3.0-or-later.
// Both controls apply to prediction only. Keep training on the full observed motion.
// Both default to 0: moving the eye around the pivot uncovers a strip beside
// near objects (the character first) that the warp cannot fill, and a stick
// pushed sideways is rarely level, so its foretold pitch pushes a band without
// a picture onto the top or bottom of the screen.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CameraTuning {
    orbit: f64,
    stick_pitch: f64,
}

impl CameraTuning {
    fn parse(orbit: Option<&str>, stick_pitch: Option<&str>) -> Self {
        fn fraction(value: Option<&str>) -> f64 {
            value
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .map_or(0.0, |v| v.clamp(0.0, 1.0))
        }
        Self { orbit: fraction(orbit), stick_pitch: fraction(stick_pitch) }
    }
}

/// An on/off environment switch: `0|off|false|no` and `1|on|true|yes`.
/// Anything else (or unset) keeps `default`.
fn switch(value: Option<&str>, default: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "0" | "off" | "false" | "no") => false,
        Some(v) if matches!(v.as_str(), "1" | "on" | "true" | "yes") => true,
        _ => default,
    }
}

/// Tunables (initialized once from `LARP_FRAME_WARP_*`, live-updatable).
/// On unless `LARP_FRAME_WARP_WITH_FG` disables it: with DLSS-G running and this
/// off, no warp is ever recorded.
static WITH_FG: AtomicBool = AtomicBool::new(true);
/// Default 1.9 deg keeps `nvngx_latewarp.dll` on its clean single-pass gather kernel (<2.0 deg).
/// A larger reach is the user's choice (F10 `frame_warp_reach` or
/// `LARP_FRAME_WARP_MAX_DEG`), within [`REACH_RANGE`] like every other path.
const DEFAULT_REACH_DEG: f32 = 1.9;
/// The reach any source may ask for, in degrees.
const REACH_RANGE: std::ops::RangeInclusive<f32> = 0.5..=15.0;
static MAX_DEG_BITS: AtomicU32 = AtomicU32::new(DEFAULT_REACH_DEG.to_bits());

/// F10 status line and menu text when `nvngx_latewarp.dll` is not found
/// (it is not shipped with Tequila): one message for both, at most the
/// status row's 74 columns.
const MISSING_DLL: &str = "nvngx_latewarp.dll missing: Launcher -> Get Runtimes (dlss/, streamline/)";

static LAST_NGX: AtomicBool = AtomicBool::new(false);
static INPUT_DELAY_MS_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());

/// Parses `LARP_FRAME_WARP_MAX_DEG` using the same finite-and-clamped policy
/// across both the GPU runtime and the F10 settings display.
pub fn parse_reach_env(text: &str) -> Option<f32> {
    text.trim()
        .parse::<f32>()
        .ok()
        .filter(|d| d.is_finite())
        .map(|d| d.clamp(*REACH_RANGE.start(), *REACH_RANGE.end()))
}

/// The most the warp turns a frame (degrees, before the camera's, frame rate's
/// and zoom's shares): a valid `LARP_FRAME_WARP_MAX_DEG` wins, then the
/// setting, then 1.9. Always within `0.5..=15`.
fn resolve_reach(env: Option<&str>, setting: Option<f32>) -> f32 {
    env.and_then(parse_reach_env)
        .or(setting.filter(|d| d.is_finite()))
        .unwrap_or(DEFAULT_REACH_DEG)
        .clamp(*REACH_RANGE.start(), *REACH_RANGE.end())
}

/// `frame_warp_reach` from settings.ini or F10 (`None`: default 1.9 degrees).
/// `LARP_FRAME_WARP_MAX_DEG` takes precedence when it holds a number.
pub fn set_reach(degrees: Option<f32>) {
    let env = std::env::var("LARP_FRAME_WARP_MAX_DEG").ok();
    let reach = resolve_reach(env.as_deref(), degrees);
    if MAX_DEG_BITS.swap(reach.to_bits(), Ordering::Relaxed) != reach.to_bits() {
        tracing::info!(max_deg = reach, "frame warp: reach changed");
    }
}

/// Why Frame Warp is or is not warping, as of the last presented frame.
/// F9 and F10 read it so neither claims calibration while the warp is blocked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum WarpState {
    /// Armed: nothing to warp on the last frame (a still camera or a reset).
    Ready = 0,
    /// The last frame was warped.
    Active = 1,
    /// `nvngx_latewarp.dll` was not found.
    MissingDll = 2,
    /// NGX or feature 15 failed (sticky for this session).
    NgxFailed = 3,
    /// FSR or XeSS frame generation, or `LARP_FRAME_WARP_WITH_FG=0` under DLSS-G.
    BlockedByFg = 4,
    /// Streamline refused the distortion field (until resize).
    FieldRefused = 5,
    /// The picture is stretched to the window, which bypasses the warp.
    Stretched = 6,
    /// Mouse input is in use and its scale is not yet known.
    CalibratingMouse = 7,
}

impl WarpState {
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Active,
            2 => Self::MissingDll,
            3 => Self::NgxFailed,
            4 => Self::BlockedByFg,
            5 => Self::FieldRefused,
            6 => Self::Stretched,
            7 => Self::CalibratingMouse,
            _ => Self::Ready,
        }
    }

    /// The warp still runs (or would, on the next turn).
    #[cfg(test)]
    pub(crate) fn working(self) -> bool {
        matches!(self, Self::Ready | Self::Active)
    }
}

static STATE: AtomicU8 = AtomicU8::new(WarpState::Ready as u8);
/// NGX allocation failed, or feature creation/evaluation failed on the main path.
static NGX_FAILED: AtomicBool = AtomicBool::new(false);

/// Records why the last frame was (not) warped. Ignored while Frame Warp is off.
pub(crate) fn note(state: WarpState) {
    if active() {
        STATE.store(state as u8, Ordering::Relaxed);
    }
}

/// A resize clears a refused field; the next frame states its own reason.
pub(crate) fn clear_field_refused() {
    let _ = STATE.compare_exchange(
        WarpState::FieldRefused as u8,
        WarpState::Ready as u8,
        Ordering::Relaxed,
        Ordering::Relaxed,
    );
}

fn select_ngx(backend: Option<&str>, blocker: Option<WarpState>) -> bool {
    backend.is_some_and(|s| s.trim().eq_ignore_ascii_case("ngx")) && blocker.is_none()
}

fn ngx_requested() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    *REQUESTED.get_or_init(|| {
        select_ngx(
            std::env::var("LARP_FRAME_WARP_BACKEND").ok().as_deref(),
            None,
        )
    })
}

fn ngx_available() -> bool {
    ngx_requested()
        && backend_blocker(latewarp_dll().is_some(), NGX_FAILED.load(Ordering::Relaxed)).is_none()
}

fn backend_blocker(dll_present: bool, failed: bool) -> Option<WarpState> {
    if !dll_present {
        Some(WarpState::MissingDll)
    } else if failed {
        Some(WarpState::NgxFailed)
    } else {
        None
    }
}

/// The reason with the conditions that hold regardless of the last frame.
fn current_state() -> WarpState {
    if crate::xefg::presents() {
        return WarpState::BlockedByFg;
    }
    WarpState::from_u8(STATE.load(Ordering::Relaxed))
}

/// Lock states:
/// - `BLOCK_LOCKED`: set by `mouselook` when `LookInputBlock` locks camera look (cutscenes/minigames).
/// - `MENU_LOCKED`: set by `gameinput` while F10 settings menu or startup pipeline hold is active.
static BLOCK_LOCKED: AtomicBool = AtomicBool::new(false);
static MENU_LOCKED: AtomicBool = AtomicBool::new(false);
static FIRST_PERSON: AtomicBool = AtomicBool::new(false);
static VEHICLE: AtomicBool = AtomicBool::new(false);
static TRACE: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(1);

pub fn set_vehicle(on: bool) {
    VEHICLE.store(on, Ordering::Relaxed);
}

#[inline]
fn look_locked() -> bool {
    BLOCK_LOCKED.load(Ordering::Acquire) || MENU_LOCKED.load(Ordering::Acquire)
}

/// Live telemetry counters (lock-free reads for expanded F9 overlay & F10 status).
static TIMING_PUBLICATION: Mutex<()> = Mutex::new(());
static LAST_GPU_US: AtomicU32 = AtomicU32::new(0);
static LAST_AGE_MS_X10: AtomicU32 = AtomicU32::new(0);
static LAST_WARP_DEG_X100: AtomicU32 = AtomicU32::new(0);
static WARPED_FRAMES: AtomicU64 = AtomicU64::new(0);
static SKIPPED_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Initializes optional tuning overrides from `LARP_FRAME_WARP*` environment variables once.
pub fn init_from_env() {
    camera_tuning();
}

fn camera_tuning() -> &'static CameraTuning {
    ENV_INIT.get_or_init(|| {
        TRACE.store(std::env::var("LARP_FRAME_WARP_TRACE").as_deref() == Ok("1"), Ordering::Relaxed);
        let with_fg = std::env::var("LARP_FRAME_WARP_WITH_FG").ok();
        WITH_FG.store(switch(with_fg.as_deref(), true), Ordering::Relaxed);
        // The same parse and range as `set_reach` (F10 and settings.ini), so
        // an environment value of 2.5, 3 or 4 deg is the reach used.
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_MAX_DEG")
            && let Some(limit) = parse_reach_env(&v)
        {
            if limit >= 2.0 && ngx_requested() {
                tracing::info!(
                    max_deg = limit,
                    "frame warp: LARP_FRAME_WARP_MAX_DEG at 2.0 deg or more; the latewarp DLL leaves its single-pass gather there"
                );
            }
            MAX_DEG_BITS.store(limit.to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_INPUT_DELAY_MS")
            && let Ok(ms) = v.trim().parse::<f32>()
            && ms.is_finite()
        {
            INPUT_DELAY_MS_BITS.store(ms.clamp(0.0, 50.0).to_bits(), Ordering::Relaxed);
        }
        let orbit = std::env::var("LARP_FRAME_WARP_ORBIT").ok();
        let pitch = std::env::var("LARP_FRAME_WARP_PITCH").ok();
        let tuning = CameraTuning::parse(orbit.as_deref(), pitch.as_deref());
        tracing::info!(
            with_fg = WITH_FG.load(Ordering::Relaxed),
            fg_field = fg_field(),
            orbit = tuning.orbit,
            stick_pitch = tuning.stick_pitch,
            edge_pad = edge_pad(),
            max_deg = f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)),
            input_delay_ms = f32::from_bits(INPUT_DELAY_MS_BITS.load(Ordering::Relaxed)),
            "frame warp: effective tuning (LARP_FRAME_WARP_* overrides applied)"
        );
        tuning
    })
}

/// Selected only by the manual frame_warp entry in settings.ini.
pub fn set_mode(mode: Mode) {
    if mode != Mode::Off {
        init_from_env();
        if ngx_requested() && latewarp_dll().is_none() {
            tracing::info!(searched = %latewarp_search_description(), "NGX Latewarp unavailable, using native frame warp");
        }
    }
    let _publication = TIMING_PUBLICATION.lock().unwrap_or_else(|e| e.into_inner());
    let prev = MODE.swap(mode as u8, Ordering::AcqRel);
    if prev != mode as u8 {
        GENERATION.fetch_add(1, Ordering::AcqRel);
        tracing::info!(mode = mode.label(), "frame warp: mode changed");
        // Each frame states its own reason again; sticky failures stay.
        STATE.store(WarpState::Ready as u8, Ordering::Relaxed);
        if mode == Mode::Off {
            WARPED_FRAMES.store(0, Ordering::Relaxed);
            SKIPPED_FRAMES.store(0, Ordering::Relaxed);
            LAST_GPU_US.store(0, Ordering::Relaxed);
            LAST_AGE_MS_X10.store(0, Ordering::Relaxed);
            LAST_WARP_DEG_X100.store(0, Ordering::Relaxed);
        }
    }
}

/// Current Frame Warp mode.
#[inline]
pub fn mode() -> Mode {
    Mode::from_u8(MODE.load(Ordering::Relaxed))
}

/// Fast-path check: true when Reflex 2 Frame Warp is enabled.
#[inline]
pub fn active() -> bool {
    MODE.load(Ordering::Relaxed) != Mode::Off as u8
}

/// Presents without an interface plane before Frame Warp's inputs are let go.
const PLANE_KEPT: u32 = 600;
/// How many of them are left; 0 until the title presents such a plane.
static PLANE_LEFT: AtomicU32 = AtomicU32::new(0);

fn planes_left(left: u32, has_ui_plane: bool) -> u32 {
    if has_ui_plane { PLANE_KEPT } else { left.saturating_sub(1) }
}

/// The title presents a frame, its interface in a plane of its own or not.
pub(crate) fn note_plane(has_ui_plane: bool) {
    PLANE_LEFT.store(planes_left(PLANE_LEFT.load(Ordering::Relaxed), has_ui_plane), Ordering::Relaxed);
}

/// Whether `dlssfg::dispatched` should capture depth + camera inputs for Frame
/// Warp. A picture with the interface in it is never warped ([`direct_inputs`],
/// [`WarpPath::for_generation`]), so without a plane of its own they would be
/// copied each frame for nothing (44 MB a frame at 2560x1440, into two pairs of
/// textures).
#[inline]
pub(crate) fn wants_inputs() -> bool {
    active() && PLANE_LEFT.load(Ordering::Relaxed) != 0
}

/// Whether Frame Warp should also warp the HUDless frame when DLSS FG / MFG is on.
#[inline]
pub(crate) fn with_fg_active() -> bool {
    active() && WITH_FG.load(Ordering::Relaxed)
}

/// The optional field describes a rotation around the eye. A translated
/// view needs depth-dependent disocclusion handling and cannot use it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum WarpPath {
    Direct,
    FrameGeneration,
    RotationField,
}

impl WarpPath {
    pub(crate) fn for_generation(has_ui_plane: bool, field: bool, refused: bool) -> Option<Self> {
        if !has_ui_plane {
            return None;
        }
        match (field, refused) {
            (false, _) => Some(Self::FrameGeneration),
            (true, false) => Some(Self::RotationField),
            (true, true) => None,
        }
    }

    fn radius(self, radius: f64) -> f64 {
        if self == Self::RotationField { 0.0 } else { radius }
    }
}

/// Drain inputs even on a single-plane present. Warping a baked HUD
/// would move it with the camera. Leave an earlier FG pause reason intact.
pub(crate) fn direct_inputs<T>(has_ui_plane: bool, inputs: Option<T>) -> Option<T> {
    if !has_ui_plane && inputs.is_some() {
        note(WarpState::Ready);
        return None;
    }
    inputs
}

pub(crate) fn generation_path(has_ui_plane: bool, refused: bool) -> Option<WarpPath> {
    mfg::on_dlss_present();
    if !with_fg_active() {
        return None;
    }
    WarpPath::for_generation(has_ui_plane, fg_field(), refused)
}

/// DLSS-G bidirectional distortion field (`LARP_FRAME_WARP_FG_FIELD`, on unless
/// `0|off|false|no`). Without it DLSS-G pairs a warped picture with unwarped
/// depth and motion vectors.
fn fg_field() -> bool {
    static FIELD: OnceLock<bool> = OnceLock::new();
    *FIELD.get_or_init(|| switch(std::env::var("LARP_FRAME_WARP_FG_FIELD").ok().as_deref(), true))
}

/// Default mirrored margin per edge, in output pixels.
const DEFAULT_EDGE_PAD: u32 = 96;

fn margin_pixels(value: Option<&str>) -> u32 {
    // Output pixels per edge (96 unless set; 0 disables), aligned to whole
    // compute groups. A value that is not a whole number keeps the default.
    value
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_EDGE_PAD)
        .min(256)
        / 8
        * 8
}

fn edge_pad() -> u32 {
    static PAD: OnceLock<u32> = OnceLock::new();
    *PAD.get_or_init(|| margin_pixels(std::env::var("LARP_FRAME_WARP_EDGE_PAD").ok().as_deref()))
}

/// Snapshot of live Reflex 2 Frame Warp metrics for the expanded F9 overlay.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OverlayStats {
    /// Why the last frame was (not) warped.
    pub(crate) state: WarpState,
    /// `LARP_FRAME_WARP_WITH_FG` (distinguishes the reasons for [`WarpState::BlockedByFg`]).
    pub(crate) with_fg: bool,
    pub(crate) gpu_us: u64,
    pub(crate) age_ms: f32,
    pub(crate) warp_deg: f32,
}

impl OverlayStats {
    fn now() -> Self {
        Self {
            state: current_state(),
            with_fg: WITH_FG.load(Ordering::Relaxed),
            gpu_us: u64::from(LAST_GPU_US.load(Ordering::Relaxed)),
            age_ms: LAST_AGE_MS_X10.load(Ordering::Relaxed) as f32 / 10.0,
            warp_deg: LAST_WARP_DEG_X100.load(Ordering::Relaxed) as f32 / 100.0,
        }
    }

    /// The F10 status line.
    fn status(&self) -> String {
        let backend = if LAST_NGX.load(Ordering::Relaxed) { "NGX" } else { "native" };
        match self.state {
            WarpState::MissingDll => MISSING_DLL.to_owned(),
            WarpState::NgxFailed => "NVIDIA Reflex 2 unavailable: NGX feature 15 failed (see log)".to_owned(),
            WarpState::BlockedByFg if !self.with_fg => {
                "Paused: frame generation is on and LARP_FRAME_WARP_WITH_FG=0".to_owned()
            }
            WarpState::BlockedByFg => "Paused: FSR/XeSS frame generation (use DLSS or turn it off)".to_owned(),
            WarpState::FieldRefused => "Paused: DLSS-G refused the distortion field (until resize)".to_owned(),
            WarpState::Stretched => "Paused: picture stretched to the window".to_owned(),
            WarpState::CalibratingMouse => "Frame Warp (calibrating mouse...)".to_owned(),
            WarpState::Ready => "Frame Warp ready (warps while the camera turns)".to_owned(),
            WarpState::Active if self.gpu_us > 0 => format!(
                "Frame Warp ({backend}) | {} us GPU | input age {:.1} ms | {:.2} deg",
                self.gpu_us, self.age_ms, self.warp_deg
            ),
            WarpState::Active => format!("Frame Warp ({backend})"),
        }
    }
}

/// Lock-free live snapshot for the expanded overlay (`None` when Frame Warp is Off).
#[inline]
pub(crate) fn overlay_stats() -> Option<OverlayStats> {
    if !active() {
        return None;
    }
    Some(OverlayStats::now())
}

/// Live status string for the in-game F10 menu.
pub fn status() -> String {
    overlay_stats().map(|s| s.status()).unwrap_or_default()
}

// ============================================================================
// 1. Live Raw Mouse + Controller Input Tracker & Online Camera Calibration
// ============================================================================

/// Fixed-point scale for integrated controller stick units (`sx * dt`, 1e-6 precision).
const STICK_SCALE: f64 = 1_000_000.0;

/// The longest interval over which one poll can stand for the held stick.
const STICK_FRESH_NS: u64 = 50_000_000;

static EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn now_ns() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Snapshot of consumed raw mouse + stick totals captured right beside a frame's
/// camera in `dlssfg::dispatched()`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ConsumedInput {
    mouse_ts: u64,
    stick_ts: u64,
    /// Changes when a poll seeds a new continuous run of stick reports.
    stick_epoch: u64,
    scale: [f64; 2],
    generation: u64,
    first: bool,
    vehicle: bool,
    frame_ns: u64,
    pub(crate) mouse_x: i64,
    pub(crate) mouse_y: i64,
    pub(crate) stick_x: i64,
    pub(crate) stick_y: i64,
}

/// Snapshot both axes and both devices under one lock at viewport capture.
pub(crate) fn snapshot_consumed() -> ConsumedInput {
    if !active() {
        return ConsumedInput::default();
    }
    let tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    ConsumedInput {
        generation: GENERATION.load(Ordering::Acquire),
        first: FIRST_PERSON.load(Ordering::Relaxed),
        vehicle: VEHICLE.load(Ordering::Relaxed),
        frame_ns: now_ns(),
        ..tracker.consumed
    }
}

/// Called from `larp-hle::mouselook`'s dedicated raw-input thread on every `WM_INPUT`
/// mouse motion event while the mouse is captured and look is unlocked.
#[inline]
pub fn record_mouse_counts(dx: i32, dy: i32) {
    if !active() || (dx == 0 && dy == 0) || look_locked() {
        return;
    }
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    let (x, y) = tracker.live_mouse;
    tracker.push_mouse(now_ns(), x + i64::from(dx), y + i64::from(dy));
}

pub fn mark_input_consumed(scale: [f32; 2]) {
    if active() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        tracker.consumed.scale = scale.map(f64::from);
        tracker.consume_mouse(now_ns());
    }
}

pub fn discard_mouse() {
    if active() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        if tracker.live_mouse != (tracker.consumed.mouse_x, tracker.consumed.mouse_y) {
            tracker.consume_mouse(now_ns());
            GENERATION.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// Called from `larp-hle::mouselook` when `LookInputBlock` locks or unlocks camera look.
#[inline]
pub fn set_look_locked(locked: bool) {
    if BLOCK_LOCKED.swap(locked, Ordering::AcqRel) != locked {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

/// Called from `larp-hle::modules::gameinput` while F10 settings menu or startup hold is active.
#[inline]
pub fn set_menu_locked(locked: bool) {
    if MENU_LOCKED.swap(locked, Ordering::AcqRel) != locked {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

/// Called from `larp-hle::firstperson` when switching between 1st-person and 3rd-person.
#[inline]
pub fn set_first_person(on: bool) {
    FIRST_PERSON.store(on, Ordering::Relaxed);
}

/// Called from `larp-hle::modules::gameinput` whenever a real controller state
/// is polled (`rx`, `ry` in `-1.0..=1.0`, up positive).
pub fn record_stick(rx: f32, ry: f32) {
    if !active() || look_locked() {
        return;
    }
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    if active() && !look_locked() {
        let generation = GENERATION.load(Ordering::Acquire);
        tracker.integrate_stick(now_ns(), generation, rx, ry);
    }
}

/// Radial deadzone + gentle quadratic curve for analog stick input.
fn stick_curve(rx: f32, ry: f32) -> (f64, f64) {
    const DEADZONE: f64 = 0.12;
    let x = f64::from(rx);
    let y = f64::from(ry);
    let mag = (x * x + y * y).sqrt();
    if mag <= DEADZONE || !mag.is_finite() {
        return (0.0, 0.0);
    }
    let norm = ((mag - DEADZONE) / (1.0 - DEADZONE)).min(1.0);
    let shaped = norm * (0.45 + 0.55 * norm);
    let scale = shaped / mag;
    (x * scale, y * scale)
}

/// Median-window online axis calibrator with trust gate (ported from
/// `chasmlol/reflex2-framewarp-reshade`).
const CAL_WINDOW: usize = 15;
const CAL_MIN_SAMPLES: usize = 8;
const TRUST_MOST: i32 = 24;
const TRUST_ON: i32 = 10;
const TRUST_CUT: i32 = 3;

#[derive(Clone, Debug)]
pub(crate) struct AxisCalibrator {
    /// Learned radians per input unit (signed: automatically captures axis sign & Y-invert).
    per_unit: f64,
    known: bool,
    window: [f64; CAL_WINDOW],
    count: usize,
    next: usize,
    trust: i32,
    /// The weight the scale is used at (0 to 1): the trust's smoothstep, eased
    /// so trust won and lost a frame at a time does not shake the prediction
    /// (tomk134/vodka-fw Build 21).
    eased: f64,
    min_delta: f64,
    max_delta: f64,
    min_abs_per_unit: f64,
}

impl AxisCalibrator {
    fn new(min_delta: f64, max_delta: f64, min_abs_per_unit: f64) -> Self {
        Self {
            per_unit: 0.0,
            known: false,
            window: [0.0; CAL_WINDOW],
            count: 0,
            next: 0,
            trust: 0,
            eased: 0.0,
            min_delta,
            max_delta,
            min_abs_per_unit,
        }
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn is_trusted(&self) -> bool {
        self.known && self.trust >= TRUST_ON
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn per_unit(&self) -> f64 {
        if self.is_trusted() { self.per_unit } else { 0.0 }
    }

    fn reset(&mut self) {
        *self = Self::new(self.min_delta, self.max_delta, self.min_abs_per_unit);
    }

    fn observe_mouse(&mut self, delta: f64, angle: f64, scale: f64, old: f64) {
        if (delta != 0.0 || self.known) && scale.is_finite() && scale.abs() >= self.min_abs_per_unit
            && (!self.known || (scale - old).abs() > 0.04 * old.abs())
        {
            self.reset();
            self.per_unit = scale;
            self.known = true;
            self.trust = 5;
        }
        self.measure(delta, angle);
    }

    fn weighted_scale(&self) -> f64 {
        if !self.known { return 0.0; }
        self.per_unit * self.eased
    }

    /// Updates calibration from one observed frame transition (`delta` input units
    /// produced `angle` radians of camera rotation), then eases the weight
    /// toward the trust's smoothstep: halfway down, 35% up per frame.
    pub(crate) fn measure(&mut self, delta: f64, angle: f64) {
        self.judge(delta, angle);
        let weight = (self.trust as f64 / TRUST_ON as f64).clamp(0.0, 1.0);
        let weight = weight * weight * (3.0 - 2.0 * weight);
        self.eased += (weight - self.eased) * if weight < self.eased { 0.5 } else { 0.35 };
    }

    fn judge(&mut self, delta: f64, angle: f64) {
        if delta.abs() < 1e-9 {
            // Camera turned on its own (cutscene, auto-center, vehicle, smoothing tail).
            if angle.abs() > 0.01 {
                self.trust = (self.trust - TRUST_CUT).max(0);
            }
            return;
        }
        if self.known {
            let told = self.per_unit * delta;
            let off = (angle - told).abs();
            // Tolerance: up to 1.5 units + 20% of predicted turn (allows minor frame jitter
            // while rejecting wrong sensitivity, ADS zoom changes, or heavy 3P lag).
            let tol = (1.5 * self.per_unit.abs()).min(0.0025) + 0.20 * told.abs();
            if off <= tol {
                self.trust = (self.trust + 1).min(TRUST_MOST);
            } else {
                self.trust = (self.trust - TRUST_CUT).max(0);
            }
        }
        if delta.abs() < self.min_delta || delta.abs() > self.max_delta {
            return;
        }
        self.window[self.next] = angle / delta;
        self.next = (self.next + 1) % CAL_WINDOW;
        self.count = (self.count + 1).min(CAL_WINDOW);
        if self.count < CAL_MIN_SAMPLES {
            return;
        }
        let mut sorted = [0.0f64; CAL_WINDOW];
        sorted[..self.count].copy_from_slice(&self.window[..self.count]);
        sorted[..self.count].sort_by(f64::total_cmp);
        let middle = sorted[self.count / 2];
        let agree = sorted[..self.count]
            .iter()
            .filter(|&&v| (v - middle).abs() <= 0.15 * middle.abs())
            .count();
        if middle.abs() >= self.min_abs_per_unit && agree * 10 >= self.count * 6 {
            // A smoothed camera can lag input by several frames. Do not let
            // that transient reverse a known mouse axis or amplify it wildly.
            if self.known && self.min_delta >= 1.0 && !(0.15..=3.0).contains(&(middle / self.per_unit)) {
                return;
            }
            self.per_unit = middle;
            self.known = true;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct MouseSample {
    ts_ns: u64,
    x: i64,
    y: i64,
}

struct PoseTracker {
    tuning: CameraTuning,
    consumed: ConsumedInput,
    live_mouse: (i64, i64),
    correction: [f64; 2],
    orbit: Orbit,
    latest: Option<(View, ConsumedInput)>,
    budget: f64,
    mouse_history: VecDeque<MouseSample>,
    stick_generation: u64,
    stick_rx: f32,
    stick_ry: f32,
    /// Online calibrators for raw mouse counts (yaw from dx, pitch from dy).
    mouse_yaw: AxisCalibrator,
    mouse_pitch: AxisCalibrator,
    /// The title's own camera turn rate (radians/s, right and up), smoothed
    /// the more the slower it turns, and when it was last measured. The stick
    /// is predicted from it: the title eases and accelerates its stick camera
    /// in ways no fixed stick gain follows (tomk134/vodka-fw Build 21).
    cam_rate: [f64; 2],
    cam_rate_ns: u64,
    /// Smoothed time between rendered frames (seconds, 0 before the first).
    frame_s: f64,
    /// Mean shaped stick deflection over the last frame (right and up).
    stick_mean: [f64; 2],
    /// Non-zero (`+1.0` or `-1.0`) when a stick reversal happened while camera
    /// inertia was still carrying the old direction; suppresses that old camera
    /// sign across consecutive frames until the camera reverses or stick stops.
    suppressed_cam_sign: [f64; 2],
    /// Smoothed time from a frame's consumed input to its warp (seconds, 0
    /// before the first), which the prediction is normalized to.
    span: f64,
    /// Previous real rendered camera & its consumed input snapshot.
    prev_view: Option<View>,
    prev_consumed: Option<ConsumedInput>,
}

impl PoseTracker {
    fn new(tuning: CameraTuning) -> Self {
        Self {
            tuning,
            consumed: ConsumedInput::default(),
            live_mouse: (0, 0),
            correction: [0.0; 2],
            orbit: Orbit::default(),
            latest: None,
            budget: 0.7,
            mouse_history: VecDeque::with_capacity(512),
            stick_generation: 0,
            stick_rx: 0.0,
            stick_ry: 0.0,
            mouse_yaw: AxisCalibrator::new(6.0, 4000.0, 2e-5),
            mouse_pitch: AxisCalibrator::new(6.0, 4000.0, 2e-5),
            cam_rate: [0.0; 2],
            cam_rate_ns: 0,
            frame_s: 0.0,
            stick_mean: [0.0; 2],
            suppressed_cam_sign: [0.0; 2],
            span: 0.0,
            prev_view: None,
            prev_consumed: None,
        }
    }

    fn consume_mouse(&mut self, ts: u64) {
        (self.consumed.mouse_x, self.consumed.mouse_y) = self.live_mouse;
        self.consumed.mouse_ts = ts;
    }

    fn push_mouse(&mut self, ts_ns: u64, x: i64, y: i64) {
        self.live_mouse = (x, y);
        if self.mouse_history.len() >= 512 {
            self.mouse_history.pop_front();
        }
        self.mouse_history.push_back(MouseSample { ts_ns, x, y });
    }

    fn live_mouse_at(&self, target: u64, base: ConsumedInput) -> (i64, i64) {
        self.mouse_history.iter().rev()
            .find(|s| s.ts_ns <= target && s.ts_ns > base.mouse_ts)
            .map_or((base.mouse_x, base.mouse_y), |s| (s.x, s.y))
    }

    /// The previous report holds until this poll. POSE owns the timestamp,
    /// direction and both cumulative totals, so a snapshot sees them together.
    fn integrate_stick(&mut self, ts_ns: u64, generation: u64, rx: f32, ry: f32) {
        let prev_ts = self.consumed.stick_ts;
        if ts_ns == 0 || ts_ns < prev_ts {
            return;
        }
        let elapsed = ts_ns - prev_ts;
        if prev_ts == 0 || generation != self.stick_generation || elapsed > STICK_FRESH_NS {
            // Never charge the old direction across a pause or a look lock.
            self.consumed.stick_epoch = self.consumed.stick_epoch.wrapping_add(1);
        } else if elapsed != 0 {
            let dt = elapsed as f64 * 1e-9;
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            self.consumed.stick_x += (sx * dt * STICK_SCALE).round() as i64;
            self.consumed.stick_y += (sy * dt * STICK_SCALE).round() as i64;
        }
        self.consumed.stick_ts = ts_ns;
        self.stick_generation = generation;
        self.stick_rx = rx;
        self.stick_ry = ry;
    }

    /// Forgets everything learned from the camera's recent motion. Unlike
    /// tomk134's build, this also clears the stick velocity, frame time and
    /// warp timing estimates, so a missed present or camera cut never lets a
    /// stale rate lead the next frame.
    fn reset_prediction(&mut self) {
        self.orbit = Orbit::default();
        self.correction = [0.0; 2];
        self.cam_rate = [0.0; 2];
        self.cam_rate_ns = 0;
        self.frame_s = 0.0;
        self.stick_mean = [0.0; 2];
        self.suppressed_cam_sign = [0.0; 2];
        self.span = 0.0;
        self.mouse_history.clear();
        for a in [&mut self.mouse_yaw, &mut self.mouse_pitch] {
            a.reset();
        }
    }

    /// The mouse's turn rate (radians/s) from its last reports up to `cutoff`:
    /// over as many as make 16 counts and at least 8 ms, back to 150 ms, so a
    /// slow pan (a count every few milliseconds) reads as evenly as a fast one.
    /// `None` once the reports have stopped (adapted from tomk134/vodka-fw Build 21).
    fn mouse_rate(&self, cutoff: u64) -> Option<[f64; 2]> {
        let mut iter = self.mouse_history.iter().rev().skip_while(|s| s.ts_ns > cutoff);
        let last = iter.next()?;
        let gap = cutoff.saturating_sub(last.ts_ns);
        if gap >= 80_000_000 {
            return None;
        }
        let mut first = last;
        let mut reports = 0u64;
        for s in iter {
            let span = last.ts_ns.saturating_sub(s.ts_ns);
            if span > 150_000_000 {
                break;
            }
            first = s;
            reports += 1;
            let travel = ((last.x - s.x) as f64).hypot((last.y - s.y) as f64);
            if travel >= 16.0 && span >= 8_000_000 {
                break;
            }
        }
        let span = last.ts_ns.saturating_sub(first.ts_ns);
        if reports == 0 || span < 8_000_000 {
            return None;
        }
        // Stopped: nothing for three report intervals (at least 12 ms).
        if gap > (3 * span / reports).max(12_000_000) {
            return None;
        }
        let counts = [(last.x - first.x) as f64, (last.y - first.y) as f64];
        if counts == [0.0; 2] {
            return None;
        }
        let seconds = span.max(cutoff.saturating_sub(first.ts_ns).saturating_sub(2_000_000)) as f64 * 1e-9;
        Some([
            self.mouse_yaw.weighted_scale() * counts[0] / seconds,
            self.mouse_pitch.weighted_scale() * counts[1] / seconds,
        ])
    }

    /// The stick's turn rate (radians/s): the title camera's own last measured
    /// rate, scaled per axis by how the stick is held now against its mean over
    /// that frame. An axis released, reversed or barely held predicts nothing;
    /// one pushed further predicts up to 25% more. A stick report older than
    /// 50 ms or a camera rate older than 150 ms predicts nothing.
    fn stick_rate(&self, now: u64) -> [f64; 2] {
        if self.consumed.stick_ts == 0
            || now.saturating_sub(self.consumed.stick_ts) >= STICK_FRESH_NS
            || self.cam_rate_ns == 0
            || now.saturating_sub(self.cam_rate_ns) >= 150_000_000
        {
            return [0.0; 2];
        }
        let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
        let held = |now: f64, mean: f64| {
            if mean.abs() < 0.02 || now * mean <= 0.0 { 0.0 } else { (now / mean).min(1.25) }
        };
        let rate = [
            self.cam_rate[0] * held(sx, self.stick_mean[0]),
            self.cam_rate[1] * held(sy, self.stick_mean[1]) * self.tuning.stick_pitch,
        ];
        let part = slow_fade(rate[0].hypot(rate[1]));
        rate.map(|r| r * part)
    }

    fn missed_present(&mut self) {
        self.prev_view = None;
        self.prev_consumed = None;
        self.latest = None;
        self.reset_prediction();
    }

    fn predict(&mut self, view: &View, c: ConsumedInput, now: u64, delay: u64, reset: bool) -> Prediction {
        let prev = self.prev_view.zip(self.prev_consumed);
        self.prev_view = Some(*view);
        self.prev_consumed = Some(c);
        let Some((v, p)) = prev else { return Prediction::default() };
        let (yaw, pitch, jump) = observed_camera_delta(&v, view);
        let dt = c.frame_ns.saturating_sub(p.frame_ns);
        if reset || !c.compatible(p) || dt == 0 || dt > 120_000_000
            || yaw.hypot(pitch) > 0.61 || jump > 6.0 || (v.fov - view.fov).abs() > 0.12
            || dot3(axis(&v, 1), axis(view, 1)) < 0.9
        {
            self.reset_prediction();
            return Prediction::default();
        }
        let mouse = [(c.mouse_x - p.mouse_x) as f64, (c.mouse_y - p.mouse_y) as f64];
        let stick = [(c.stick_x - p.stick_x) as f64 / STICK_SCALE, (c.stick_y - p.stick_y) as f64 / STICK_SCALE];
        let observed = [yaw, pitch];
        let error = [yaw - self.correction[0], pitch - self.correction[1]];
        if stick == [0.0; 2] {
            self.mouse_yaw.observe_mouse(mouse[0], yaw, c.scale[0], p.scale[0]);
            self.mouse_pitch.observe_mouse(mouse[1], pitch, c.scale[1], p.scale[1]);
        }
        // The title camera's own turn rate. A slow pan is smoothed over about a
        // quarter second and a fast turn over about a frame: a rate's
        // unevenness is all there is to see on a slow pan, while a fast
        // turn's start and stop must be followed.
        let seconds = dt as f64 * 1e-9;
        self.frame_s = if self.frame_s == 0.0 { seconds } else { self.frame_s + (seconds - self.frame_s) * 0.1 };
        let frame_s = self.frame_s.max(1e-4);
        let seen = [yaw / frame_s, pitch / frame_s];
        let fresh = self.cam_rate_ns != 0 && now.saturating_sub(self.cam_rate_ns) < 150_000_000;
        let speed = seen[0].hypot(seen[1]).max(self.cam_rate[0].hypot(self.cam_rate[1])).to_degrees();
        let quick = ((speed - 4.0) / 36.0).clamp(0.0, 1.0);
        let follow = if fresh { 1.0 - (-seconds / (0.27 - 0.233 * quick)).exp() } else { 1.0 };
        let prev_stick_mean = self.stick_mean;
        // A frame can span two polls one time and three the next. Only the
        // mean uses report time. Camera motion still uses the frame interval.
        let continuous = c.stick_epoch == p.stick_epoch && p.stick_ts != 0;
        let sampled = continuous && c.stick_ts > p.stick_ts;
        let unchanged = continuous && c.stick_ts == p.stick_ts && stick == [0.0; 2]
            && now.saturating_sub(c.stick_ts) < STICK_FRESH_NS;
        let new_stick_mean = if sampled {
            let stick_s = (c.stick_ts - p.stick_ts) as f64 * 1e-9;
            stick.map(|axis| axis / stick_s)
        } else if unchanged {
            // No new integral is not a release. Keep the last direction for
            // reversal suppression, but do not extrapolate it again below.
            prev_stick_mean
        } else if p.stick_ts == 0 && c.stick_ts == 0 {
            stick.map(|axis| axis / seconds)
        } else {
            // First poll, regressed clock, stale report or a broken span.
            [0.0; 2]
        };
        for i in 0..2 {
            let stick_reversed = prev_stick_mean[i] * new_stick_mean[i] < 0.0;
            if self.suppressed_cam_sign[i] != 0.0 {
                if new_stick_mean[i].abs() < 0.02 || stick_reversed {
                    self.suppressed_cam_sign[i] = 0.0;
                } else if seen[i] * self.suppressed_cam_sign[i] > 0.0 || (unchanged && seen[i] == 0.0) {
                    // Camera inertia is still turning in the old pre-reversal
                    // direction; keep velocity suppressed across consecutive frames.
                    self.cam_rate[i] = 0.0;
                    continue;
                } else {
                    self.suppressed_cam_sign[i] = 0.0;
                    self.cam_rate[i] = seen[i];
                    continue;
                }
            }
            if self.cam_rate[i] * seen[i] < 0.0 {
                // Camera reversed direction on this axis: snap immediately instead of
                // letting the opposite-sign EMA lead in the old direction.
                self.cam_rate[i] = seen[i];
            } else if stick_reversed {
                // Stick reversed while camera inertia still carries the old sign:
                // suppress that old direction until the camera actually reverses.
                let old_sign = if self.cam_rate[i] != 0.0 {
                    self.cam_rate[i].signum()
                } else if seen[i] != 0.0 {
                    seen[i].signum()
                } else {
                    0.0
                };
                self.suppressed_cam_sign[i] = old_sign;
                self.cam_rate[i] = 0.0;
            } else {
                self.cam_rate[i] += (seen[i] - self.cam_rate[i]) * follow;
            }
        }
        self.cam_rate_ns = now;
        self.stick_mean = new_stick_mean;
        let input_turn = mouse != [0.0; 2] || stick != [0.0; 2];
        if !c.first && !c.vehicle {
            self.orbit.observe(&v, view, input_turn);
        }
        // Prefer a newer validated viewport if the render thread has advanced.
        // Its consumed watermark replaces the old one for the residual only.
        let newer = self.latest.filter(|(n, b)| {
            let (x, y, d) = observed_camera_delta(view, n);
            delay == 0 && b.compatible(c) && b.frame_ns > c.frame_ns && b.frame_ns <= now
                && b.frame_ns - c.frame_ns < 55_000_000 && (n.fov - view.fov).abs() < 0.015
                && (b.mouse_x != c.mouse_x || b.mouse_y != c.mouse_y || b.stick_x != c.stick_x || b.stick_y != c.stick_y)
                && x.hypot(y) < 0.15 && d < 0.6 && dot3(axis(n, 1), axis(view, 1)) > 0.99
        });
        let (base, b) = newer.unwrap_or((*view, c));
        let (lx, ly, _) = observed_camera_delta(view, &base);
        let (mx, my) = if delay == 0 { self.live_mouse } else { self.live_mouse_at(now.saturating_sub(delay), b) };
        let remaining = [(mx - b.mouse_x) as f64, (my - b.mouse_y) as f64];
        // Unconsumed polls plus the held stick's extrapolation: whether the
        // stick still drives the camera, not how far it turns it.
        let mut pad = [(self.consumed.stick_x - b.stick_x) as f64 / STICK_SCALE,
                       (self.consumed.stick_y - b.stick_y) as f64 / STICK_SCALE];
        let elapsed = now.saturating_sub(self.consumed.stick_ts);
        if self.consumed.stick_ts != 0 && elapsed < STICK_FRESH_NS {
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            let seconds = elapsed.min(35_000_000) as f64 * 1e-9;
            pad[0] += sx * seconds;
            pad[1] += sy * seconds;
        }
        let use_mouse = remaining != [0.0; 2] || (pad == [0.0; 2]
            && (mouse != [0.0; 2] || (stick == [0.0; 2] && b.mouse_ts >= b.stick_ts)));
        let ts = if use_mouse { b.mouse_ts } else { b.stick_ts };
        // The warp runs a few milliseconds earlier or later after the frame's
        // input from one frame to the next while frames are shown at an even
        // pace: predict the turn of the smoothed, even time.
        let consumed = if use_mouse { c.mouse_ts } else { c.stick_ts };
        let span = now.saturating_sub(consumed) as f64 * 1e-9;
        let mut even = 1.0;
        if consumed > 0 && span > 0.002 && span < 0.1 {
            self.span = if self.span == 0.0 { span } else { self.span + (span - self.span) * 0.08 };
            even = (self.span / span).clamp(0.6, 1.6);
        }
        let mut raw = [lx, ly];
        let valid = if use_mouse {
            // A stationary camera with an unchanged mouse tick needs only
            // the current anchor for the first post-capture flick.
            let start = if p.mouse_ts == b.mouse_ts && observed == [0.0; 2] { b } else { p };
            pose::anchors_valid(start, b, self.consumed.mouse_ts.max(b.mouse_ts), now)
        } else {
            ts > 0 && now.saturating_sub(ts) < 100_000_000
        };
        if valid {
            // The even time from the input this is predicted from (this frame's
            // or a newer frame's) to the warp.
            let whole = if self.span > 0.0 { self.span } else { span.min(0.1) };
            let reach = if span > 0.0 {
                whole * (now.saturating_sub(ts) as f64 * 1e-9 / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let turn = if use_mouse {
                // Many counts are the turn itself. A few are one count more or
                // less from frame to frame, a large part of a slow pan's step:
                // there the turn is the mouse's rate over the even time.
                let cutoff = now.saturating_sub(delay);
                let rate = self.mouse_rate(cutoff).unwrap_or([0.0; 2]);
                let phase = pose::phase(&self.mouse_history, cutoff);
                let scale = [self.mouse_yaw.weighted_scale(), self.mouse_pitch.weighted_scale()];
                let turn: [f64; 2] = std::array::from_fn(|i| {
                    let late = pose::mouse_lead(remaining[i], scale[i], even, rate[i] * reach, phase[i]);
                    pose::residual(late, observed[i], b.mouse_ts == p.mouse_ts && mouse == [0.0; 2])
                });
                let part = if reach > 0.0 { slow_fade(turn[0].hypot(turn[1]) / reach) } else { 1.0 };
                turn.map(|t| t * part)
            } else if pad != [0.0; 2] && sampled && self.consumed.stick_epoch == c.stick_epoch {
                self.stick_rate(now).map(|r| r * reach)
            } else {
                [0.0; 2]
            };
            for i in 0..2 {
                raw[i] += turn[i];
            }
        }
        // Reduce the spatial budget at longer native frame intervals. Smooth
        // changes to the correction, never the underlying rendered camera.
        let response = if c.first { 0.006 } else if c.vehicle { 0.022 } else { 0.013 };
        let alpha = 1.0 - (-seconds / response).exp();
        let time_gain = (0.0167 / seconds).clamp(0.45, 1.0);
        self.budget += (time_gain - self.budget) * 0.2;
        let profile = if c.first { 1.0 } else if c.vehicle { 0.36 } else { 0.68 };
        let zoom = (view.fov as f64 / 0.95).clamp(0.45, 1.0);
        let limit = (f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)) as f64).to_radians()
            * profile * self.budget * zoom;
        let goal = radial_clamp(raw, limit);
        for i in 0..2 {
            let old = self.correction[i];
            let weight = if old * goal[i] < 0.0 || goal[i] == 0.0 { alpha.max(0.88) } else { alpha };
            self.correction[i] += (goal[i] - old) * weight;
        }
        let mag = self.correction[0].hypot(self.correction[1]);
        if mag > limit {
            self.correction = self.correction.map(|x| x * limit / mag);
        }
        // The stick needs no calibration. The mouse does, until its scale is
        // known and held.
        let trusted = newer.is_some() || !use_mouse
            || [&self.mouse_yaw, &self.mouse_pitch].iter().any(|a| a.known && a.eased > 0.05);
        // First-person motion uses positional lead instead of an orbit pivot.
        let translation = if c.first && !c.vehicle {
            pose::translation(&v, view, now.saturating_sub(c.frame_ns), dt)
        } else {
            [0.0; 3]
        };
        Prediction {
            translation, previous_stamp: p.frame_ns, turn: self.correction,
            radius: self.orbit.effective() * self.tuning.orbit, trusted,
            // Only a mouse that has ever moved can be calibrating.
            calibrating: !trusted && !self.mouse_history.is_empty(),
            age_ms: if ts == 0 { 0.0 } else { (now.saturating_sub(ts) as f64 * 1e-6).min(100.0) },
            observed, error, raw, newer: newer.is_some() }
    }
}

impl ConsumedInput {
    fn compatible(self, other: Self) -> bool {
        self.generation == other.generation && self.first == other.first && self.vehicle == other.vehicle
    }
}

pub(crate) fn clear_view() {
    if let Some(tracker) = POSE.0.get() {
        tracker.lock().unwrap_or_else(|e| e.into_inner()).latest = None;
    }
}

pub(crate) fn publish_view(view: Option<View>, c: ConsumedInput) {
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    tracker.latest = view.map(|v| (v, c));
}

/// A submitted miss reached presentation. An abandoned recording or an
/// earlier miss superseded on the same present does not take this path.
pub(crate) fn missed_present() {
    POSE.lock().unwrap_or_else(|e| e.into_inner()).missed_present();
}

#[derive(Default)]
struct Prediction {
    translation: [f64; 3],
    previous_stamp: u64,
    turn: [f64; 2],
    radius: f64,
    age_ms: f64,
    trusted: bool,
    /// Mouse input in use, its scale not yet known.
    calibrating: bool,
    observed: [f64; 2],
    error: [f64; 2],
    raw: [f64; 2],
    newer: bool,
}

/// The part of a predicted turn that is made, by its speed (radians/s): none
/// under 1 deg/s, all of it from 4 deg/s, smoothstep between. A lead that small
/// cannot be seen, and its unevenness can (tomk134/vodka-fw Build 21).
fn slow_fade(speed: f64) -> f64 {
    let t = ((speed.to_degrees() - 1.0) / 3.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn radial_clamp(turn: [f64; 2], limit: f64) -> [f64; 2] {
    let mag = turn[0].hypot(turn[1]);
    if !mag.is_finite() || mag < 1e-10 { return [0.0; 2]; }
    let angle = if ngx_available() { soft_clamp(mag, limit) } else { pose::smooth_angle(mag, limit) };
    turn.map(|x| x * angle / mag)
}

fn axis(v: &View, row: usize) -> [f64; 3] {
    std::array::from_fn(|i| v.to_world[row][i])
}

// For an orbit around a fixed pivot, position = pivot + radius * camera_back.
// Reject poorly explained translation and inconsistent radius estimates.
#[derive(Default)]
struct Orbit {
    radius: f64,
    confidence: f64,
}

impl Orbit {
    fn observe(&mut self, prev: &View, cur: &View, driven: bool) {
        let back = std::array::from_fn(|i| cur.to_world[2][i] - prev.to_world[2][i]);
        let moved = std::array::from_fn(|i| cur.to_world[3][i] - prev.to_world[3][i]);
        let angle_sq = dot3(back, back);
        if !driven || angle_sq < 0.003_f64.powi(2) {
            if dot3(moved, moved) > 0.0004 { self.confidence *= 0.65; }
            return;
        }
        let r = dot3(moved, back) / angle_sq;
        let residual = std::array::from_fn(|i| moved[i] - r * back[i]);
        if !(0.45..=6.0).contains(&r) || dot3(residual, residual) > 0.12 * dot3(moved, moved) {
            self.confidence *= 0.55;
        } else if self.confidence < 0.05 {
            self.radius = r;
            self.confidence = 0.1;
        } else if (r - self.radius).abs() > 0.35 * self.radius {
            self.confidence *= 0.5;
        } else {
            self.radius += (r - self.radius) * 0.18;
            self.confidence = (self.confidence + 0.14).min(1.0);
        }
    }

    fn effective(&self) -> f64 {
        self.radius * ((self.confidence - 0.25) / 0.75).clamp(0.0, 1.0)
    }
}

static POSE: LazyPose = LazyPose::new();

struct LazyPose(OnceLock<Mutex<PoseTracker>>);
impl LazyPose {
    const fn new() -> Self {
        Self(OnceLock::new())
    }
    fn get(&self) -> &Mutex<PoseTracker> {
        self.0.get_or_init(|| Mutex::new(PoseTracker::new(*camera_tuning())))
    }
    fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, PoseTracker>> {
        self.get().lock()
    }

}

// ============================================================================
// 2. Camera Geometry & Matrix Helpers
// ============================================================================

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Rodrigues rotation of `v` around unit axis `k` by `angle` radians.
fn rotate_axis(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = cross3(k, v);
    let kdv = dot3(k, v);
    [
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

/// Soft-knee clamp so fast flicks saturate smoothly below `limit`.
#[inline]
pub(crate) fn soft_clamp(x: f64, limit: f64) -> f64 {
    if limit <= 0.0 {
        return 0.0;
    }
    let knee = limit * 0.75;
    let a = x.abs();
    if a <= knee {
        x
    } else {
        let excess = a - knee;
        let span = limit - knee;
        let out = knee + span * (excess / (excess + span));
        out.copysign(x)
    }
}

/// Yaw around world Z and pitch from elevation, matching orbit_view.
pub(crate) fn observed_camera_delta(prev: &View, cur: &View) -> (f64, f64, f64) {
    let f_prev = [-prev.to_world[2][0], -prev.to_world[2][1], -prev.to_world[2][2]];
    let f_cur = axis(cur, 2).map(|x| -x);
    let dyaw = (f_prev[1] * f_cur[0] - f_prev[0] * f_cur[1])
        .atan2(f_prev[0] * f_cur[0] + f_prev[1] * f_cur[1]);
    let elevation = |f: [f64; 3]| f[2].atan2(f[0].hypot(f[1]));
    let dpitch = elevation(f_cur) - elevation(f_prev);
    let dx = cur.to_world[3][0] - prev.to_world[3][0];
    let dy = cur.to_world[3][1] - prev.to_world[3][1];
    let dz = cur.to_world[3][2] - prev.to_world[3][2];
    (dyaw, dpitch, (dx * dx + dy * dy + dz * dz).sqrt())
}

/// Builds a target [`View`] rotated from `rendered` by `(yaw_right_rad, pitch_up_rad)`.
#[cfg(test)]
fn build_target_view(rendered: &View, yaw: f64, pitch: f64) -> View {
    orbit_view(rendered, yaw, pitch, 0.0)
}

fn orbit_view(rendered: &View, yaw_right_rad: f64, pitch_up_rad: f64, radius: f64) -> View {
    let right0 = [rendered.to_world[0][0], rendered.to_world[0][1], rendered.to_world[0][2]];
    let back0 = [rendered.to_world[2][0], rendered.to_world[2][1], rendered.to_world[2][2]];
    let fwd0 = [-back0[0], -back0[1], -back0[2]];
    let pos0 = [rendered.to_world[3][0], rendered.to_world[3][1], rendered.to_world[3][2]];

    let w_up = [0.0, 0.0, 1.0]; // Z-up even at steep pitch.
    let yaw_angle = -yaw_right_rad;
    let right1 = norm3(rotate_axis(right0, w_up, yaw_angle));
    let fwd1 = norm3(rotate_axis(fwd0, w_up, yaw_angle));

    let cur_pitch = dot3(fwd1, w_up).clamp(-1.0, 1.0).asin();
    const MAX_PITCH: f64 = 1.48;
    let bound = MAX_PITCH.max(cur_pitch.abs());
    let clamped_dp = (cur_pitch + pitch_up_rad).clamp(-bound, bound) - cur_pitch;

    let fwd2 = norm3(rotate_axis(fwd1, right1, clamped_dp));
    let up2 = norm3(cross3(right1, fwd2));
    let right2 = norm3(cross3(fwd2, up2));
    let back2 = [-fwd2[0], -fwd2[1], -fwd2[2]];

    // Keep the inferred pivot stationary. Bound translation at 5 cm even
    // if a noisy radius estimate coincides with a fast turn.
    let shift = std::array::from_fn(|i| radius * (back2[i] - back0[i]));
    let gain = 0.05 / dot3(shift, shift).sqrt().max(0.05);
    let pos0 = std::array::from_fn(|i| pos0[i] + gain * shift[i]);
    let to_world = [
        [right2[0], right2[1], right2[2], 0.0],
        [up2[0], up2[1], up2[2], 0.0],
        [back2[0], back2[1], back2[2], 0.0],
        [pos0[0], pos0[1], pos0[2], 1.0],
    ];
    let from_world = [
        [right2[0], up2[0], back2[0], 0.0],
        [right2[1], up2[1], back2[1], 0.0],
        [right2[2], up2[2], back2[2], 0.0],
        [-dot3(pos0, right2), -dot3(pos0, up2), -dot3(pos0, back2), 1.0],
    ];
    View {
        to_world,
        from_world,
        to_clip: rendered.to_clip,
        from_clip: rendered.from_clip,
        near: rendered.near,
        far: rendered.far,
        fov: rendered.fov,
        aspect: rendered.aspect,
    }
}

// ============================================================================
// 3. NVIDIA Reflex 2 (`nvngx_latewarp.dll`) Discovery & Direct NGX Backend
// ============================================================================

/// NVIDIA's over-the-air NGX models folder, searched last, with up to 3 subfolders below it.
const LATEWARP_OTA_ROOT: &str = r"C:\ProgramData\NVIDIA\NGX\models\latewarp";

/// Folders searched for `nvngx_latewarp.dll`, in order, before the OTA folder:
/// `LARP_LATEWARP_PATH`, `LARP_DLSS_PATH`, `LARP_STREAMLINE_DIR`, then the
/// executable's folder and its `dlss/` and `streamline/` subfolders.
fn latewarp_candidate_dirs() -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for var in ["LARP_LATEWARP_PATH", "LARP_DLSS_PATH", "LARP_STREAMLINE_DIR"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.to_path_buf());
        candidates.push(dir.join("reflex2"));
        candidates.push(dir.join("dlss"));
        candidates.push(dir.join("streamline"));
    }
    candidates
}

/// Every location searched, for the native fallback message.
fn latewarp_search_description() -> String {
    search_description_for(&latewarp_candidate_dirs())
}

fn search_description_for(candidates: &[PathBuf]) -> String {
    let mut parts: Vec<String> = candidates.iter().map(|d| d.display().to_string()).collect();
    parts.push(format!("{LATEWARP_OTA_ROOT} (and up to 3 subfolders)"));
    parts.join("; ")
}

/// A candidate may name the folder holding the DLL or, for the env vars, the DLL itself.
fn dll_in(candidate: &Path) -> Option<PathBuf> {
    if candidate.is_file()
        && candidate
            .file_name()
            .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case("nvngx_latewarp.dll"))
    {
        return Some(candidate.to_path_buf());
    }
    let dll = candidate.join("nvngx_latewarp.dll");
    dll.is_file().then_some(dll)
}

/// Searches standard VODKA and NVIDIA NGX folders for `nvngx_latewarp.dll`.
/// Only looks; never downloads or copies the DLL (it is not redistributable).
pub fn latewarp_dll_path() -> Option<PathBuf> {
    latewarp_dll().map(Path::to_path_buf)
}

fn latewarp_dll() -> Option<&'static Path> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            for candidate in &latewarp_candidate_dirs() {
                if let Some(dll) = dll_in(candidate) {
                    return Some(dll);
                }
            }
            if let Some(found) = find_file_recursive(Path::new(LATEWARP_OTA_ROOT), "nvngx_latewarp.dll", 4) {
                return Some(found);
            }
            None
        })
        .as_deref()
}

fn find_file_recursive(dir: &Path, target: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 || !dir.is_dir() {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.file_name()
                .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(target))
        {
            return Some(p);
        }
        if p.is_dir()
            && let Some(hit) = find_file_recursive(&p, target, max_depth - 1)
        {
            return Some(hit);
        }
    }
    None
}

/// Directory containing `nvngx_latewarp.dll`, used by `dlss::prepare` to add it
/// to NGX's `CommonInfo.PathListInfo`.
pub(crate) fn latewarp_search_dir() -> Option<String> {
    if !active() || !ngx_requested() { return None; }
    latewarp_dll_path().and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
}

// Both paths allocate the same NGX parameters. Distinguish allocation
// failure from unsupported margin layouts before considering a fallback.
fn init_backend<T>(
    dll: Option<&Path>,
    failed: &AtomicBool,
    allocate: impl FnOnce(&Path) -> Option<T>,
) -> Option<T> {
    let state = allocate(dll?);
    if state.is_none() {
        failed.store(true, Ordering::Relaxed);
    }
    state
}

// ============================================================================
// 4. GPU Timestamp Timer & Frame Warp Engine
// ============================================================================

// Exactly one query pair can be in flight. The list holds a unique ticket
// and the engine owns the slot. Dropping a list never locks the engine.
#[derive(Debug, PartialEq, Eq)]
enum Gate<F> {
    Reserved,
    Private { owner: F, sent: u64 },
    Direct { before: u64 },
    Sealed(u64),
    Quarantined,
}

impl<F: PartialEq> Gate<F> {
    fn private_ready(&self, fence: &F, finished: u64) -> bool {
        matches!(self, Self::Private { owner, sent }
            if owner == fence && finished != u64::MAX && finished >= *sent)
    }

    fn direct_ready(&mut self, live: bool, started: u64, finished: u64) -> bool {
        if let Self::Direct { before } = *self {
            // This is the next serialized host present. Its predecessor
            // unconditionally submitted the copy after recording the warp.
            *self = if live && started > before && started != u64::MAX {
                Self::Sealed(started)
            } else {
                // Drop/reset alone proves nothing. Only resize settlement
                // may release an unproven direct recording.
                Self::Quarantined
            };
        }
        matches!(*self, Self::Sealed(bound) if finished != u64::MAX && finished >= bound)
    }
}

struct Ticket {
    serial: u64,
    _heap: ID3D12QueryHeap,
    _readback: ID3D12Resource,
}

struct Sample<T, F> {
    ticket: Weak<T>,
    serial: u64,
    generation: u64,
    publish: bool,
    gate: Gate<F>,
}

impl<T, F: PartialEq> Sample<T, F> {
    fn abandoned(&self) -> bool {
        self.gate == Gate::Reserved && self.ticket.upgrade().is_none()
    }

    fn matches(&self, ticket: &Arc<T>, serial: u64) -> bool {
        self.serial == serial && self.ticket.as_ptr() == Arc::as_ptr(ticket) && self.gate == Gate::Reserved
    }

    fn read(self, generation: u64, read: impl FnOnce() -> Option<[u64; 2]>, freq: u64) -> Option<u32> {
        if !self.publish || self.generation != generation {
            return None;
        }
        sample_us(read()?, freq)
    }
}

struct GpuTimer {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    freq: u64,
    pending: Option<Sample<Ticket, ID3D12Fence>>,
}

fn sample_us([start, end]: [u64; 2], freq: u64) -> Option<u32> {
    if freq == 0 || end <= start {
        return None;
    }
    let us = ((end - start) as f64 * 1_000_000.0 / freq as f64).round() as u32;
    (us <= 50_000).then_some(us)
}

impl GpuTimer {
    fn new(host: &Host) -> Option<Self> {
        let freq = host.graphics_timestamp_frequency()?;
        let qdesc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: 2,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: valid device & query heap desc.
        unsafe { host.device.CreateQueryHeap(&qdesc, &mut heap) }.ok()?;
        let heap = heap?;
        crate::hostmem::query_heap(&heap, qdesc.Count);
        let readback = host.read_back_buffer(crate::hostmem::Pool::FrameGen, 16)?;
        Some(Self { heap, readback, freq, pending: None })
    }

    fn reserve(&mut self, serial: u64, path: WarpPath, generation: u64) -> Option<Arc<Ticket>> {
        if let Some(sample) = &self.pending {
            if !sample.abandoned() {
                return None;
            }
            // A private recording abandoned before submission.
            self.pending = None;
        }
        let ticket = Arc::new(Ticket {
            serial,
            _heap: self.heap.clone(),
            _readback: self.readback.clone(),
        });
        self.pending = Some(Sample {
            ticket: Arc::downgrade(&ticket),
            serial,
            generation,
            publish: false,
            gate: if path == WarpPath::Direct {
                Gate::Direct { before: crate::host::started() }
            } else {
                Gate::Reserved
            },
        });
        Some(ticket)
    }

    // Called exactly once after the matching completion proof, before the
    // private work hold is dropped. Failure consumes the sample too.
    fn harvest(&mut self) {
        let Some(sample) = self.pending.take() else { return };
        let generation = GENERATION.load(Ordering::Acquire);
        if let Some(us) = sample.read(generation, || self.read_ticks(), self.freq) {
            let _publication = TIMING_PUBLICATION.lock().unwrap_or_else(|e| e.into_inner());
            if active() && generation == GENERATION.load(Ordering::Acquire) {
                LAST_GPU_US.store(us, Ordering::Relaxed);
            }
        }
    }

    fn read_ticks(&self) -> Option<[u64; 2]> {
        let range = D3D12_RANGE { Begin: 0, End: 16 };
        let mut ptr = std::ptr::null_mut();
        // SAFETY: completed resolve into a buffer of two timestamps.
        unsafe {
            if self.readback.Map(0, Some(&range), Some(&mut ptr)).is_err() {
                return None;
            }
            let data = (!ptr.is_null()).then(|| ptr.cast::<[u64; 2]>().read_unaligned());
            self.readback.Unmap(0, Some(&D3D12_RANGE::default()));
            data
        }
    }

    unsafe fn begin(&self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        }
    }

    unsafe fn end(&mut self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(
                &self.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                2,
                &self.readback,
                0,
            );
        }
    }
}

/// Inputs captured from `dlssfg` for a single presenting frame.
pub(crate) struct WarpFrameInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) depth_size: [u32; 2],
    pub(crate) depth_inverted: bool,
    pub(crate) reset: bool,
    pub(crate) view: View,
    pub(crate) consumed: ConsumedInput,
}

/// Keep even a rejected warp's recorded resources until this list completes.
#[derive(Default)]
pub(crate) struct WarpWork {
    pub(crate) output: Option<ID3D12Resource>,
    margin: Option<margin::Hold>,
    native: Option<native::Hold>,
    matrix: Option<Arc<ID3D12Resource>>,
    /// Optional shader-readable picture after HUD composition. With separate
    /// planes the host supplies only the scene and draws UI after the warp.
    pub(crate) real_shown: Option<ID3D12Resource>,
    ticket: Option<Arc<Ticket>>,
}

impl WarpWork {
    pub(crate) fn bind_private(&self, fence: &ID3D12Fence, sent: u64, ran: bool) {
        if !ran && self.native.is_some() && let Some(engine) = ENGINE.get() {
            // An unsubmitted list never wrote the history it reserved.
            engine.lock().unwrap_or_else(|e| e.into_inner()).native = None;
        }
        let Some(ticket) = &self.ticket else { return };
        with_timer(|timer| {
            let Some(sample) = timer.pending.as_mut() else { return };
            if sample.matches(ticket, ticket.serial) {
                if ran {
                    sample.gate = Gate::Private { owner: fence.clone(), sent };
                } else {
                    timer.pending = None;
                }
            }
        });
    }
}

fn with_timer(f: impl FnOnce(&mut GpuTimer)) {
    if let Some(engine) = ENGINE.get() {
        let mut engine = engine.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(timer) = &mut engine.timer {
            f(timer);
        }
    }
}

pub(crate) fn finish_private(fence: &ID3D12Fence, finished: u64) {
    with_timer(|timer| {
        if timer.pending.as_ref().is_some_and(|s| s.gate.private_ready(fence, finished)) {
            timer.harvest();
        }
    });
}

pub(crate) fn finish_direct(host: &Host) {
    with_timer(|timer| {
        let Some(sample) = &mut timer.pending else { return };
        if sample.gate.direct_ready(sample.ticket.upgrade().is_some(), crate::host::started(), crate::host::finished()) {
            // SAFETY: a host flight number does not encode device removal.
            if let Err(error) = unsafe { host.device.GetDeviceRemovedReason() } {
                crate::host::fail(format_args!("frame warp direct timestamp: device removed ({error})"));
            }
            timer.harvest();
        }
    });
}

pub(crate) fn discard_timing() {
    with_timer(|timer| timer.pending = None);
}

struct FrameWarpEngine {
    margin: margin::Margin,
    native: Option<native::Context>,
    ngx: Option<NgxLatewarpState>,
    matrices: ngx::MatrixPool,
    output: Option<ID3D12Resource>,
    out_size: [u32; 2],
    out_fmt: DXGI_FORMAT,
    timer: Option<GpuTimer>,
    frame_counter: u64,
    last_log: Option<Instant>,
}

// SAFETY: Accessed strictly under `ENGINE` mutex.
unsafe impl Send for FrameWarpEngine {}

/// Compare with a live previous owner. A cloned hold or cache hit incurs
/// no new charge. Host memory accounting follows the final COM release.
pub(crate) fn tag_new<T: PartialEq>(previous: Option<&T>, current: Option<&T>, tag: impl FnOnce(&T)) {
    if let Some(texture) = current && previous != Some(texture) {
        tag(texture);
    }
}

impl FrameWarpEngine {
    fn new() -> Self {
        Self {
            margin: margin::Margin::default(),
            native: None,
            ngx: None,
            matrices: ngx::MatrixPool::default(),
            output: None,
            out_size: [0, 0],
            out_fmt: DXGI_FORMAT_UNKNOWN,
            timer: None,
            frame_counter: 0,
            last_log: None,
        }
    }

    fn ensure_output(&mut self, device: &ID3D12Device, size: [u32; 2], fmt: DXGI_FORMAT) -> bool {
        if self.output.is_some() && self.out_size == size && self.out_fmt == fmt {
            return true;
        }
        self.output = None;
        let uav_fmt = uav_compatible_format(fmt);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: uav_fmt,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain UAV-capable default-heap texture creation.
        if unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                None,
                &mut out,
            )
        }
        .is_err()
        {
            return false;
        }
        let Some(texture) = out else { return false };
        tag_new(None, Some(&texture), |t| {
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t)
        });
        self.output = Some(texture);
        self.out_size = size;
        self.out_fmt = fmt;
        true
    }

    fn before_resize(&mut self) {
        self.margin.before_resize();
        self.native = None;
        if let Some(ref mut ngx) = self.ngx {
            ngx.release_feature();
        }
        self.output = None;
        self.out_size = [0, 0];
    }
}

static ENGINE: OnceLock<Mutex<FrameWarpEngine>> = OnceLock::new();

/// Releases resolution-dependent Frame Warp textures before swapchain resize.
pub(crate) fn before_resize() {
    // A previously active engine can still own the old size after a toggle.
    if let Some(engine) = ENGINE.get() && let Ok(mut eng) = engine.lock() {
        eng.before_resize();
    }
}

fn uav_compatible_format(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

fn transition(
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A recorded margin pass owns the list even on failure. Only a pass that
/// recorded nothing can fall back this frame. Keep the main handle lazy.
fn evaluate_with_fallback<T>(
    padded: Option<bool>,
    main: &mut Option<T>,
    failed: &AtomicBool,
    init: impl FnOnce() -> Option<T>,
    evaluate: impl FnOnce(&mut T) -> bool,
) -> bool {
    if let Some(ok) = padded {
        return ok;
    }
    if failed.load(Ordering::Relaxed) {
        return false;
    }
    let main = match main {
        Some(state) => state,
        None => {
            let Some(state) = init() else { return false };
            main.insert(state)
        }
    };
    let ok = evaluate(main);
    if !ok {
        failed.store(true, Ordering::Relaxed);
    }
    ok
}

/// Records native compute or NGX Frame Warp on `list`, warping the HUDless 3D scene
/// (original layouts restored on exit) into a UAV output
/// texture left in `COPY_SOURCE` for the caller to copy to the swapchain back
/// buffer before HUD/UI compositing. Only a returned target view authorizes
/// using work.output. Retain work through the submission fence on all paths.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_warp(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    shown: &crate::resource::HostTexture,
    out_size: [u32; 2],
    color_fmt: DXGI_FORMAT,
    inputs: &WarpFrameInputs,
    path: WarpPath,
    work: &mut WarpWork,
) -> Option<View> {
    if !active() {
        return None;
    }
    if path != WarpPath::Direct && !WITH_FG.load(Ordering::Relaxed) {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        note(WarpState::BlockedByFg);
        return None;
    }

    let now = now_ns();
    let delay_ns =
        (f32::from_bits(INPUT_DELAY_MS_BITS.load(Ordering::Relaxed)) as f64 * 1_000_000.0) as u64;

    let c = inputs.consumed;
    let pred = {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        let reset = inputs.reset
            || look_locked()
            || c.generation != GENERATION.load(Ordering::Acquire)
            || c.first != FIRST_PERSON.load(Ordering::Relaxed)
            || c.vehicle != VEHICLE.load(Ordering::Relaxed);
        tracker.predict(&inputs.view, c, now, delay_ns, reset)
    };
    note(if pred.calibrating {
        WarpState::CalibratingMouse
    } else {
        WarpState::Ready
    });
    let [dyaw, dpitch] = pred.turn;
    let turn_deg = dyaw.hypot(dpitch).to_degrees();
    let age_ms = pred.age_ms;
    LAST_AGE_MS_X10.store((age_ms * 10.0).round() as u32, Ordering::Relaxed);
    LAST_WARP_DEG_X100.store((turn_deg * 100.0).round() as u32, Ordering::Relaxed);
    if TRACE.load(Ordering::Relaxed) {
        tracing::info!(frame_ns = c.frame_ns, mouse_ns = c.mouse_ts, pad_ns = c.stick_ts,
            first = c.first, vehicle = c.vehicle, observed = ?pred.observed, raw = ?pred.raw,
            applied = ?pred.turn, next_frame_residual = ?pred.error, radius = path.radius(pred.radius),
            newer = pred.newer, trusted = pred.trusted, age_ms, "frame warp: camera trace (radians)");
    }

    let translate = path != WarpPath::RotationField
        && pose::visible_translation(pred.translation, &inputs.view, out_size);
    if turn_deg < 0.02 && !translate {
        return None;
    }

    let mut eng = ENGINE
        .get_or_init(|| Mutex::new(FrameWarpEngine::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !eng.ensure_output(&host.device, out_size, color_fmt) {
        return None;
    }
    let output = eng.output.as_ref()?.clone();

    let radius = path.radius(pred.radius);
    let mut target_view = orbit_view(&inputs.view, dyaw, dpitch, radius);
    if translate {
        pose::translate(&mut target_view, pred.translation);
    }
    work.output = Some(output.clone());

    eng.frame_counter = eng.frame_counter.wrapping_add(1);
    if eng.timer.is_none() {
        eng.timer = GpuTimer::new(host);
    }
    let serial = eng.frame_counter;
    if serial % 8 == 1
        && let Some(timer) = &mut eng.timer
    {
        work.ticket = timer.reserve(serial, path, c.generation);
    }
    let time_this = work.ticket.is_some();

    let hudless_tex = &shown.texture;
    let use_ngx = !c.first && work.real_shown.is_none() && ngx_available();
    let access = if use_ngx {
        crate::barriers::ACCESS_SHADER_RESOURCE
    } else {
        crate::barriers::ACCESS_COPY_SOURCE
    };
    let (read, unread) = crate::barriers::bracket(shown, access);
    crate::barriers::record_textures(list, &read);
    // SAFETY: valid open graphics command list, live resources, states restored before return.
    unsafe {
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);

        if time_this && let Some(ref timer) = eng.timer {
            timer.begin(list);
        }
    }

    let ok = if use_ngx {
        let pad = edge_pad();
        let padded = if pad == 0 {
            None
        } else {
            eng.margin
                .record(host, list, hudless_tex, &output, inputs, &target_view, pad)
        };
        let padded = padded.map(|(ok, hold)| {
            work.margin = Some(hold);
            ok
        });
        if pad == 0 && radius == 0.0 {
            let matrices = pose::matrices(&inputs.view, &target_view, &inputs.view);
            work.matrix = eng.matrices.lease(&host.device, &matrices);
        }
        evaluate_with_fallback(
            padded,
            &mut eng.ngx,
            &NGX_FAILED,
            NgxLatewarpState::new,
            |ngx| {
                ngx.evaluate(
                    list,
                    hudless_tex,
                    &inputs.depth,
                    &output,
                    out_size,
                    inputs.depth_size,
                    inputs.depth_inverted,
                    &target_view,
                    &inputs.view,
                    work.matrix.as_deref(),
                )
            },
        )
    } else {
        work.native = native::record(
            &mut eng.native,
            &host.device,
            list,
            hudless_tex,
            work.real_shown.as_ref(),
            &output,
            inputs,
            &target_view,
            pred.previous_stamp,
            c.first || radius != 0.0,
        );
        work.native.is_some()
    };

    // SAFETY: restore the output to its resting copy state on either result.
    unsafe {
        if time_this && let Some(ref mut timer) = eng.timer {
            timer.end(list);
            if let Some(sample) = &mut timer.pending {
                sample.publish = ok;
            }
        }
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
    crate::barriers::record_textures(list, &unread);

    if !ok {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        // An NGX call may already have written commands. Restore its
        // states, retain its resources and switch to native on the next list.
        if use_ngx {
            note(WarpState::Ready);
        }
        return None;
    }

    LAST_NGX.store(use_ngx, Ordering::Relaxed);
    note(WarpState::Active);
    let warped = WARPED_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    let should_log = eng
        .last_log
        .is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(5));
    if should_log {
        eng.last_log = Some(Instant::now());
        tracing::info!(
            gpu_us = LAST_GPU_US.load(Ordering::Relaxed),
            age_ms = format_args!("{age_ms:.1}"),
            warp_deg = format_args!("{turn_deg:.2}"),
            warped,
            first_person = FIRST_PERSON.load(Ordering::Relaxed),
            "frame warp (Reflex 2): telemetry"
        );
    }

    Some(target_view)
}

#[cfg(test)]
fn test_device() -> ID3D12Device {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let mut device: Option<ID3D12Device> = None;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    // SAFETY: a private software adapter and a live typed out-parameter.
    unsafe {
        let factory = CreateDXGIFactory1::<IDXGIFactory4>().unwrap();
        let adapter = factory.EnumWarpAdapter::<IDXGIAdapter>().unwrap();
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap();
    }
    device.unwrap()
}

// Native compute passes adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
mod native {
    use super::*;

    const HLSL: &str = include_str!("framewarp.hlsl");
    const PASSES: [windows::core::PCSTR; 6] = [
        s!("CS_ExtractHudDelta"),
        s!("CS_WarpPureRotationAndComposite"),
        s!("CS_ClearAndUpdateReservoir"),
        s!("CS_ForwardSplat"),
        s!("CS_SelectSplatSource"),
        s!("CS_ResolveInpaintComposite"),
    ];

    // Two descriptor tables per submitted list. WarpWork owns a lease
    // through the direct or private fence, even on a rejected field.
    const SLOTS: usize = 8;
    const SRVS: usize = 8;
    const UAVS: usize = 5;
    const TABLE: usize = SRVS + UAVS;
    const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    const COPY_DEST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_DEST;
    #[cfg(test)]
    const COPY_SOURCE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;

    const INVERTED: u32 = 1;
    const HISTORY: u32 = 2;
    const ROTATE: u32 = 4;
    const RESERVOIR: u32 = 8;
    const SCRGB: u32 = 16;
    const UPDATE_RESERVOIR: u32 = 32;
    const CLEAR_SPLAT: u32 = 128;
    const HUD_PLANES: u32 = 256;

    type Resources<'a, const N: usize> = [Option<(&'a ID3D12Resource, DXGI_FORMAT)>; N];

    struct Pipelines {
        root: ID3D12RootSignature,
        passes: Vec<ID3D12PipelineState>,
    }

    fn pipelines(device: &ID3D12Device) -> Result<&'static Pipelines, String> {
        static PIPELINES: OnceLock<Result<Pipelines, String>> = OnceLock::new();
        PIPELINES
            .get_or_init(|| Pipelines::new(device))
            .as_ref()
            .map_err(Clone::clone)
    }

    impl Pipelines {
        fn new(device: &ID3D12Device) -> Result<Self, String> {
            let ranges = [
                D3D12_DESCRIPTOR_RANGE {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                    NumDescriptors: SRVS as u32,
                    ..Default::default()
                },
                D3D12_DESCRIPTOR_RANGE {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                    NumDescriptors: UAVS as u32,
                    OffsetInDescriptorsFromTableStart: SRVS as u32,
                    ..Default::default()
                },
            ];
            let parameters = [
                // 48 matrix DWORDs + 8 options + one table fit in the 64 DWORD
                // root budget. The command list snapshots both constant blocks.
                crate::host::root_param_constants(0, 48),
                crate::host::root_param_constants(1, 8),
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: 2,
                            pDescriptorRanges: ranges.as_ptr(),
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
            ];
            let sampler = D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                MaxLOD: f32::MAX,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                ..Default::default()
            };
            // SAFETY: these descriptions and compiled bytecode live through each call.
            unsafe {
                let desc = D3D12_ROOT_SIGNATURE_DESC {
                    NumParameters: parameters.len() as u32,
                    pParameters: parameters.as_ptr(),
                    NumStaticSamplers: 1,
                    pStaticSamplers: &sampler,
                    ..Default::default()
                };
                let mut blob = None;
                D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                    .map_err(|e| e.to_string())?;
                let blob = blob.ok_or("missing frame warp root signature blob")?;
                let bytes = std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                );
                let root: ID3D12RootSignature = device
                    .CreateRootSignature(0, bytes)
                    .map_err(|e| e.to_string())?;
                let mut passes = Vec::with_capacity(PASSES.len());
                for entry in PASSES {
                    let code = crate::host::compile(HLSL, entry, s!("cs_5_1"))
                        .map_err(|e| e.to_string())?;
                    let pso = device
                        .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                            pRootSignature: std::mem::transmute_copy(&root),
                            CS: D3D12_SHADER_BYTECODE {
                                pShaderBytecode: code.as_ptr().cast(),
                                BytecodeLength: code.len(),
                            },
                            ..Default::default()
                        })
                        .map_err(|e| e.to_string())?;
                    passes.push(pso);
                }
                Ok(Self { root, passes })
            }
        }
    }

    fn texture(
        device: &ID3D12Device,
        size: [u32; 2],
        format: DXGI_FORMAT,
        uav: bool,
        state: D3D12_RESOURCE_STATES,
    ) -> Option<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: if uav {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut out = None;
        // SAFETY: the device creates a single-mip 2D texture in its resting state.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut out,
            )
        }
        .ok()?;
        // Unit tests use a standalone device without creating the gameplay host.
        #[cfg(not(test))]
        if let Some(resource) = &out {
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, resource);
        }
        out
    }

    fn order_uavs(list: &ID3D12GraphicsCommandList) {
        // SAFETY: a global UAV barrier on the open list orders the splat targets.
        unsafe {
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }]);
        };
    }

    fn typed_store(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        // SAFETY: the feature query writes one properly sized support structure.
        unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    std::ptr::from_mut(&mut support).cast(),
                    size_of_val(&support) as u32,
                )
                .is_ok()
                && support
                    .Support2
                    .contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
        }
    }

    struct Parallax {
        keys: ID3D12Resource,
        scatter: ID3D12Resource,
        background: [ID3D12Resource; 2],
    }

    #[derive(Clone, Copy, PartialEq)]
    struct Layout {
        size: [u32; 2],
        format: DXGI_FORMAT,
        render: [u32; 2],
        depth: DXGI_FORMAT,
        parallax: bool,
        hud: bool,
    }

    fn depth_srv(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
        Some(match format {
            DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => DXGI_FORMAT_R32_FLOAT,
            DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM => DXGI_FORMAT_R16_UNORM,
            DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
            DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            _ => return None,
        })
    }

    fn plain(desc: D3D12_RESOURCE_DESC, size: [u32; 2]) -> bool {
        desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && desc.DepthOrArraySize == 1
            && desc.MipLevels == 1
            && desc.SampleDesc.Count == 1
            && desc.Width == u64::from(size[0])
            && desc.Height == size[1]
    }

    struct Buffers {
        layout: Layout,
        heap: ID3D12DescriptorHeap,
        step: usize,
        slots: [Arc<()>; SLOTS],
        bare: [ID3D12Resource; 2],
        alpha: Option<ID3D12Resource>,
        parallax: Option<Parallax>,
    }

    pub(super) struct Hold {
        _slot: Arc<()>,
        _buffers: Arc<Buffers>,
        _scene: ID3D12Resource,
    }

    pub(super) struct Context {
        buffers: Arc<Buffers>,
        previous: Option<(usize, View, ConsumedInput, bool)>,
    }

    impl Buffers {
        fn new(device: &ID3D12Device, layout: Layout) -> Option<Self> {
            let Layout {
                size,
                format,
                render,
                ..
            } = layout;
            if !typed_store(device, format) {
                return None;
            }
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            // SAFETY: the heap holds two non-overlapping tables for each lease.
            let (heap, step) = unsafe {
                let heap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: (2 * TABLE * SLOTS) as u32,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .ok()?;
                (heap, device.GetDescriptorHandleIncrementSize(kind) as usize)
            };
            crate::hostmem::descriptor_heap(device, &heap);
            let bare = || texture(device, size, format, false, READ);
            let parallax = if layout.parallax {
                let half = render.map(|n| n.div_ceil(2));
                let bg = || texture(device, half, DXGI_FORMAT_R16G16B16A16_FLOAT, true, READ);
                Some(Parallax {
                    keys: texture(device, render, DXGI_FORMAT_R32_UINT, true, UAV)?,
                    scatter: texture(device, render, DXGI_FORMAT_R32_UINT, true, UAV)?,
                    background: [bg()?, bg()?],
                })
            } else {
                None
            };
            let alpha = if layout.hud {
                Some(texture(device, size, DXGI_FORMAT_R32_FLOAT, true, READ)?)
            } else {
                None
            };
            Some(Self {
                layout,
                heap,
                step,
                slots: std::array::from_fn(|_| Arc::new(())),
                bare: [bare()?, bare()?],
                alpha,
                parallax,
            })
        }

        fn constants(&self, flags: u32, view: View) -> [u32; 8] {
            [
                self.layout.size[0],
                self.layout.size[1],
                self.layout.render[0],
                self.layout.render[1],
                flags
                    | if self.layout.format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                        SCRGB
                    } else {
                        0
                    },
                (-view.to_clip[2][2] as f32).to_bits(),
                (view.to_clip[3][2] as f32).to_bits(),
                0,
            ]
        }

        fn bind(
            &self,
            device: &ID3D12Device,
            pipelines: &Pipelines,
            matrices: &pose::Matrices,
            list: &ID3D12GraphicsCommandList,
            slot: usize,
            srvs: Resources<'_, SRVS>,
            uavs: Resources<'_, UAVS>,
        ) {
            // SAFETY: descriptors occupy only this fence-protected table. Descriptions
            // for absent bindings create typed null descriptors.
            unsafe {
                let start = slot * self.step * TABLE;
                let base = self.heap.GetCPUDescriptorHandleForHeapStart().ptr + start;
                for (i, binding) in srvs.into_iter().enumerate() {
                    let null_format = if i == 4 || i == 5 {
                        DXGI_FORMAT_R32_FLOAT
                    } else {
                        DXGI_FORMAT_R16G16B16A16_FLOAT
                    };
                    let (resource, format) =
                        binding.map_or((None, null_format), |(r, f)| (Some(r), f));
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MipLevels: 1,
                                ..Default::default()
                            },
                        },
                    };
                    device.CreateShaderResourceView(
                        resource,
                        Some(&desc),
                        D3D12_CPU_DESCRIPTOR_HANDLE {
                            ptr: base + i * self.step,
                        },
                    );
                }
                for (i, binding) in uavs.into_iter().enumerate() {
                    let null_format = match i {
                        1 => DXGI_FORMAT_R32_FLOAT,
                        2 | 3 => DXGI_FORMAT_R32_UINT,
                        _ => DXGI_FORMAT_R16G16B16A16_FLOAT,
                    };
                    let (resource, format) =
                        binding.map_or((None, null_format), |(r, f)| (Some(r), f));
                    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        ..Default::default()
                    };
                    device.CreateUnorderedAccessView(
                        resource,
                        None,
                        Some(&desc),
                        D3D12_CPU_DESCRIPTOR_HANDLE {
                            ptr: base + (SRVS + i) * self.step,
                        },
                    );
                }
                list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
                list.SetComputeRootSignature(&pipelines.root);
                list.SetComputeRoot32BitConstants(0, 48, matrices.as_ptr().cast(), 0);
                let gpu = self.heap.GetGPUDescriptorHandleForHeapStart().ptr + start as u64;
                list.SetComputeRootDescriptorTable(2, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
            }
        }

        fn dispatch(
            &self,
            pipelines: &Pipelines,
            list: &ID3D12GraphicsCommandList,
            pass: usize,
            constants: [u32; 8],
            size: [u32; 2],
        ) {
            // SAFETY: this list is open, and bind installed this pipeline's root and descriptors.
            unsafe {
                list.SetPipelineState(&pipelines.passes[pass]);
                list.SetComputeRoot32BitConstants(
                    1,
                    constants.len() as u32,
                    constants.as_ptr().cast(),
                    0,
                );
                list.Dispatch(size[0].div_ceil(16), size[1].div_ceil(16), 1);
            }
        }
    }

    /// The caller brackets scene for COPY_SOURCE. Depth and an optional
    /// already-composited picture are shader-readable. Output is in UAV.
    /// Tequila normally draws the HUD planes after this pass, so it has no
    /// HUD delta to extract and needs no coverage allocation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        state: &mut Option<Context>,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        scene: &ID3D12Resource,
        shown: Option<&ID3D12Resource>,
        output: &ID3D12Resource,
        inputs: &WarpFrameInputs,
        target: &View,
        previous_stamp: u64,
        parallax: bool,
    ) -> Option<Hold> {
        // SAFETY: callers hold live references for the entire recording.
        let (src, dst, depth) =
            unsafe { (scene.GetDesc(), output.GetDesc(), inputs.depth.GetDesc()) };
        let size = [u32::try_from(dst.Width).ok()?, dst.Height];
        let render = inputs.depth_size;
        if !plain(src, size)
            || !plain(dst, size)
            || render.contains(&0)
            || !plain(depth, [u32::try_from(depth.Width).ok()?, depth.Height])
            || u64::from(render[0]) > depth.Width
            || render[1] > depth.Height
            || (parallax
                && depth
                    .Flags
                    .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE))
        {
            return None;
        }
        let format = match src.Format {
            DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
                DXGI_FORMAT_R8G8B8A8_UNORM
            }
            DXGI_FORMAT_B8G8R8A8_TYPELESS | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
                DXGI_FORMAT_B8G8R8A8_UNORM
            }
            DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
            other => other,
        };
        if format != dst.Format
            || !matches!(
                format,
                DXGI_FORMAT_R8G8B8A8_UNORM
                    | DXGI_FORMAT_B8G8R8A8_UNORM
                    | DXGI_FORMAT_R10G10B10A2_UNORM
                    | DXGI_FORMAT_R16G16B16A16_FLOAT
            )
        {
            return None;
        }
        if let Some(full) = shown {
            // SAFETY: the optional SRV must be a distinct, same-size picture.
            let desc = unsafe { full.GetDesc() };
            if full == scene
                || full == output
                || !plain(desc, size)
                || desc.Format != format
                || desc
                    .Flags
                    .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
            {
                return None;
            }
        }
        // Rotation never samples depth. Do not require an SRV-compatible
        // depth format on that path (fully typed DSV copies are common).
        let depth_fmt = if parallax {
            depth_srv(depth.Format)?
        } else {
            DXGI_FORMAT_UNKNOWN
        };
        let layout = Layout {
            size,
            format,
            render,
            depth: depth_fmt,
            parallax,
            hud: shown.is_some(),
        };
        let pipelines = pipelines(device)
            .map_err(|error| {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(%error, "native frame warp shaders unavailable"));
            })
            .ok()?;
        if state
            .as_ref()
            .is_none_or(|ctx| ctx.buffers.layout != layout)
        {
            *state = None;
            *state = Some(Context {
                buffers: Arc::new(Buffers::new(device, layout)?),
                previous: None,
            });
        }
        let ctx = state.as_mut()?;
        let b = &ctx.buffers;
        let slot = b.slots.iter().position(|s| Arc::strong_count(s) == 1)?;
        let hold = Hold {
            _slot: b.slots[slot].clone(),
            _buffers: b.clone(),
            _scene: scene.clone(),
        };
        let previous = ctx.previous.filter(|(_, _, stamp, inverted)| {
            !inputs.reset
                && stamp.compatible(inputs.consumed)
                && stamp.frame_ns == previous_stamp
                && *inverted == inputs.depth_inverted
        });
        let current = previous.map_or(0, |(i, ..)| 1 - i);
        let old = 1 - current;
        let prev_view = previous.map_or(inputs.view, |(_, view, ..)| view);
        let bare = &b.bare[current];
        let p = b.parallax.as_ref();
        let bg_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let full = shown.unwrap_or(bare);
        let mut flags = if inputs.depth_inverted { INVERTED } else { 0 };
        if shown.is_none() {
            flags |= HUD_PLANES;
        }
        if previous.is_some() {
            flags |= HISTORY;
        }
        // SAFETY: the same graphics queue orders frame-to-frame use of both
        // ping-pong pairs. Only the descriptors need a separate fence lease.
        unsafe {
            list.ResourceBarrier(&[transition(bare, READ, COPY_DEST)]);
            list.CopyResource(bare, scene);
            list.ResourceBarrier(&[transition(bare, COPY_DEST, READ)]);
            if let Some(alpha) = &b.alpha {
                list.ResourceBarrier(&[transition(alpha, READ, UAV)]);
            }
            if let Some(p) = p {
                list.ResourceBarrier(&[transition(&p.background[current], READ, UAV)]);
            }
        }
        let source = Some((bare, format));
        let depth = parallax.then_some((&inputs.depth, depth_fmt));
        let background = p.map(|p| (&p.background[old], bg_fmt));
        let dispatch = |pass, flags, extent| {
            b.dispatch(
                pipelines,
                list,
                pass,
                b.constants(flags, inputs.view),
                extent,
            )
        };
        if b.alpha.is_some() || p.is_some() {
            b.bind(
                device,
                pipelines,
                &pose::matrices(&inputs.view, &inputs.view, &prev_view),
                list,
                2 * slot,
                [
                    None,
                    source,
                    Some((full, format)),
                    None,
                    depth,
                    None,
                    background,
                    None,
                ],
                [
                    None,
                    b.alpha.as_ref().map(|a| (a, DXGI_FORMAT_R32_FLOAT)),
                    None,
                    None,
                    p.map(|p| (&p.background[current], bg_fmt)),
                ],
            );
            if let Some(alpha) = &b.alpha {
                dispatch(0, flags, size);
                // SAFETY: the final composite reads coverage on this list.
                unsafe { list.ResourceBarrier(&[transition(alpha, UAV, READ)]) };
            }
            if let Some(p) = p {
                dispatch(2, flags | UPDATE_RESERVOIR, render.map(|n| n.div_ceil(2)));
                // SAFETY: this frame's background becomes the next frame's history.
                unsafe { list.ResourceBarrier(&[transition(&p.background[current], UAV, READ)]) };
            }
        }
        b.bind(
            device,
            pipelines,
            &pose::matrices(&inputs.view, target, &prev_view),
            list,
            2 * slot + 1,
            [
                source,
                source,
                Some((full, format)),
                Some((&b.bare[old], format)),
                depth,
                b.alpha.as_ref().map(|a| (a, DXGI_FORMAT_R32_FLOAT)),
                background,
                None,
            ],
            [
                Some((output, format)),
                None,
                p.map(|p| (&p.keys, DXGI_FORMAT_R32_UINT)),
                p.map(|p| (&p.scatter, DXGI_FORMAT_R32_UINT)),
                None,
            ],
        );
        if p.is_some() {
            if previous.is_some() {
                flags |= RESERVOIR;
            }
            order_uavs(list);
            dispatch(2, flags | CLEAR_SPLAT, render);
            for pass in [3, 4, 5] {
                order_uavs(list);
                dispatch(pass, flags, if pass == 5 { size } else { render });
            }
        } else {
            dispatch(1, flags | ROTATE, size);
        }
        ctx.previous = Some((current, inputs.view, inputs.consumed, inputs.depth_inverted));
        Some(hold)
    }
    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn depth_views_reject_typed_dsv_and_accept_plane_zero() {
            assert_eq!(depth_srv(DXGI_FORMAT_D32_FLOAT), None);
            assert_eq!(
                depth_srv(DXGI_FORMAT_R24G8_TYPELESS),
                Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS)
            );
            assert_eq!(
                depth_srv(DXGI_FORMAT_R32_TYPELESS),
                Some(DXGI_FORMAT_R32_FLOAT)
            );
        }

        #[test]
        fn hud_delta_preserves_identity_and_premultiplication() {
            let composite = |b, h, w, a| b + (1.0_f32 - a) * (w - h);
            let h = 0.25;
            let w = 0.75;
            let color = 0.5;
            for alpha in [0.0, 0.25, 0.5, 1.0] {
                let b = color * alpha + h * (1.0 - alpha);
                assert_eq!(composite(b, h, h, alpha).to_bits(), b.to_bits());
                assert_eq!(composite(b, h, w, alpha), color * alpha + w * (1.0 - alpha));
            }
        }

        #[test]
        fn d3d12_accepts_all_frame_warp_pipelines() {
            let pipelines = Pipelines::new(&test_device()).unwrap();
            assert_eq!(pipelines.passes.len(), PASSES.len());
        }

        #[test]
        fn d3d12_scene_moves_but_hud_stays_fixed_on_both_paths() -> windows::core::Result<()> {
            use super::super::tests::test_view;
            use windows::Win32::Foundation::RECT;
            use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
            use windows::Win32::Graphics::Dxgi::{
                CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4,
            };
            use windows::core::Interface;
            // SAFETY: try an independent hardware device. Software WARP
            // remains available for headless test runners.
            let device = unsafe {
                let factory = CreateDXGIFactory1::<IDXGIFactory4>()?;
                let mut hardware: Option<ID3D12Device> = None;
                if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut hardware).is_err() {
                    hardware = None;
                }
                let device = hardware.unwrap_or_else(test_device);
                if let Ok(adapter) =
                    factory.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid())
                {
                    let name = String::from_utf16_lossy(&adapter.GetDesc1()?.Description);
                    eprintln!("frame warp readback on {}", name.trim_end_matches('\0'));
                }
                device
            };
            let size = [65, 37];
            let format = DXGI_FORMAT_R8G8B8A8_UNORM;
            // SAFETY: the resources, descriptor leases and readbacks live until
            // the private direct queue has completed this command list.
            unsafe {
                let rt = D3D12_RESOURCE_STATE_RENDER_TARGET;
                let make = |fmt| {
                    let mut resource: Option<ID3D12Resource> = None;
                    let desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: size[0] as u64,
                        Height: size[1],
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: fmt,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    };
                    let heap = D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    };
                    device
                        .CreateCommittedResource(
                            &heap,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            rt,
                            None,
                            &mut resource,
                        )
                        .unwrap();
                    resource.unwrap()
                };
                let scene = make(format);
                let shown = make(format);
                let depth = make(DXGI_FORMAT_R32_FLOAT);
                let output = texture(&device, size, format, true, UAV).unwrap();
                let queue: ID3D12CommandQueue =
                    device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?;
                let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, kind, &allocator, None)?;
                let heap: ID3D12DescriptorHeap =
                    device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                        NumDescriptors: 3,
                        ..Default::default()
                    })?;
                let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
                    as usize;
                for (i, tex) in [&scene, &shown, &depth].into_iter().enumerate() {
                    let rtv = D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + i * step,
                    };
                    device.CreateRenderTargetView(tex, None, rtv);
                    // Blue scene, red right half, and an opaque green one-pixel HUD.
                    if i == 2 {
                        list.ClearRenderTargetView(rtv, &[0.01; 4], None);
                    } else {
                        list.ClearRenderTargetView(rtv, &[0.0, 0.0, 1.0, 1.0], None);
                        list.ClearRenderTargetView(
                            rtv,
                            &[1.0, 0.0, 0.0, 1.0],
                            Some(&[RECT {
                                left: 32,
                                top: 0,
                                right: 65,
                                bottom: 37,
                            }]),
                        );
                        if i == 1 {
                            list.ClearRenderTargetView(
                                rtv,
                                &[0.0, 1.0, 0.0, 1.0],
                                Some(&[RECT {
                                    left: 30,
                                    top: 18,
                                    right: 31,
                                    bottom: 19,
                                }]),
                            );
                        }
                    }
                    list.ResourceBarrier(&[transition(
                        tex,
                        rt,
                        if i == 0 { COPY_SOURCE } else { READ },
                    )]);
                }
                let mut inputs = WarpFrameInputs {
                    depth,
                    depth_size: size,
                    depth_inverted: true,
                    reset: false,
                    view: test_view([0.0; 3], 0.0, 0.0),
                    consumed: ConsumedInput::default(),
                };
                let mut state = None;
                let mut holds = Vec::new();
                let mut copies = Vec::new();
                for (i, parallax) in [false, true, true, false].into_iter().enumerate() {
                    let mut target = test_view([0.0; 3], 0.1, 0.0);
                    if parallax {
                        pose::translate(&mut target, [0.05, 0.0, 0.0]);
                    }
                    inputs.consumed.frame_ns = i as u64 + 1;
                    let full = (i != 3).then_some(&shown);
                    holds.push(
                        record(
                            &mut state, &device, &list, &scene, full, &output, &inputs, &target,
                            i as u64, parallax,
                        )
                        .unwrap(),
                    );
                    list.ResourceBarrier(&[transition(&output, UAV, COPY_SOURCE)]);
                    copies.push(crate::capture::read_back(&device, &list, &output).unwrap());
                    list.ResourceBarrier(&[transition(&output, COPY_SOURCE, UAV)]);
                }
                list.Close()?;
                queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                queue.Signal(&fence, 1)?;
                fence.SetEventOnCompletion(1, Default::default())?;
                assert_eq!(fence.GetCompletedValue(), 1);
                for (i, (buffer, footprint)) in copies.iter().enumerate() {
                    let mut data = std::ptr::null_mut();
                    buffer.Map(0, None, Some(&mut data))?;
                    let pixel = |x: usize, y: usize| {
                        let offset = y * footprint.Footprint.RowPitch as usize + x * 4;
                        data.cast::<u8>().add(offset).cast::<[u8; 4]>().read()
                    };
                    let red = [255, 0, 0, 255];
                    assert_eq!(pixel(30, 17), red, "scene did not move on pass {i}");
                    assert_eq!(
                        pixel(30, 18),
                        if i == 3 { red } else { [0, 255, 0, 255] },
                        "HUD on pass {i}"
                    );
                    assert_eq!(pixel(27, 18), [0, 0, 255, 255], "HUD ghost on pass {i}");
                    buffer.Unmap(0, Some(&D3D12_RANGE::default()));
                }
            }
            Ok(())
        }

        #[test]
        fn d3d12_splat_preserves_rounded_sky_depth_and_subpixel_motion() {
            use windows::core::Interface;

            let shader = format!(
                r#"{HLSL}
RWByteAddressBuffer Results : register(u0, space1);
[numthreads(1, 1, 1)]
void TestSplat() {{
    uint offset = (Flags & INVERTED) != 0 ? 16 : 0;
    Results.Store4(offset, uint4(SplatKey(-1e-6), SplatKey(0), SplatKey(1.000001),
        uint(SubpixelSplat(float2(0.49, 0))) + 2 * uint(SubpixelSplat(float2(0.5, 0)))));
}}
"#
            );
            let code = crate::host::compile(&shader, s!("TestSplat"), s!("cs_5_1")).unwrap();
            // SAFETY: a private D3D12 device and queue with a bounded fence wait before readback.
            unsafe {
                let device = test_device();
                let mut uav = crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0);
                uav.Anonymous.Descriptor.RegisterSpace = 1;
                let parameters = [crate::host::root_param_constants(1, 8), uav];
                let desc = D3D12_ROOT_SIGNATURE_DESC {
                    NumParameters: parameters.len() as u32,
                    pParameters: parameters.as_ptr(),
                    ..Default::default()
                };
                let mut blob = None;
                D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                    .unwrap();
                let blob = blob.unwrap();
                let bytes = std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                );
                let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).unwrap();
                let pipeline: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .unwrap();
                let buffer = |heap, flags, state| {
                    let heap = D3D12_HEAP_PROPERTIES {
                        Type: heap,
                        ..Default::default()
                    };
                    let desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 32,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: flags,
                        ..Default::default()
                    };
                    let mut out: Option<ID3D12Resource> = None;
                    device
                        .CreateCommittedResource(
                            &heap,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            state,
                            None,
                            &mut out,
                        )
                        .unwrap();
                    out.unwrap()
                };
                let gpu = buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    UAV,
                );
                let cpu = buffer(
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_FLAG_NONE,
                    COPY_DEST,
                );
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                    .unwrap();
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .unwrap();
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pipeline)
                    .unwrap();
                list.SetComputeRootSignature(&root);
                list.SetComputeRootUnorderedAccessView(1, gpu.GetGPUVirtualAddress());
                for flags in [0, INVERTED] {
                    let constants = [0, 0, 0, 0, flags, 0, 0, 0];
                    list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                    list.Dispatch(1, 1, 1);
                }
                list.ResourceBarrier(&[transition(&gpu, UAV, COPY_SOURCE)]);
                list.CopyBufferRegion(&cpu, 0, &gpu, 0, 32);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                queue.Signal(&fence, 1).unwrap();
                let start = std::time::Instant::now();
                while fence.GetCompletedValue() < 1 {
                    assert!(
                        start.elapsed() < std::time::Duration::from_secs(5),
                        "splat shader did not finish"
                    );
                    std::thread::yield_now();
                }
                let mut mapped = std::ptr::null_mut();
                cpu.Map(
                    0,
                    Some(&D3D12_RANGE { Begin: 0, End: 32 }),
                    Some(&mut mapped),
                )
                .unwrap();
                let result = mapped.cast::<[u32; 8]>().read();
                cpu.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                let near = 1.0_f32.to_bits() + 1;
                assert_eq!(result, [near, near, 1, 1, 1, 1, near, 1]);
            }
        }

        #[test]
        #[cfg(windows)]
        fn d3dcompile_accepts_every_frame_warp_entry_point() {
            for entry in PASSES {
                assert!(
                    crate::host::compile(HLSL, entry, s!("cs_5_1")).is_ok(),
                    "{entry:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod camera_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environment_reach_shares_the_settings_range_with_no_lower_ceiling() {
        assert_eq!(DEFAULT_REACH_DEG, 1.9);
        assert!(REACH_RANGE.contains(&f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed))));
        assert_eq!(parse_reach_env("1.0"), Some(1.0));
        assert_eq!(parse_reach_env("1.9"), Some(1.9));
        // Above the old 1.9 deg cap: used as asked, by env and F10 alike.
        for (text, deg) in [("2.5", 2.5), (" 3.0 ", 3.0), ("4", 4.0), ("15", 15.0)] {
            assert_eq!(parse_reach_env(text), Some(deg));
            assert_eq!(resolve_reach(Some(text), None), deg);
            assert_eq!(resolve_reach(None, Some(deg)), deg);
        }
        assert_eq!(parse_reach_env("0.1"), Some(0.5));
        assert_eq!(parse_reach_env("99"), Some(15.0));
        assert_eq!(parse_reach_env("NaN"), None);
        assert_eq!(parse_reach_env("inf"), None);
        assert_eq!(parse_reach_env("wide"), None);
    }

    #[test]
    fn inputs_are_kept_for_a_while_after_the_last_interface_plane() {
        assert_eq!(planes_left(0, false), 0, "no plane yet: nothing to warp");
        let mut left = planes_left(0, true);
        for _ in 1..PLANE_KEPT {
            left = planes_left(left, false);
            assert_ne!(left, 0);
        }
        assert_eq!(planes_left(left, true), PLANE_KEPT);
        assert_eq!(planes_left(left, false), 0);
    }

    #[test]
    fn off_does_not_request_capture_or_a_latewarp_search_path() {
        assert_eq!(mode(), Mode::Off);
        assert!(!wants_inputs());
        assert!(!with_fg_active());
        assert_eq!(latewarp_search_dir(), None);
        assert!(overlay_stats().is_none());
    }

    #[test]
    fn both_missing_dll_messages_point_to_get_runtimes() {
        // Keep the legacy NGX diagnostic within the overlay column width.
        let menu = MISSING_DLL.to_owned();
        let overlay = OverlayStats { state: WarpState::MissingDll, with_fg: true, gpu_us: 0, age_ms: 0.0, warp_deg: 0.0 }
            .status();
        assert_eq!(menu, overlay);
        for needle in ["nvngx_latewarp.dll", "Launcher -> Get Runtimes", "dlss/", "streamline/"] {
            assert!(menu.contains(needle), "{menu}");
        }
        assert!(menu.chars().count() <= 74, "{menu}");
    }

    #[test]
    fn refusal_lists_every_searched_location() {
        let text = latewarp_search_description();
        assert!(text.contains("dlss"), "{text}");
        assert!(text.contains("streamline"), "{text}");
        assert!(text.contains(r"NGX\models\latewarp"), "{text}");
        let custom = PathBuf::from(r"Z:\custom\latewarp-dir");
        let text = search_description_for(&[custom.clone()]);
        assert!(text.starts_with(&custom.display().to_string()), "{text}");
    }

    #[test]
    fn dll_lookup_accepts_a_folder_or_the_dll_itself() {
        let dir = std::env::temp_dir().join(format!("larp-latewarp-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dll = dir.join("nvngx_latewarp.dll");
        std::fs::write(&dll, b"").unwrap();
        assert_eq!(dll_in(&dir), Some(dll.clone()));
        assert_eq!(dll_in(&dll), Some(dll.clone()));
        assert_eq!(dll_in(&dir.join("missing")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tickets_cancel_only_unsubmitted_work_and_harvest_once() {
        let ticket = Arc::new(());
        let sample = |publish, gate: Gate<u64>| Sample {
            ticket: Arc::downgrade(&ticket), serial: 1, generation: 3, publish, gate,
        };
        let reserved = sample(false, Gate::Reserved);
        assert!(!reserved.abandoned());
        assert!(reserved.matches(&ticket, 1));
        assert!(!reserved.matches(&ticket, 9));
        assert!(!reserved.matches(&Arc::new(()), 1));
        let submitted = || Gate::Private { owner: 1, sent: 7 };
        assert_eq!(sample(false, submitted()).read(3, || panic!(), 1), None);
        assert_eq!(sample(true, submitted()).read(4, || panic!(), 1), None);
        assert_eq!(sample(true, submitted()).read(3, || None, 1), None);
        let mut pending = Some(sample(true, submitted()));
        drop(ticket);
        assert!(reserved.abandoned());
        assert!(!pending.as_ref().unwrap().abandoned());
        let mut reads = 0;
        for done in [6, 7, 8] {
            if pending.as_ref().is_some_and(|s| s.gate.private_ready(&1, done)) {
                let us = pending.take().unwrap().read(3, || { reads += 1; Some([1, 11]) }, 1_000_000);
                assert_eq!(us, Some(10));
            }
        }
        assert_eq!(reads, 1);
    }

    #[test]
    fn allocation_tags_follow_new_identities_and_last_holds() {
        let first = Arc::new(1);
        let held = first.clone();
        let weak = Arc::downgrade(&first);
        let second = Arc::new(2);
        let mut charges = Vec::new();
        let mut charge = |t: &Arc<u32>| charges.push(**t);
        tag_new(None, Some(&first), &mut charge);
        tag_new(Some(&first), Some(&held), &mut charge);
        tag_new(Some(&first), None, &mut charge);
        tag_new(Some(&first), Some(&second), &mut charge);
        assert_eq!(charges, [1, 2]);
        drop(first);
        assert!(weak.upgrade().is_some());
        drop(held);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn direct_timer_seals_one_conservative_bound_or_quarantines() {
        let mut direct = Gate::<u64>::Direct { before: 6 };
        assert!(!direct.direct_ready(true, 9, 7));
        assert_eq!(direct, Gate::Sealed(9));
        assert!(!direct.direct_ready(false, 12, 8));
        assert!(direct.direct_ready(false, 15, 9));
        assert!(!direct.direct_ready(false, 15, u64::MAX));
        let mut sync = Gate::<u64>::Direct { before: 6 };
        assert!(sync.direct_ready(true, 7, 7));
        for (live, started) in [(false, 7), (true, 6), (true, u64::MAX)] {
            let mut abandoned = Gate::<u64>::Direct { before: 6 };
            assert!(!abandoned.direct_ready(live, started, 7));
            assert_eq!(abandoned, Gate::Quarantined);
            assert!(!abandoned.direct_ready(true, 20, 20));
        }
    }

    #[test]
    fn private_timer_requires_matching_owner_and_valid_fence() {
        let mut gate = Gate::Private { owner: 1, sent: 7 };
        assert!(!gate.direct_ready(true, 8, 8));
        assert!(!gate.private_ready(&2, 7));
        assert!(!gate.private_ready(&1, 6));
        assert!(!gate.private_ready(&1, u64::MAX));
        assert!(gate.private_ready(&1, 7));
        assert!(gate.private_ready(&1, 8));
        assert!(!Gate::Reserved.private_ready(&1, 8));
    }

    #[test]
    fn invalid_or_implausible_timestamp_pairs_are_suppressed() {
        assert_eq!(sample_us([10, 10], 1), None);
        assert_eq!(sample_us([10, 9], 1), None);
        assert_eq!(sample_us([10, 20], 0), None);
        assert_eq!(sample_us([10, 20], 1_000_000), Some(10));
        assert_eq!(sample_us([10, 50_010], 1_000_000), Some(50_000));
        assert_eq!(sample_us([10, 50_011], 1_000_000), None);
    }

    #[test]
    fn direct_warp_drains_single_plane_inputs() {
        assert_eq!(direct_inputs(false, Some(1)), None);
        assert_eq!(direct_inputs(true, Some(1)), Some(1));
        assert_eq!(direct_inputs(false, None::<u32>), None);
    }

    #[test]
    fn experimental_paths_preserve_default_and_reject_failed_fields() {
        assert_eq!(WarpPath::for_generation(true, false, false), Some(WarpPath::FrameGeneration));
        assert_eq!(WarpPath::for_generation(true, true, false), Some(WarpPath::RotationField));
        assert_eq!(WarpPath::for_generation(true, true, true), None);
        assert_eq!(WarpPath::for_generation(false, false, false), None);
        assert_eq!(WarpPath::for_generation(false, true, false), None);
        assert_eq!(WarpPath::Direct.radius(2.0), 2.0);
        assert_eq!(WarpPath::FrameGeneration.radius(2.0), 2.0);
        assert_eq!(WarpPath::RotationField.radius(2.0), 0.0);
        // Unset or not a whole number: the 96 px default. Explicit 0 disables.
        for value in [None, Some(""), Some("-96"), Some("NaN"), Some("bad")] {
            assert_eq!(margin_pixels(value), 96, "{value:?}");
        }
        for value in [Some("0"), Some(" 0 "), Some("1"), Some("7")] {
            assert_eq!(margin_pixels(value), 0, "{value:?}");
        }
        assert_eq!(margin_pixels(Some(" 96 ")), 96);
        assert_eq!(margin_pixels(Some("99")), 96);
        assert_eq!(margin_pixels(Some("1024")), 256);
    }

    #[test]
    fn enabled_mode_defaults_combine_with_dlss_g_and_switches_still_disable() {
        // MODE itself stays off by default.
        assert_eq!(Mode::from_u8(Mode::Off as u8), Mode::Off);
        // WITH_FG and FG_FIELD: on unless explicitly disabled.
        assert!(switch(None, true));
        for off in ["0", "off", " FALSE ", "no"] {
            assert!(!switch(Some(off), true), "{off}");
        }
        for on in ["1", "on", "True", "yes"] {
            assert!(switch(Some(on), false), "{on}");
        }
        for other in ["", "2", "maybe"] {
            assert!(switch(Some(other), true) && !switch(Some(other), false), "{other}");
        }
    }

    #[test]
    fn reach_prefers_a_valid_environment_value_then_the_setting_then_1_9() {
        assert_eq!(resolve_reach(None, None), 1.9);
        assert_eq!(resolve_reach(None, Some(3.0)), 3.0);
        assert_eq!(resolve_reach(Some(" 2.5 "), Some(3.0)), 2.5);
        assert_eq!(resolve_reach(Some("bad"), Some(3.0)), 3.0);
        assert_eq!(resolve_reach(Some("NaN"), None), 1.9);
        assert_eq!(resolve_reach(None, Some(f32::INFINITY)), 1.9);
        assert_eq!(resolve_reach(None, Some(0.1)), 0.5);
        assert_eq!(resolve_reach(Some("40"), None), 15.0);
    }

    #[test]
    fn slow_fade_suppresses_invisible_leads_and_keeps_visible_ones() {
        let deg = |d: f64| d.to_radians();
        assert_eq!(slow_fade(0.0), 0.0);
        assert_eq!(slow_fade(deg(0.9)), 0.0);
        assert_eq!(slow_fade(deg(1.0)), 0.0);
        assert!((slow_fade(deg(2.5)) - 0.5).abs() < 1e-9);
        assert_eq!(slow_fade(deg(4.0)), 1.0);
        assert_eq!(slow_fade(deg(90.0)), 1.0);
        assert_eq!(slow_fade(-deg(90.0)), 0.0, "callers pass a magnitude");
        let mut last = 0.0;
        for d in 0..=50 {
            let f = slow_fade(deg(f64::from(d) * 0.1));
            assert!(f >= last);
            last = f;
        }
    }

    #[test]
    fn calibrator_weight_eases_up_and_down_without_jumps() {
        let mut cal = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        let scale = 0.001;
        let mut last = 0.0;
        let mut steps = 0;
        for _ in 0..40 {
            cal.measure(20.0, 20.0 * scale);
            let w = cal.weighted_scale() / scale;
            assert!(w >= last - 1e-12 && w - last <= 0.35 + 1e-9, "{last} -> {w}");
            if w > 0.0 && w < 0.95 {
                steps += 1;
            }
            last = w;
        }
        assert!(cal.is_trusted() && last > 0.99 && steps >= 4, "{last} after {steps} steps");
        // Misses cut trust by 3 a frame; the weight then decays at most
        // halfway a frame instead of dropping to zero.
        let mut fell = false;
        for _ in 0..24 {
            cal.measure(20.0, -20.0 * scale);
            let w = cal.weighted_scale() / scale;
            // Trust above the gate still holds the weight for the first misses.
            assert!(w >= 0.5 * last - 1e-12, "{last} -> {w}");
            fell |= w < last;
            last = w;
        }
        assert!(fell && last < 0.01, "{last}");
        cal.reset();
        assert_eq!(cal.eased, 0.0);
    }

    #[test]
    fn telemetry_never_claims_calibration_when_blocked_or_failed() {
        let stats = |state| OverlayStats {
            state, with_fg: true, gpu_us: 0, age_ms: 0.0, warp_deg: 0.0,
        };
        for state in [
            WarpState::MissingDll, WarpState::NgxFailed, WarpState::BlockedByFg, WarpState::FieldRefused,
            WarpState::Stretched, WarpState::Ready, WarpState::Active,
        ] {
            let text = stats(state).status();
            assert!(!text.contains("calibrating"), "{state:?}: {text}");
            assert!(!text.is_empty(), "{state:?}");
        }
        assert!(stats(WarpState::CalibratingMouse).status().contains("calibrating mouse"));
        assert!(stats(WarpState::MissingDll).status().contains("nvngx_latewarp.dll"));
        assert!(stats(WarpState::NgxFailed).status().contains("NGX feature 15 failed"));
        assert!(stats(WarpState::BlockedByFg).status().contains("FSR/XeSS"));
        let env_off = OverlayStats { with_fg: false, ..stats(WarpState::BlockedByFg) };
        assert!(env_off.status().contains("LARP_FRAME_WARP_WITH_FG=0"));
        let ready_after_warp = OverlayStats { gpu_us: 120, age_ms: 9.5, warp_deg: 0.4, ..stats(WarpState::Ready) };
        assert!(ready_after_warp.status().contains("ready"));
        let warped = OverlayStats { state: WarpState::Active, ..ready_after_warp };
        assert!(warped.status().contains("120 us GPU"));
        // The F10 status row is 74 columns wide.
        let widest = OverlayStats { gpu_us: 50_000, age_ms: 100.0, warp_deg: 15.0, ..warped };
        for s in (0..8).map(|v| OverlayStats { state: WarpState::from_u8(v), ..widest }).chain([env_off]) {
            assert!(s.status().chars().count() <= 74, "{}", s.status());
        }
        for v in 0..=8 {
            let state = WarpState::from_u8(v);
            assert_eq!(state as u8, if v == 8 { 0 } else { v });
            assert_eq!(state.working(), matches!(state, WarpState::Ready | WarpState::Active));
        }
    }

    #[test]
    fn notes_are_ignored_while_off_and_a_resize_clears_only_a_refused_field() {
        // MODE is process-wide and stays off in unit tests: notes are dropped.
        assert!(!active());
        note(WarpState::Stretched);
        assert_ne!(WarpState::from_u8(STATE.load(Ordering::Relaxed)), WarpState::Stretched);
        STATE.store(WarpState::Stretched as u8, Ordering::Relaxed);
        clear_field_refused();
        assert_eq!(WarpState::from_u8(STATE.load(Ordering::Relaxed)), WarpState::Stretched);
        STATE.store(WarpState::FieldRefused as u8, Ordering::Relaxed);
        clear_field_refused();
        assert_eq!(WarpState::from_u8(STATE.load(Ordering::Relaxed)), WarpState::Ready);
        assert!(overlay_stats().is_none() && status().is_empty());
    }

    pub(super) fn test_view(pos: [f64; 3], yaw_right: f64, pitch_up: f64) -> View {
        let base = View {
            to_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [pos[0], pos[1], pos[2], 1.0],
            ],
            from_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-pos[0], -pos[2], pos[1], 1.0],
            ],
            to_clip: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.7777778, 0.0, 0.0],
                [0.0, 0.0, 0.0001, -1.0],
                [0.0, 0.0, 0.1, 0.0],
            ],
            from_clip: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.5625, 0.0, 0.0],
                [0.0, 0.0, 0.0, 10.0],
                [0.0, 0.0, -1.0, 0.001],
            ],
            near: 0.1,
            far: 1000.0,
            fov: 1.0,
            aspect: 16.0 / 9.0,
        };
        if yaw_right == 0.0 && pitch_up == 0.0 {
            base
        } else {
            build_target_view(&base, yaw_right, pitch_up)
        }
    }

    #[test]
    fn mode_parser_handles_reflex2_aliases_and_defaults_off() {
        assert_eq!(Mode::parse("off"), Some(Mode::Off));
        assert_eq!(Mode::parse("0"), Some(Mode::Off));
        assert_eq!(Mode::parse("default"), Some(Mode::Off));
        assert_eq!(Mode::parse("on"), Some(Mode::On));
        assert_eq!(Mode::parse("native"), Some(Mode::On));
        assert_eq!(Mode::parse("1"), Some(Mode::On));
        assert_eq!(Mode::parse("auto"), Some(Mode::On));
        assert_eq!(Mode::parse("nvidia"), Some(Mode::On));
        assert_eq!(Mode::parse("reflex2"), Some(Mode::On));
        assert_eq!(Mode::parse("bogus"), None);
    }

    #[test]
    fn axis_calibrator_learns_scale_and_gates_trust() {
        let mut cal = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        assert!(!cal.is_trusted());
        let true_scale = 0.0018_f64;
        for _ in 0..20 {
            cal.measure(20.0, 20.0 * true_scale);
        }
        assert!(cal.is_trusted());
        assert!((cal.per_unit() - true_scale).abs() < 1e-6);

        // Sudden unpredicted camera jump (cutscene / smoothing mismatch) cuts trust.
        for _ in 0..5 {
            cal.measure(20.0, 20.0 * true_scale * 2.5);
        }
        assert!(!cal.is_trusted());
    }

    #[test]
    fn target_view_rotation_matches_observed_delta() {
        let v0 = test_view([10.0, 20.0, 1.8], 0.0, 0.0);
        let v1 = build_target_view(&v0, 0.03, 0.015);
        let (dyaw, dpitch, pos_jump) = observed_camera_delta(&v0, &v1);
        assert!((dyaw - 0.03).abs() < 1e-5, "dyaw={dyaw}");
        assert!((dpitch - 0.015).abs() < 1e-5, "dpitch={dpitch}");
        assert!(pos_jump < 1e-9);
    }

    #[test]
    fn diagonal_turn_respects_radial_limit() {
        let limit = 1.9_f64.to_radians();
        let [x, y] = radial_clamp([0.2, -0.1], limit);
        assert!(x.hypot(y) < limit && x.hypot(y) > 0.95 * limit);
        assert!((x + 2.0 * y).abs() < 1e-10);
        assert_eq!(radial_clamp([f64::NAN, 0.0], limit), [0.0; 2]);
    }

    #[test]
    fn orbit_preserves_pivot_and_rejects_unrelated_translation() {
        let mut v = test_view([15.0, 10.0, 2.0], 0.0, 0.0);
        let mut orbit = Orbit::default();
        for _ in 0..12 {
            let next = orbit_view(&v, 0.01, 0.003, 3.0);
            for i in 0..3 {
                let pivot = |v: &View| v.to_world[3][i] - 3.0 * v.to_world[2][i];
                assert!((pivot(&v) - pivot(&next)).abs() < 1e-9);
                assert!((dot3(axis(&next, 3), axis(&next, i)) + next.from_world[3][i]).abs() < 1e-9);
            }
            orbit.observe(&v, &next, true);
            v = next;
        }
        assert!((orbit.effective() - 3.0).abs() < 1e-8);
        let mut bad = orbit_view(&v, 0.01, 0.0, 0.0);
        bad.to_world[3][2] += 0.5;
        for _ in 0..3 { orbit.observe(&v, &bad, true); }
        assert_eq!(orbit.effective(), 0.0);
        let far = orbit_view(&v, 0.2, 0.1, 5.5);
        assert!(observed_camera_delta(&v, &far).2 <= 0.050001);
    }

    #[test]
    fn steep_pitch_and_yaw_wrap_use_world_z() {
        let v = test_view([0.0; 3], 3.13, -1.16);
        let next = build_target_view(&v, 0.04, -0.01);
        let (yaw, pitch, _) = observed_camera_delta(&v, &next);
        assert!((yaw - 0.04).abs() < 1e-8 && (pitch + 0.01).abs() < 1e-8);
    }

    #[test]
    fn delayed_input_never_rewinds_past_the_consumed_packet() {
        let mut t = PoseTracker::new(CameraTuning::parse(None, None));
        t.push_mouse(10, 3, 5);
        t.consume_mouse(11);
        let base = t.consumed;
        t.push_mouse(12, 10, 20);
        t.push_mouse(13, 20, 30);
        assert_eq!(t.live_mouse_at(5, base), (3, 5));
        assert_eq!(t.live_mouse_at(12, base), (10, 20));
        assert_eq!(t.live_mouse_at(14, base), (20, 30));
        assert_eq!((t.consumed.mouse_x, t.consumed.mouse_y), (3, 5));
    }

    #[test]
    fn missed_present_discards_prediction_even_within_the_camera_time_limit() {
        let mut tracker = PoseTracker::new(CameraTuning::parse(None, None));
        let v = test_view([0.0; 3], 0.0, 0.0);
        let c = ConsumedInput { first: true, frame_ns: 10_000_000, ..Default::default() };
        tracker.predict(&v, c, c.frame_ns, 0, false);
        tracker.correction = [0.01, -0.02];
        tracker.latest = Some((v, c));
        tracker.cam_rate = [0.4, -0.1];
        tracker.cam_rate_ns = c.frame_ns;
        tracker.stick_mean = [0.5, 0.2];
        tracker.frame_s = 0.02;
        tracker.span = 0.008;
        tracker.missed_present();
        assert!(tracker.prev_view.is_none() && tracker.prev_consumed.is_none() && tracker.latest.is_none());
        assert_eq!(tracker.correction, [0.0; 2]);
        assert_eq!((tracker.cam_rate, tracker.cam_rate_ns), ([0.0; 2], 0));
        assert_eq!((tracker.stick_mean, tracker.frame_s, tracker.span), ([0.0; 2], 0.0, 0.0));
        let c2 = ConsumedInput { frame_ns: 30_000_000, mouse_x: 10, ..c };
        let p = tracker.predict(&build_target_view(&v, 0.01, 0.0), c2, c2.frame_ns, 0, false);
        assert_eq!(p.observed, [0.0; 2]);
        assert_eq!(p.turn, [0.0; 2]);
        assert_eq!(tracker.prev_consumed.unwrap().frame_ns, c2.frame_ns);
    }

    #[test]
    fn newer_view_consumes_its_input_once_and_cuts_clear_prediction() {
        let mut tracker = PoseTracker::new(CameraTuning::parse(None, None));
        let v = test_view([0.0; 3], 0.0, 0.0);
        let c = ConsumedInput { first: true, frame_ns: 10_000_000, mouse_ts: 9_000_000,
            scale: [0.001, -0.001], ..Default::default() };
        tracker.predict(&v, c, c.frame_ns, 0, false);
        let c2 = ConsumedInput { frame_ns: 30_000_000, mouse_ts: 29_000_000, mouse_x: 10, ..c };
        let c3 = ConsumedInput { frame_ns: 50_000_000, mouse_ts: 49_000_000, mouse_x: 20, ..c };
        tracker.latest = Some((build_target_view(&v, 0.02, 0.0), c3));
        tracker.push_mouse(48_000_000, 20, 0);
        let pred = tracker.predict(&build_target_view(&v, 0.01, 0.0), c2, 51_000_000, 0, false);
        assert!(pred.newer && (pred.raw[0] - 0.01).abs() < 1e-8);
        assert!(pred.turn[0] > 0.0 && pred.radius == 0.0);
        assert_eq!(tracker.predict(&v, c3, 52_000_000, 0, true).turn, [0.0; 2]);
    }

    #[test]
    fn confidence_and_zoom_recalibrate_without_an_on_off_threshold() {
        let mut a = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        a.observe_mouse(10.0, 0.01, 0.001, 0.0);
        assert!(a.weighted_scale() > 0.0 && a.weighted_scale() < 0.001);
        a.observe_mouse(10.0, -0.005, -0.0005, 0.001);
        assert!(a.weighted_scale() < 0.0 && a.weighted_scale() > -0.0005);
    }

    #[test]
    fn soft_clamp_stays_below_gather_threshold() {
        let lim = 1.9_f64.to_radians();
        assert!((soft_clamp(0.01, lim) - 0.01).abs() < 1e-9);
        assert!(soft_clamp(0.5, lim) < lim);
        assert!(soft_clamp(-0.5, lim) > -lim);
    }
}
