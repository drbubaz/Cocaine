//! Intel XeSS frame generation (`LARP_XESS_FG=<2..4>`, the multiplier: 2x to 4x, within what the card offers) from
//! Intel's `libxess_fg.dll` and `libxell.dll` in `LARP_XESS_PATH`. Unlike [`crate::dlssfg`], whose own pacer shows
//! the frames it generates, XeSS FG is a swap chain: Intel's proxy is made in place of ours ([`swap_chain`]) and
//! generates and paces the frames itself at each present. It needs Intel's latency library (XeLL) beside it, whose
//! markers carry each frame's present id.
//!
//! Each frame's inputs are the ones the upscaler's dispatch gives frame generation ([`crate::dlssfg::dispatched`]:
//! our copies of its depth and motion vectors, its jitter and motion-vector scale, the camera), tagged on the list
//! that copies the frame into the back buffer ([`tag`]), with the picture before the title's interface planes as the
//! HUD-less picture: the interface is kept out of the generated frames. Works with any upscaler of the layer's (FSR,
//! XeSS, DLSS), not with the title's own (no dispatch of ours gives the inputs).
//!
//! Ported from MrEikka/jaxe (GPL-3.0, as larp), `crates/jaxe-gpu/src/xefg.rs`. While its swap chain presents,
//! FSR/DLSS frame generation ([`crate::dlssfg`]) and AMD's swap chain ([`crate::fsrfg`]) stay off: one generator.
//!
//! What a run can change and what only a start can: Intel's swap chain is made with the game's window, so picking
//! XeSS in F10 takes effect at the next start ([`startup_only`]). Once it presents, the multiplier and off/on are
//! taken live ([`ask`]). Should it fail to start, FSR frame generation stands in for the session ([`fell_back`]) and
//! F10 says why ([`menu_status`]). Intel's results above zero are warnings the call still did its work with (an old
//! driver, off-Intel cards), not failures ([`succeeded`]).

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATES, ID3D12CommandQueue, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{
    DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING, IDXGIFactory2, IDXGISwapChain3, IDXGISwapChain4,
};
use windows::core::{GUID, Interface};

type Handle = *mut c_void;
type LogFn = unsafe extern "C" fn(*const c_char, u32, *mut c_void);

const SUCCESS: i32 = 0;
/// The most pictures to each of the title's any card is offered (Intel Arc: 4x).
const MOST_MULTIPLIER: u32 = 4;
/// Intel's libraries, both needed, in one folder.
const FILES: [&str; 2] = ["libxess_fg.dll", "libxell.dll"];
// xefg_swapchain.h, xefg_swapchain_d3d12.h, xell.h (XeSS SDK 3.0).
const INIT_INVERTED_DEPTH: u32 = 1 << 0;
const INIT_HIGH_RES_MV: u32 = 1 << 2;
const INIT_JITTERED_MV: u32 = 1 << 4;
const RES_HUDLESS_COLOR: u32 = 0;
const RES_DEPTH: u32 = 1;
const RES_MOTION_VECTOR: u32 = 2;
const RV_ONLY_NOW: u32 = 1;
const UI_MODE_BACKBUFFER_HUDLESS: u32 = 4;
const LOG_WARNING: u32 = 2;
const XELL_SIMULATION_START: u32 = 0;
const XELL_SIMULATION_END: u32 = 1;
const XELL_RENDERSUBMIT_START: u32 = 2;
const XELL_RENDERSUBMIT_END: u32 = 3;
const XELL_PRESENT_START: u32 = 4;
const XELL_PRESENT_END: u32 = 5;

#[repr(C)]
struct InitParams {
    application_swap_chain: *mut c_void,
    init_flags: u32,
    max_interpolated_frames: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
    ui_mode: u32,
}

#[repr(C)]
struct ResourceData {
    kind: u32,
    validity: u32,
    base: [u32; 2],
    size: [u32; 2],
    resource: *mut c_void,
    incoming_state: i32,
}

#[repr(C)]
struct FrameConstants {
    view: [f32; 16],
    projection: [f32; 16],
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    reset_history: u32,
    frame_render_time: f32,
}

#[repr(C)]
#[derive(Default)]
struct PresentStatus {
    frames_presented: u32,
    frame_gen_result: i32,
    is_frame_gen_enabled: u32,
}

#[repr(C)]
#[derive(Default)]
struct Properties {
    required_descriptor_count: u32,
    temp_buffer_heap_size: u64,
    temp_texture_heap_size: u64,
    constant_buffer_size: u64,
    max_supported_interpolations: u32,
}

#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

#[repr(C)]
struct SleepParams {
    minimum_interval_us: u32,
    bits: u32,
}

const _: () = {
    assert!(size_of::<InitParams>() == 72);
    assert!(size_of::<ResourceData>() == 40);
    assert!(size_of::<FrameConstants>() == 152);
    assert!(size_of::<Properties>() == 40);
};

type Destroy = unsafe extern "C" fn(Handle) -> i32;

// SDK 3.0.2 releases proxy COM references, then FG, then XeLL. Guards are
// created in the reverse order and disarmed only when Running takes over.
struct Owned(Handle, Destroy);

impl Owned {
    fn transfer(self) -> Handle {
        std::mem::ManuallyDrop::new(self).0
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: a successful create handed this guard sole ownership.
        unsafe { (self.1)(self.0) };
    }
}

struct Api {
    destroy: Destroy,
    xell_destroy: Destroy,
    create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    set_logging: unsafe extern "C" fn(Handle, u32, LogFn, *mut c_void) -> i32,
    set_latency: unsafe extern "C" fn(Handle, Handle) -> i32,
    init_from_desc: unsafe extern "C" fn(Handle, HWND, *const DXGI_SWAP_CHAIN_DESC1, *const c_void, *mut c_void, *mut c_void, *const InitParams) -> i32,
    swap_chain_ptr: unsafe extern "C" fn(Handle, *const GUID, *mut *mut c_void) -> i32,
    properties: unsafe extern "C" fn(Handle, *mut Properties) -> i32,
    set_interpolated: unsafe extern "C" fn(Handle, u32) -> i32,
    set_enabled: unsafe extern "C" fn(Handle, u32) -> i32,
    tag_resource: unsafe extern "C" fn(Handle, *mut c_void, u32, *const ResourceData) -> i32,
    tag_constants: unsafe extern "C" fn(Handle, u32, *const FrameConstants) -> i32,
    set_present_id: unsafe extern "C" fn(Handle, u32) -> i32,
    last_status: unsafe extern "C" fn(Handle, *mut PresentStatus) -> i32,
    xell_create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    xell_sleep_mode: unsafe extern "C" fn(Handle, *const SleepParams) -> i32,
    xell_sleep: unsafe extern "C" fn(Handle, u32) -> i32,
    xell_marker: unsafe extern "C" fn(Handle, u32, u32) -> i32,
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();
static VERSION: OnceLock<String> = OnceLock::new();

/// The multiplier asked for at startup (`LARP_XESS_FG` or `settings.ini` `frame_generator = xess`:
/// 2 to 4; anything else: off). Settled at its first read, which comes after the settings file is read
/// (`larp_hle::settings::load`, before the host device and its swap chain are made).
fn asked() -> u32 {
    static ASKED: OnceLock<u32> = OnceLock::new();
    *ASKED.get_or_init(|| parse_asked(std::env::var("LARP_XESS_FG").ok().as_deref(), crate::dlssfg::asked_xess_multiplier()))
}

/// `LARP_XESS_FG` (`2`, `3x`, ...; any other text turns it off) where set, else the settings' multiplier.
fn parse_asked(env: Option<&str>, settings: u32) -> u32 {
    match env.map(str::trim) {
        Some(v) if !v.is_empty() => {
            v.trim_end_matches(['x', 'X']).trim().parse().ok().filter(|n| (2..=MOST_MULTIPLIER).contains(n)).unwrap_or(0)
        }
        _ => settings,
    }
}

/// No multiplier asked from the menu since Intel's swap chain was made: the startup one holds.
const LIVE_UNSET: u32 = u32::MAX;
/// The multiplier asked from the menu while Intel's swap chain presents (0: paused).
static LIVE: AtomicU32 = AtomicU32::new(LIVE_UNSET);

/// From the menu (`frame_generation`, the frames generated to each of the title's: 0 off, 1 to 3): taken live
/// while Intel's swap chain presents (the next frame pauses, resumes or changes the multiplier within what the card
/// offers); before it does, the startup choice is the settings file's.
pub fn ask(generated: u32) {
    if presents() {
        LIVE.store(live_multiplier(generated), Relaxed);
    }
}

fn live_multiplier(generated: u32) -> u32 {
    if generated == 0 { 0 } else { (generated + 1).min(MOST_MULTIPLIER) }
}

/// The multiplier wanted now: the menu's since the swap chain was made, else the startup one.
fn wanted() -> u32 {
    wanted_of(LIVE.load(Relaxed), asked())
}

fn wanted_of(live: u32, asked: u32) -> u32 {
    if live == LIVE_UNSET { asked } else { live }
}

/// XeSS frame generation is asked for in this run (the upscaler dispatch then gathers its inputs).
pub(crate) fn on() -> bool {
    asked() > 0
}

/// Intel's swap chain presents in this run (made at the swap chain's creation). Read without [`RUNNING`]'s lock: the
/// presenting thread holds it through XeLL's wait ([`begin`]), and other threads ask this each frame.
pub fn presents() -> bool {
    startup() == Startup::Active
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Startup {
    Disabled,
    Pending,
    Active,
    PlainFallback,
}

static STARTUP: AtomicU8 = AtomicU8::new(Startup::Pending as u8);

fn phase(requested: bool, state: u8) -> Startup {
    if !requested {
        Startup::Disabled
    } else if state == Startup::Active as u8 {
        Startup::Active
    } else if state == Startup::PlainFallback as u8 {
        Startup::PlainFallback
    } else {
        Startup::Pending
    }
}

fn startup() -> Startup {
    phase(on(), STARTUP.load(Acquire))
}

pub(crate) fn reserves_latency() -> bool {
    matches!(startup(), Startup::Pending | Startup::Active)
}

/// Why Intel's swap chain could not be made in this run, once it could not.
static FAILED: OnceLock<String> = OnceLock::new();

/// Intel's swap chain was asked for in this run and could not be made: why.
pub fn failed() -> Option<String> {
    (startup() == Startup::PlainFallback).then(|| FAILED.get().cloned().unwrap_or_default())
}

/// FSR frame generation stands in for a XeSS that could not start ([`fall_back`]).
static FELL_BACK: AtomicBool = AtomicBool::new(false);

/// FSR frame generation was asked for in place of a XeSS that could not start.
pub fn fell_back() -> bool {
    FELL_BACK.load(Relaxed)
}

/// XeSS frame generation can only come or go with a start: Intel's swap chain does not present in this run, and
/// nothing stands in for it. A frame generation choice made now for XeSS waits for the next start.
pub fn startup_only() -> bool {
    !presents() && !fell_back()
}

/// Intel's two libraries are in a folder a start loads them from ([`resolve_xess_dir`]).
pub fn installed() -> bool {
    static FOUND: OnceLock<bool> = OnceLock::new();
    *FOUND.get_or_init(|| resolve_xess_dir().is_ok())
}

/// The frames shown to each of the title's while XeSS FG generates now (0: not generating).
static SHOWN_EACH: AtomicU32 = AtomicU32::new(0);
/// The highest multiplier Intel's SDK offers on this GPU (2x on NVIDIA/AMD), whatever was asked for, so the
/// overlay, F10 and logs can explain a higher one. 0 until the swap chain is made.
static MOST: AtomicU32 = AtomicU32::new(0);
static GENERATED: AtomicU64 = AtomicU64::new(0);

/// Why generation is paused while Intel's swap chain presents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Pause {
    /// Not paused (generating, or about to).
    None,
    /// No inputs: the layer's upscaler did not dispatch this frame.
    NoInputs,
    /// The frame's depth or motion vectors are of another kind than the swap chain was made for.
    Mismatch,
    /// Intel's library refused the frame's inputs.
    Tagging,
    /// Intel's library could not generate the last frame.
    Generating,
    /// Frame generation set to off in the menu.
    Off,
}

impl Pause {
    const ALL: [Pause; 6] = [Pause::None, Pause::NoInputs, Pause::Mismatch, Pause::Tagging, Pause::Generating, Pause::Off];

    fn from_u8(v: u8) -> Pause {
        Pause::ALL.get(usize::from(v)).copied().unwrap_or(Pause::None)
    }
}

static PAUSED: AtomicU8 = AtomicU8::new(Pause::None as u8);

fn pause(why: Pause) {
    PAUSED.store(why as u8, Relaxed);
}

/// For the overlay: XeSS FG's version and the multiplier while it generates.
pub(crate) fn status() -> Option<(String, u32)> {
    if !presents() { return None; }
    let each = SHOWN_EACH.load(Relaxed);
    (each > 1).then(|| (VERSION.get().cloned().unwrap_or_default(), each))
}

/// If XeSS FG runs below the multiplier wanted (Intel caps non-Intel GPUs at 2x), `(wanted, most)`.
pub(crate) fn capped() -> Option<(u32, u32)> {
    if !presents() { return None; }
    held_to(wanted(), most())
}

fn held_to(asked: u32, most: u32) -> Option<(u32, u32)> {
    (most > 0 && asked > most).then_some((asked, most))
}

/// The highest multiplier on this GPU while [`presents`] (0 before).
pub(crate) fn most() -> u32 {
    MOST.load(Relaxed)
}

/// What F10 and the overlay say of XeSS frame generation, from these facts of the run ([`facts`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Facts {
    /// The multiplier wanted now (the menu's since the swap chain was made).
    wanted: u32,
    phase: Startup,
    /// Pictures shown to each of the title's now (0 or 1: none generated).
    shown: u32,
    pause: Pause,
    /// The highest multiplier on this card (0: not known).
    most: u32,
    installed: bool,
    version: String,
    failed: String,
    fell_back: bool,
}

fn facts() -> Facts {
    Facts {
        wanted: wanted(),
        phase: startup(),
        shown: SHOWN_EACH.load(Relaxed),
        pause: Pause::from_u8(PAUSED.load(Relaxed)),
        most: most(),
        installed: installed(),
        version: VERSION.get().cloned().unwrap_or_default(),
        failed: FAILED.get().cloned().unwrap_or_default(),
        fell_back: fell_back(),
    }
}

/// F10's line for frame generation where XeSS is in play: Intel's swap chain asked for at startup (made, failed,
/// or about to be), or `chosen` (the generator this run's settings name is XeSS) with frames asked for
/// (`generating`: the frames generated to each of the title's this run asks, 0 none). `None`: XeSS has nothing to
/// say; the layer's own generators' line ([`crate::dlssfg::status`]) stands.
///
/// A line that a restart would change starts "Restart required", which F10 shows as a banner.
pub fn menu_status(chosen: bool, generating: u32) -> Option<String> {
    describe(&facts(), chosen, generating)
}

fn describe(f: &Facts, chosen: bool, generating: u32) -> Option<String> {
    let name = if f.version.is_empty() { "XeSS FG".to_owned() } else { format!("XeSS FG {}", f.version) };
    let held = match held_to(f.wanted, f.most) {
        Some((asked, most)) => format!(" {asked}x was asked; Intel offers {most}x on this card (3x and 4x need Intel Arc)."),
        None => String::new(),
    };
    let missing = "XeSS FG needs libxess_fg.dll and libxell.dll together in the xess folder beside the game's program, or in the folder LARP_XESS_PATH names.";
    Some(match f.phase {
        Startup::Active => match f.pause {
            _ if f.shown > 1 => format!(
                "{name} generates {}x: Intel's swap chain paces the frames, with XeLL in place of Reflex.{held}",
                f.shown
            ),
            Pause::Off => "XeSS FG is paused (frame generation off). Pick 2x to resume at once.".to_owned(),
            Pause::Mismatch => "XeSS FG is paused: the game's depth or motion vectors are not the kind its swap chain was made for. The log has the details.".to_owned(),
            Pause::Tagging => "XeSS FG is paused: Intel's library refused this frame's inputs. The log has the details.".to_owned(),
            Pause::Generating => "XeSS FG could not generate the last frame and retries at the next.".to_owned(),
            Pause::None | Pause::NoInputs => format!(
                "{name} is on, waiting for frames: it generates from the layer's upscaler, so Upscaler must be DLSS, FSR or XeSS (not the game's default).{held}"
            ),
        },
        Startup::PlainFallback => {
            let why = if f.installed { format!("XeSS FG could not start this session ({}).", f.failed) } else { missing.to_owned() };
            let then = if f.fell_back {
                " FSR frame generation stands in until then."
            } else {
                " Frames are shown without generation until then."
            };
            format!("Restart required: {why}{then} Fix it and restart, or pick DLSS or FSR.")
        }
        Startup::Pending => "XeSS FG starts when the game's window is made.".to_owned(),
        Startup::Disabled if chosen && generating > 0 => {
            if f.installed {
                // Chosen at launch and not asked for: LARP_XESS_FG turned it off.
                format!(
                    "Restart required: XeSS FG {}x is chosen but did not start with this session (LARP_XESS_FG can turn it off). Intel's swap chain is made only at launch.",
                    live_multiplier(generating)
                )
            } else {
                format!("Restart required: {missing}")
            }
        }
        Startup::Disabled => return None,
    })
}

/// The overlay's frame generation pill where XeSS is in play: its rate while it generates, else what holds it.
pub(crate) fn badge() -> Option<String> {
    badge_of(&facts())
}

fn badge_of(f: &Facts) -> Option<String> {
    match f.phase {
        Startup::Active if f.shown > 1 => Some(format!("XeSS FG {}x", f.shown)),
        Startup::Active if f.pause == Pause::Off => None,
        Startup::Active => Some("XeSS FG waiting".to_owned()),
        // FSR's own pill says what stands in.
        Startup::PlainFallback if f.fell_back => None,
        Startup::PlainFallback => Some("XeSS FG failed".to_owned()),
        Startup::Pending | Startup::Disabled => None,
    }
}

/// The folder Intel's libraries load from: the first of `LARP_XESS_PATH`, `xess\` beside the program and the
/// program's own folder that holds both. `LARP_XESS_PATH` may name a folder with only `libxess.dll` (for XeSS
/// super resolution, [`crate::xess`]): frame generation then still finds its libraries beside the program.
fn resolve_xess_dir() -> Result<std::path::PathBuf, String> {
    let program = std::env::current_exe().ok().and_then(|p| p.parent().map(std::path::Path::to_path_buf));
    let env = std::env::var("LARP_XESS_PATH").ok().map(|p| p.trim().to_owned()).filter(|p| !p.is_empty());
    let candidates: Vec<std::path::PathBuf> = env
        .map(std::path::PathBuf::from)
        .into_iter()
        .chain(program.iter().flat_map(|p| [p.join("xess"), p.clone()]))
        .collect();
    pick_dir(&candidates, |dir| FILES.iter().all(|f| dir.join(f).is_file()))
}

fn pick_dir(candidates: &[std::path::PathBuf], holds_both: impl Fn(&std::path::Path) -> bool) -> Result<std::path::PathBuf, String> {
    candidates.iter().find(|dir| holds_both(dir)).cloned().ok_or_else(|| {
        let looked: Vec<String> = candidates.iter().map(|d| d.display().to_string()).collect();
        format!(
            "{} not found together in {} (put both in xess\\ beside the program, or name their folder in LARP_XESS_PATH)",
            FILES.join(" and "),
            if looked.is_empty() { "no folder".to_owned() } else { looked.join(", ") }
        )
    })
}

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let dir = resolve_xess_dir()?;
    let dir = dir.to_string_lossy();
    let open = |name: &str| -> Result<_, String> {
        let path = format!(r"{}\{name}", dir.trim_end_matches(['\\', '/']));
        let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if module.is_null() { Err(format!("no {path}")) } else { Ok(module) }
    };
    let xell = open("libxell.dll")?;
    let fg = open("libxess_fg.dll")?;
    let find = |m, name: &CStr| -> Result<usize, String> {
        // SAFETY: a loaded module and a terminated name.
        unsafe { GetProcAddress(m, name.as_ptr().cast()) }.map(|f| f as usize).ok_or_else(|| format!("no {}", name.to_string_lossy()))
    };
    macro_rules! f {
        ($m:expr, $n:literal) => {
            // SAFETY: the SDK's export of the field's signature.
            unsafe { std::mem::transmute::<usize, _>(find($m, $n)?) }
        };
    }
    let mut v = Version::default();
    let get_version: unsafe extern "C" fn(*mut Version) -> i32 = f!(fg, c"xefgSwapChainGetVersion");
    // SAFETY: room for the answer.
    if succeeded(unsafe { get_version(&mut v) }) {
        let _ = VERSION.set(format!("{}.{}.{}", v.major, v.minor, v.patch));
    }
    Ok(Api {
        destroy: f!(fg, c"xefgSwapChainDestroy"),
        xell_destroy: f!(xell, c"xellDestroyContext"),
        create: f!(fg, c"xefgSwapChainD3D12CreateContext"),
        set_logging: f!(fg, c"xefgSwapChainSetLoggingCallback"),
        set_latency: f!(fg, c"xefgSwapChainSetLatencyReduction"),
        init_from_desc: f!(fg, c"xefgSwapChainD3D12InitFromSwapChainDesc"),
        swap_chain_ptr: f!(fg, c"xefgSwapChainD3D12GetSwapChainPtr"),
        properties: f!(fg, c"xefgSwapChainGetProperties"),
        set_interpolated: f!(fg, c"xefgSwapChainSetNumInterpolatedFrames"),
        set_enabled: f!(fg, c"xefgSwapChainSetEnabled"),
        tag_resource: f!(fg, c"xefgSwapChainD3D12TagFrameResource"),
        tag_constants: f!(fg, c"xefgSwapChainTagFrameConstants"),
        set_present_id: f!(fg, c"xefgSwapChainSetPresentId"),
        last_status: f!(fg, c"xefgSwapChainGetLastPresentStatus"),
        xell_create: f!(xell, c"xellD3D12CreateContext"),
        xell_sleep_mode: f!(xell, c"xellSetSleepMode"),
        xell_sleep: f!(xell, c"xellSleep"),
        xell_marker: f!(xell, c"xellAddMarkerData"),
    })
}

fn api() -> Option<&'static Api> {
    match API.get_or_init(load) {
        Ok(api) => Some(api),
        Err(why) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(why, "XeSS frame generation: not loaded; frames are presented as they are");
            }
            None
        }
    }
}

unsafe extern "C" fn log(message: *const c_char, level: u32, _: *mut c_void) {
    if message.is_null() {
        return;
    }
    // SAFETY: the SDK passes a terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    if level >= 3 {
        tracing::warn!(%text, "XeSS frame generation");
    } else {
        tracing::info!(%text, "XeSS frame generation");
    }
}

/// The running context: XeSS FG's and XeLL's, the present id both carry, the flags it was made with.
struct Running {
    fg: Handle,
    xell: Handle,
    id: u32,
    flags: u32,
    enabled: bool,
    tagged: bool,
    /// The frames generated to each of the title's, as last given to Intel's swap chain.
    interpolated: u32,
    /// The most it offers on this card.
    supported: u32,
    /// The frame id last begun: given to `xellSleep`, then marked `XELL_SIMULATION_START` ([`begin`]).
    begun: Option<u32>,
    /// The title's frame time, told to Intel's swap chain with each frame ([`FrameConstants::frame_render_time`]).
    frame_time: crate::pacing::FrameTime,
    meter: Meter,
}

impl Running {
    fn new(fg: Handle, xell: Handle, flags: u32, interpolated: u32, supported: u32) -> Running {
        Running {
            fg, xell, id: 0, flags, enabled: false, tagged: false, interpolated, supported, begun: None,
            frame_time: crate::pacing::FrameTime::default(), meter: Meter::new(),
        }
    }
}

/// What a log line every 5 s says of the presents through Intel's swap chain: the times between them, the pictures
/// shown, XeLL's waits, and the frames generation paused for (no inputs, or switched off and on again).
struct Meter {
    start: std::time::Instant,
    last: Option<std::time::Instant>,
    presents: u32,
    shown: u64,
    longest_ms: f32,
    over_50: u32,
    over_100: u32,
    untagged: u32,
    pauses: u32,
    sleep_ms: f64,
    sleep_longest_ms: f32,
}

impl Meter {
    fn new() -> Meter {
        Meter {
            start: std::time::Instant::now(),
            last: None,
            presents: 0,
            shown: 0,
            longest_ms: 0.0,
            over_50: 0,
            over_100: 0,
            untagged: 0,
            pauses: 0,
            sleep_ms: 0.0,
            sleep_longest_ms: 0.0,
        }
    }

    fn presented(&mut self, shown: u32) {
        let now = std::time::Instant::now();
        if let Some(last) = self.last {
            let ms = now.duration_since(last).as_secs_f32() * 1000.0;
            self.longest_ms = self.longest_ms.max(ms);
            self.over_50 += u32::from(ms > 50.0);
            self.over_100 += u32::from(ms > 100.0);
        }
        self.last = Some(now);
        self.presents += 1;
        self.shown += u64::from(shown.max(1));
        let secs = now.duration_since(self.start).as_secs_f64();
        if secs >= 5.0 {
            tracing::info!(
                "XeSS frame generation: {:.1} presents a second, {:.1} pictures shown; between presents longest {:.1} ms, {} over 50 ms, {} over 100 ms; {} without inputs, {} paused; XeLL waited {:.1} ms a present, longest {:.1}",
                f64::from(self.presents) / secs,
                self.shown as f64 / secs,
                self.longest_ms,
                self.over_50,
                self.over_100,
                self.untagged,
                self.pauses,
                self.sleep_ms / f64::from(self.presents.max(1)),
                self.sleep_longest_ms,
            );
            let last = self.last;
            *self = Meter::new();
            self.last = last;
        }
    }
}

// SAFETY: used under the presenter's lock, one thread at a time.
unsafe impl Send for Running {}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

fn held() -> std::sync::MutexGuard<'static, Option<Running>> {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Intel's proxy swap chain for `hwnd` in place of a plain one, when XeSS FG is asked for; `None` (asked for or
/// not) leaves the plain one to the caller. Depth inverted, motion vectors at render size without jitter: the
/// title's; a frame of another kind is presented without generation.
pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    if startup() != Startup::Pending {
        return None;
    }
    let mut slot = held();
    let made = activate(asked(), &STARTUP, &MOST, &SHOWN_EACH, &FAILED, &mut slot, || build(factory, device, queue, hwnd, desc));
    if made.is_none() && startup() == Startup::PlainFallback {
        fall_back();
    }
    made
}

/// XeSS was chosen and could not start: FSR frame generation (the layer's own, on any card) stands in for the
/// session at the same multiplier where it can, rather than no frame generation at all. Streamline was left
/// unloaded for XeSS ([`on`]), so DLSS frame generation cannot. F10 says so ([`menu_status`]).
fn fall_back() {
    if FELL_BACK.swap(true, Relaxed) {
        return;
    }
    crate::dlssfg::ask_generator(Some(2));
    tracing::warn!(
        why = FAILED.get().map_or("?", String::as_str),
        "XeSS frame generation could not start; FSR frame generation stands in for this session where it can"
    );
}

// The caller holds the startup lock. Publish the owner and overlay data
// before readers can observe the final state, including on a plain retry.
fn activate<C, R>(
    requested: u32,
    state: &AtomicU8,
    most: &AtomicU32,
    shown: &AtomicU32,
    failed: &OnceLock<String>,
    slot: &mut Option<R>,
    attempt: impl FnOnce() -> Result<(C, R, u32), String>,
) -> Option<C> {
    if phase(requested != 0, state.load(Acquire)) != Startup::Pending {
        return None;
    }
    match attempt() {
        Ok((chain, running, offered)) => {
            *slot = Some(running);
            shown.store(0, Relaxed);
            most.store(offered, Relaxed);
            state.store(Startup::Active as u8, Release);
            Some(chain)
        }
        Err(why) => {
            shown.store(0, Relaxed);
            most.store(0, Relaxed);
            tracing::warn!(why, "XeSS frame generation declined the swap chain, using plain presentation");
            let _ = failed.set(why);
            state.store(Startup::PlainFallback as u8, Release);
            None
        }
    }
}

/// XeSS SDK results (`xefg_swapchain_result_t`, `xell_result_t`): 0 success, above 0 a warning the call still
/// did its work with (an old driver, a folder it did not find, a frame id it did not expect), below 0 an error.
/// Off Intel cards XeLL and Intel's swap chain answer with warnings: taking them for failures left NVIDIA and AMD
/// cards without frame generation.
fn succeeded(code: i32) -> bool {
    code >= SUCCESS
}

fn checked(stage: &str, code: i32) -> Result<(), String> {
    if !succeeded(code) {
        return Err(format!("{stage} ({code})"));
    }
    if code != SUCCESS {
        tracing::info!(stage, code, "XeSS frame generation: a warning from Intel's library; carrying on");
    }
    Ok(())
}

/// The frames to generate to each of the title's for `asked` (2 to 4), within the `supported` most: at least one,
/// also where the card says none before its first present (any card that makes the swap chain does 2x).
fn interpolations(asked: u32, supported: u32) -> u32 {
    asked.saturating_sub(1).clamp(1, supported.max(1))
}

fn build(
    factory: &IDXGIFactory2,
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Result<(IDXGISwapChain3, Running, u32), String> {
    let api = API.get_or_init(load).as_ref().map_err(|why| format!("loading: {why}"))?;
    let mut xell = null_mut();
    // SAFETY: a live device and room for the result.
    checked("XeLL create", unsafe { (api.xell_create)(device.as_raw(), &mut xell) })?;
    if xell.is_null() {
        return Err("null XeLL handle".into());
    }
    let latency = Owned(xell, api.xell_destroy);
    // `xell_sleep_params_t` (xell.h, SDK 3.0): `minimumIntervalUs`, then the bits (bit zero `bLowLatencyMode`).
    // No minimum interval: XeLL's own frame limiter would be a second clock against the title's ([`crate::frame`]
    // paces the base frame, the one owner), and Intel's guide says it does nothing in tearing mode, the layer's
    // default (`Present(0, DXGI_PRESENT_ALLOW_TEARING)`) and the one Intel's sample presents with.
    // SAFETY: XeLL owns a live context.
    checked("XeLL sleep mode", unsafe {
        (api.xell_sleep_mode)(xell, &SleepParams { minimum_interval_us: 0, bits: 1 })
    })?;
    let mut fg = null_mut();
    // SAFETY: as above.
    checked("FG create", unsafe { (api.create)(device.as_raw(), &mut fg) })?;
    if fg.is_null() {
        return Err("null FG handle".into());
    }
    let generation = Owned(fg, api.destroy);
    let flags = INIT_INVERTED_DEPTH;
    let params = InitParams {
        application_swap_chain: null_mut(),
        init_flags: flags,
        // The most the card offers (a fixed number past it is refused: "invalid argument" off Intel cards, which
        // offer one); the multiplier asked is set below within it.
        max_interpolated_frames: u32::MAX,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: null_mut(),
        texture_heap_offset: 0,
        pipeline_library: null_mut(),
        ui_mode: UI_MODE_BACKBUFFER_HUDLESS,
    };
    let mut chain = null_mut();
    // The host's description as it is, `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` included where the system allows tearing:
    // the host presents through the proxy with `DXGI_PRESENT_ALLOW_TEARING` (V-Sync off) and resizes with the same
    // flags, and either is refused by a swap chain made without the flag. Intel's swap chain takes V-Sync on and off,
    // fixed and variable refresh; with V-Sync off, the real and generated frames go to the screen as they are paced
    // (a variable-refresh screen within its range shows no tear), which on NVIDIA and AMD is a background thread of
    // Intel's that checks its pacing against the frame time it is told ([`tag`]). `LARP_VSYNC=1` presents at sync
    // interval 1, the one XeLL takes with V-Sync.
    // SAFETY: live handles; the description, factory and queue outlive the call.
    unsafe {
        if let Err(why) = checked("logging", (api.set_logging)(fg, LOG_WARNING, log, null_mut())) {
            tracing::debug!(why, "XeSS FG logging unavailable");
        }
        checked("latency binding", (api.set_latency)(fg, xell))?;
        checked("initialization", (api.init_from_desc)(fg, hwnd, desc, null(), queue.as_raw(), factory.as_raw(), &params))?;
        checked("proxy fetch", (api.swap_chain_ptr)(fg, &IDXGISwapChain4::IID, &mut chain))?;
    }
    if chain.is_null() {
        return Err("null proxy".into());
    }
    // SAFETY: successful GetSwapChainPtr returned an owned reference.
    let proxy = unsafe { IDXGISwapChain4::from_raw(chain) };
    let mut props = Properties::default();
    // SAFETY: a live FG context and room for the answer.
    checked("properties", unsafe { (api.properties)(fg, &mut props) })?;
    let supported = props.max_supported_interpolations.max(1);
    let interpolated = interpolations(asked(), supported);
    // SAFETY: the count is within the reported range.
    checked("interpolation count", unsafe { (api.set_interpolated)(fg, interpolated) })?;
    let swap_chain = proxy.cast().map_err(|e| format!("proxy cast: {e}"))?;
    let most = supported.saturating_add(1);
    tracing::info!(
        version = VERSION.get().map_or("?", String::as_str),
        asked = asked(),
        most,
        multiplier = interpolated.saturating_add(1),
        tearing = desc.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32 != 0,
        buffers = desc.BufferCount,
        "XeSS frame generation: its swap chain presents"
    );
    if asked() > most {
        tracing::warn!(asked = asked(), most, "XeSS frame generation: Intel offers at most {most}x on this card (3x and 4x need Intel Arc)");
    }
    let running = Running::new(generation.transfer(), latency.transfer(), flags, interpolated, supported);
    Ok((swap_chain, running, most))
}

fn flat(m: [[f32; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0; 16];
    for (i, row) in m.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(row);
    }
    out
}

const IDENTITY: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

/// Tags the frame about to be presented, on `list` (the one that copies it into the back buffer): its depth and
/// motion vectors, `hudless` (the picture before the interface planes, in `hudless_state`, `size`) and constants.
/// Without inputs (no dispatch of the layer's upscaler this frame) generation pauses.
///
/// Returns the depth and motion vector copies tagged: the caller holds them on the list until it has run. Intel's
/// swap chain records its reads of them into `list` (valid only now), and the copies' other holders (the layer's
/// slot, the title's list that wrote them) may let go of them before this list runs: a new pair is made when the
/// title's textures change size, and the title's list is reset once it has landed, while this one may still wait
/// on the card. Without this hold the card could read freed memory.
#[must_use]
pub(crate) fn tag(
    list: &ID3D12GraphicsCommandList,
    hudless: &ID3D12Resource,
    hudless_state: D3D12_RESOURCE_STATES,
    size: [u32; 2],
) -> Option<[ID3D12Resource; 2]> {
    let mut running = held();
    let r = running.as_mut()?;
    let api = api()?;
    let id = r.id;
    submitting(api, r);
    // Every frame, whether it generates or not, so the time stays the title's rate across pauses.
    let frame_ms = r.frame_time.tick(std::time::Instant::now());
    r.tagged = false;
    let Some(input) = crate::dlssfg::take_for_xefg() else {
        r.meter.untagged += 1;
        set_enabled(api, r, false);
        pause(if wanted() == 0 { Pause::Off } else { Pause::NoInputs });
        return None;
    };
    let want = wanted();
    if want == 0 {
        // Off from the menu: the inputs taken above are let go, the swap chain presents the title's frames.
        set_enabled(api, r, false);
        pause(Pause::Off);
        return None;
    }
    retarget(api, r, want);
    let kind = (if input.depth_inverted { INIT_INVERTED_DEPTH } else { 0 })
        | (if input.vectors_jittered { INIT_JITTERED_MV } else { 0 })
        | (if input.vectors_at_output { INIT_HIGH_RES_MV } else { 0 });
    if kind != r.flags {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(made = r.flags, frame = kind, "XeSS frame generation: the frame's motion vectors or depth are of another kind; presented as they are (said once)");
        }
        set_enabled(api, r, false);
        pause(Pause::Mismatch);
        return None;
    }
    let tag = |kind: u32, res: &ID3D12Resource, size: [u32; 2], state: D3D12_RESOURCE_STATES| ResourceData {
        kind,
        validity: RV_ONLY_NOW,
        base: [0, 0],
        size,
        resource: res.as_raw(),
        incoming_state: state.0,
    };
    let rest = crate::dlssfg::XEFG_INPUT_STATE;
    let (view, projection) = input.camera.map_or((IDENTITY, IDENTITY), |(v, p)| (flat(v), flat(p)));
    let constants = FrameConstants {
        view,
        projection,
        jitter: input.jitter,
        motion_scale: input.vectors_scale,
        reset_history: u32::from(input.reset || !r.enabled),
        // "Frame time (inverse of the current frame rate) in milliseconds, 0 if not available" (Intel's guide): off
        // Intel cards its swap chain checks its pacing of the real and generated frames against it. Smoothed, so a
        // single streaming hitch does not jolt the frames generated after it.
        frame_render_time: frame_ms,
    };
    let raw = list.as_raw();
    // SAFETY: a live context and an open list; the resources live until the list has run (the frame's copies are
    // kept by the next frame's dispatch only after this present).
    let code = unsafe {
        let mut code = (api.tag_resource)(r.fg, raw, id, &tag(RES_DEPTH, &input.depth, input.vectors_size, rest));
        if succeeded(code) {
            code = (api.tag_resource)(r.fg, raw, id, &tag(RES_MOTION_VECTOR, &input.vectors, input.vectors_size, rest));
        }
        if succeeded(code) {
            code = (api.tag_resource)(r.fg, raw, id, &tag(RES_HUDLESS_COLOR, hudless, size, hudless_state));
        }
        if succeeded(code) {
            code = (api.tag_constants)(r.fg, id, &constants);
        }
        code
    };
    if !succeeded(code) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(code, "XeSS frame generation: a frame could not be tagged; presented as it is (said once)");
        }
        set_enabled(api, r, false);
        pause(Pause::Tagging);
        // Some may have been tagged (recorded into the list) before the failure.
        return Some([input.depth, input.vectors]);
    }
    if code != SUCCESS {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(code, "XeSS frame generation: a warning tagging a frame; generating anyway (said once)");
        }
    }
    r.tagged = true;
    set_enabled(api, r, true);
    pause(Pause::None);
    Some([input.depth, input.vectors])
}

/// The multiplier `want` asked from the menu, given to Intel's swap chain while generation is off for the frame
/// (the next tagged frame starts its history anew); one it refuses keeps the one before.
fn retarget(api: &Api, r: &mut Running, want: u32) {
    let n = interpolations(want, r.supported);
    if n == r.interpolated {
        return;
    }
    set_enabled(api, r, false);
    // SAFETY: a live context; the count is within the reported range.
    let code = unsafe { (api.set_interpolated)(r.fg, n) };
    if succeeded(code) {
        tracing::info!(from = r.interpolated + 1, to = n + 1, "XeSS frame generation: multiplier changed");
        r.interpolated = n;
    } else {
        tracing::warn!(code, from = r.interpolated + 1, to = n + 1, "XeSS frame generation: the multiplier was refused; keeping the one before");
        // Not asked again, and F10 says the most that runs.
        r.supported = r.interpolated;
        MOST.store(r.supported + 1, Relaxed);
    }
}

fn claim_begin(begun: &mut Option<u32>, id: u32) -> bool {
    begun.replace(id) != Some(id)
}

/// The frame of `r.id` begins, once per id: XeLL's wait (the first XeLL call with a new id while latency reduction
/// is on), then `XELL_SIMULATION_START`, the first marker of a frame. Normally right after the present before it
/// ([`after_present`]), so XeLL sees the frame's whole time on the CPU, from its start to its present; the first
/// frame begins at its tagging ([`submitting`]).
fn begin(api: &Api, r: &mut Running) {
    if claim_begin(&mut r.begun, r.id) {
        let started = std::time::Instant::now();
        // SAFETY: a live XeLL context.
        let code = unsafe { (api.xell_sleep)(r.xell, r.id) };
        if code != SUCCESS {
            tracing::warn!(code, id = r.id, "XeLL sleep failed");
        }
        let ms = started.elapsed().as_secs_f32() * 1000.0;
        r.meter.sleep_ms += f64::from(ms);
        r.meter.sleep_longest_ms = r.meter.sleep_longest_ms.max(ms);
        // SAFETY: as above; the wait for this id has returned.
        unsafe { (api.xell_marker)(r.xell, r.id, XELL_SIMULATION_START) };
    }
}

/// The frame's work is done on the CPU and its copy into the back buffer is being recorded ([`tag`]): the
/// simulation ends and the submission starts.
fn submitting(api: &Api, r: &mut Running) {
    begin(api, r);
    // SAFETY: a live XeLL context; markers of the frame's id.
    unsafe {
        (api.xell_marker)(r.xell, r.id, XELL_SIMULATION_END);
        (api.xell_marker)(r.xell, r.id, XELL_RENDERSUBMIT_START);
    }
}

/// Right before the present: the submission ends, the swap chain is told the frame's id, the present starts.
fn presenting(api: &Api, r: &Running) {
    // SAFETY: live contexts.
    unsafe {
        (api.xell_marker)(r.xell, r.id, XELL_RENDERSUBMIT_END);
        (api.set_present_id)(r.fg, r.id);
        (api.xell_marker)(r.xell, r.id, XELL_PRESENT_START);
    }
}

/// Right after the present: it ends, what it showed is read, and the next frame begins ([`begin`]).
fn presented(api: &Api, r: &mut Running) -> (i32, PresentStatus) {
    let mut status = PresentStatus::default();
    // SAFETY: live contexts and room for the answer.
    let code = unsafe {
        (api.xell_marker)(r.xell, r.id, XELL_PRESENT_END);
        (api.last_status)(r.fg, &mut status)
    };
    if !succeeded(code) {
        // Nothing known of this present: counted as one picture.
        status = PresentStatus { frames_presented: 1, ..PresentStatus::default() };
    }
    r.id = r.id.wrapping_add(1);
    r.meter.presented(status.frames_presented);
    // The next frame starts here on the presenting thread.
    begin(api, r);
    (code, status)
}

fn set_enabled(api: &Api, r: &mut Running, on: bool) {
    if r.enabled != on {
        // SAFETY: a live context.
        unsafe { (api.set_enabled)(r.fg, u32::from(on)) };
        r.enabled = on;
        if !on {
            r.meter.pauses += 1;
            SHOWN_EACH.store(0, Relaxed);
        }
    }
}

// F9 and the advisor need the latest multiplier, not the last successful
// one. A plain present can leave the proxy enabled for the following frame.
// Return true only for the first generated present, for the one-time log.
fn record_present(shown: &AtomicU32, generated: &AtomicU64, enabled: bool, code: i32, status: &PresentStatus) -> bool {
    let each = if enabled && code == SUCCESS && status.frame_gen_result >= 0 && status.frames_presented > 1 {
        status.frames_presented
    } else {
        0
    };
    shown.store(each, Relaxed);
    each > 1 && generated.fetch_add(u64::from(each - 1), Relaxed) == 0
}

/// Right before the present call: the frame's id handed to the swap chain.
pub(crate) fn before_present() {
    let running = held();
    // Not running: nothing to load (the loader's "not loaded" line is for a run that asked).
    let Some(r) = running.as_ref() else { return };
    let Some(api) = api() else { return };
    presenting(api, r);
}

/// Right after the present call: what the present showed; the next frame begins.
pub(crate) fn after_present() {
    let mut running = held();
    let Some(r) = running.as_mut() else { return };
    let Some(api) = api() else { return };
    let (code, status) = presented(api, r);
    if r.enabled && status.frame_gen_result < 0 {
        // Said for the first few: generation is enabled again at the next tagged frame, so a lasting failure would
        // otherwise say it every other frame.
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 20 {
            tracing::warn!(result = status.frame_gen_result, "XeSS frame generation: generating failed; paused for this frame");
        }
        set_enabled(api, r, false);
        pause(Pause::Generating);
        return;
    }
    if record_present(&SHOWN_EACH, &GENERATED, r.enabled, code, &status) {
        tracing::info!(shown = status.frames_presented, "XeSS frame generation: generating");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_is_terminal_and_sleep_is_once_per_id_even_on_failure() {
        for state in [Startup::Pending, Startup::Active, Startup::PlainFallback] {
            assert_eq!(phase(false, state as u8), Startup::Disabled);
            assert_eq!(phase(true, state as u8), state);
        }
        let mut begun = None;
        for id in [0, 1, u32::MAX, 0] {
            assert!(claim_begin(&mut begun, id));
            assert!(!claim_begin(&mut begun, id));
        }
    }

    /// What Intel's libraries were asked, in order (on this thread).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Call {
        Sleep(u32),
        Marker(u32, u32),
        PresentId(u32),
        Status,
    }

    thread_local! {
        static CALLS: std::cell::RefCell<Vec<Call>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    fn calls() -> Vec<Call> {
        CALLS.with(|c| std::mem::take(&mut *c.borrow_mut()))
    }

    fn call(c: Call) -> i32 {
        CALLS.with(|calls| calls.borrow_mut().push(c));
        SUCCESS
    }

    /// Intel's libraries as far as the frame's markers go: every call recorded or answered with success.
    fn recording_api() -> Api {
        unsafe extern "C" fn one(_: Handle) -> i32 { SUCCESS }
        unsafe extern "C" fn create(_: *mut c_void, _: *mut Handle) -> i32 { SUCCESS }
        unsafe extern "C" fn logging(_: Handle, _: u32, _: LogFn, _: *mut c_void) -> i32 { SUCCESS }
        unsafe extern "C" fn two(_: Handle, _: Handle) -> i32 { SUCCESS }
        unsafe extern "C" fn init(_: Handle, _: HWND, _: *const DXGI_SWAP_CHAIN_DESC1, _: *const c_void, _: *mut c_void, _: *mut c_void, _: *const InitParams) -> i32 { SUCCESS }
        unsafe extern "C" fn chain(_: Handle, _: *const GUID, _: *mut *mut c_void) -> i32 { SUCCESS }
        unsafe extern "C" fn properties(_: Handle, _: *mut Properties) -> i32 { SUCCESS }
        unsafe extern "C" fn count(_: Handle, _: u32) -> i32 { SUCCESS }
        unsafe extern "C" fn resource(_: Handle, _: *mut c_void, _: u32, _: *const ResourceData) -> i32 { SUCCESS }
        unsafe extern "C" fn constants(_: Handle, _: u32, _: *const FrameConstants) -> i32 { SUCCESS }
        unsafe extern "C" fn present_id(_: Handle, id: u32) -> i32 { call(Call::PresentId(id)) }
        unsafe extern "C" fn status(_: Handle, out: *mut PresentStatus) -> i32 {
            // SAFETY: the caller's room for the answer.
            unsafe { *out = PresentStatus { frames_presented: 2, frame_gen_result: SUCCESS, is_frame_gen_enabled: 1 } };
            call(Call::Status)
        }
        unsafe extern "C" fn mode(_: Handle, _: *const SleepParams) -> i32 { SUCCESS }
        unsafe extern "C" fn sleep(_: Handle, id: u32) -> i32 { call(Call::Sleep(id)) }
        unsafe extern "C" fn marker(_: Handle, id: u32, kind: u32) -> i32 { call(Call::Marker(id, kind)) }
        Api {
            destroy: one, xell_destroy: one, create, set_logging: logging, set_latency: two, init_from_desc: init,
            swap_chain_ptr: chain, properties, set_interpolated: count, set_enabled: count, tag_resource: resource,
            tag_constants: constants, set_present_id: present_id, last_status: status, xell_create: create,
            xell_sleep_mode: mode, xell_sleep: sleep, xell_marker: marker,
        }
    }

    #[test]
    fn xell_markers_bracket_the_whole_frame_from_its_start_to_its_present() {
        use Call::{Marker, PresentId, Sleep, Status};
        let api = recording_api();
        let mut r = Running::new(null_mut(), null_mut(), INIT_INVERTED_DEPTH, 1, 1);
        calls();
        // The first frame begins at its tagging: XeLL's wait, then SIMULATION_START, before its other markers.
        submitting(&api, &mut r);
        assert_eq!(calls(), [
            Sleep(0), Marker(0, XELL_SIMULATION_START), Marker(0, XELL_SIMULATION_END), Marker(0, XELL_RENDERSUBMIT_START),
        ]);
        presenting(&api, &r);
        assert_eq!(calls(), [Marker(0, XELL_RENDERSUBMIT_END), PresentId(0), Marker(0, XELL_PRESENT_START)]);
        // After the present the next frame begins at once, its simulation timed from here (not from its tagging).
        assert_eq!(presented(&api, &mut r).1.frames_presented, 2);
        assert_eq!(calls(), [Marker(0, XELL_PRESENT_END), Status, Sleep(1), Marker(1, XELL_SIMULATION_START)]);
        // Its tagging neither waits nor starts it again.
        submitting(&api, &mut r);
        assert_eq!(calls(), [Marker(1, XELL_SIMULATION_END), Marker(1, XELL_RENDERSUBMIT_START)]);
        presenting(&api, &r);
        presented(&api, &mut r);
        assert_eq!(calls()[5..], [Sleep(2), Marker(2, XELL_SIMULATION_START)]);
        submitting(&api, &mut r);
        presenting(&api, &r);
        presented(&api, &mut r);
        calls();

        // Over many frames, each id sees its wait first, then all six markers once and in order, and the swap
        // chain is given the same id before its present.
        for _ in 0..5 {
            submitting(&api, &mut r);
            presenting(&api, &r);
            presented(&api, &mut r);
        }
        let all = calls();
        for id in 4..8 {
            let of: Vec<Call> = all
                .iter()
                .copied()
                .filter(|c| matches!(c, Sleep(i) | Marker(i, _) | PresentId(i) if *i == id))
                .collect();
            let mut expected = vec![Sleep(id)];
            expected.extend((XELL_SIMULATION_START..=XELL_PRESENT_START).map(|m| Marker(id, m)));
            expected.insert(5, PresentId(id));
            expected.push(Marker(id, XELL_PRESENT_END));
            assert_eq!(of, expected, "frame {id}");
        }
        // Frame 8 has begun (waited, simulation started) and nothing more.
        assert_eq!(all[all.len() - 2..], [Sleep(8), Marker(8, XELL_SIMULATION_START)]);
    }

    #[test]
    fn partial_owners_drop_in_reverse_order_unless_transferred() {
        static ORDER: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        unsafe extern "C" fn destroy(handle: Handle) -> i32 {
            held_order().push(handle as usize);
            SUCCESS
        }
        fn held_order() -> std::sync::MutexGuard<'static, Vec<usize>> {
            ORDER.lock().unwrap()
        }
        let stages = ["load", "latency", "mode", "create", "binding", "init", "fetch", "null",
            "properties", "unsupported", "interpolation", "cast", "success"];
        for (failure, &stage) in stages.iter().enumerate() {
            let state = AtomicU8::new(Startup::Pending as u8);
            let cap = AtomicU32::new(0);
            let shown = AtomicU32::new(0);
            let mut slot = None;
            let unreachable: fn() -> Result<(u32, (), u32), String> = || panic!();
            assert_eq!(activate(0, &state, &cap, &shown, &OnceLock::new(), &mut slot, unreachable), None);
            assert_eq!(state.load(Acquire), Startup::Pending as u8);
            let attempt = || {
                let step = |name| checked(name, if name == stage { -1 } else { SUCCESS });
                step("load")?;
                step("latency")?;
                let latency = Owned(1usize as Handle, destroy);
                step("mode")?;
                step("create")?;
                let generation = Owned(2usize as Handle, destroy);
                for name in &stages[4..12] {
                    step(name)?;
                    assert_eq!(cap.load(Relaxed), 0);
                }
                generation.transfer();
                latency.transfer();
                Ok((42, (), 2))
            };
            let failed = OnceLock::new();
            let result = activate(4, &state, &cap, &shown, &failed, &mut slot, attempt);
            let ok = stage == "success";
            assert_eq!(result, ok.then_some(42));
            // F10 names the stage that failed.
            assert_eq!(failed.get().cloned(), (!ok).then(|| format!("{stage} (-1)")));
            assert_eq!(slot.is_some(), ok);
            assert_eq!(cap.load(Relaxed), if ok { 2 } else { 0 });
            assert_eq!(phase(true, state.load(Acquire)), if ok { Startup::Active } else { Startup::PlainFallback });
            assert_eq!(activate(4, &state, &cap, &shown, &OnceLock::new(), &mut slot, unreachable), None);
            let expected: &[usize] = match failure { 2..=3 => &[1], 4..=11 => &[2, 1], _ => &[] };
            assert_eq!(*held_order(), expected);
            held_order().clear();
        }
    }

    #[test]
    fn warnings_from_intels_library_are_not_failures() {
        // Off Intel cards XeLL and the swap chain answer "old driver" (2) and the like: still made.
        for code in [SUCCESS, 1, 2, 7] {
            assert!(succeeded(code));
            assert_eq!(checked("XeLL create", code), Ok(()));
        }
        for code in [-1, -2, i32::MIN] {
            assert!(!succeeded(code));
            assert_eq!(checked("initialization", code), Err(format!("initialization ({code})")));
        }
        // A warning while the swap chain is made goes on to Active, not to plain presentation.
        let (state, most, shown) = (AtomicU8::new(Startup::Pending as u8), AtomicU32::new(0), AtomicU32::new(0));
        let attempt = || {
            checked("XeLL create", 2)?;
            checked("FG create", 1)?;
            Ok(((), (), 2))
        };
        assert_eq!(activate(2, &state, &most, &shown, &OnceLock::new(), &mut None, attempt), Some(()));
        assert_eq!(phase(true, state.load(Acquire)), Startup::Active);
    }

    #[test]
    fn the_multiplier_is_held_within_what_the_card_offers_and_never_refused_for_a_zero() {
        // NVIDIA/AMD: one interpolated frame; a card that says 0 before its first present still does 2x.
        for (asked, supported, n) in [(2, 1, 1), (3, 1, 1), (4, 1, 1), (2, 0, 1), (4, 0, 1), (2, 3, 1), (3, 3, 2), (4, 3, 3), (4, 9, 3)] {
            assert_eq!(interpolations(asked, supported), n, "{asked}x of {supported}");
        }
        for (asked, offered, held) in [(2, 2, None), (3, 2, Some((3, 2))), (4, 2, Some((4, 2))), (2, 4, None), (4, 4, None)] {
            let (state, most, shown) = (AtomicU8::new(Startup::Pending as u8), AtomicU32::new(0), AtomicU32::new(0));
            assert_eq!(activate(asked, &state, &most, &shown, &OnceLock::new(), &mut None, || Ok(((), (), offered))), Some(()));
            assert_eq!(most.load(Relaxed), offered);
            assert_eq!(held_to(asked, most.load(Relaxed)), held);
        }
        assert_eq!(held_to(4, 0), None);
    }

    #[test]
    fn the_startup_ask_and_the_menus_live_ask() {
        for (env, settings, asked) in [
            (None, 0, 0), (None, 2, 2), (None, 4, 4), (Some(""), 3, 3), (Some("  "), 3, 3),
            (Some("2"), 0, 2), (Some("3x"), 2, 3), (Some(" 4X "), 0, 4),
            // Set, but not a multiplier: off, whatever the settings say.
            (Some("1"), 2, 0), (Some("5"), 2, 0), (Some("off"), 2, 0), (Some("0"), 3, 0),
        ] {
            assert_eq!(parse_asked(env, settings), asked, "{env:?} {settings}");
        }
        for (generated, multiplier) in [(0, 0), (1, 2), (2, 3), (3, 4), (9, 4)] {
            assert_eq!(live_multiplier(generated), multiplier);
        }
        assert_eq!(wanted_of(LIVE_UNSET, 2), 2);
        assert_eq!(wanted_of(0, 2), 0);
        assert_eq!(wanted_of(3, 2), 3);
        // Before Intel's swap chain presents (never in tests) the menu's ask is the next start's, not this run's.
        assert!(!presents());
        ask(2);
        assert_eq!(LIVE.load(Relaxed), LIVE_UNSET);
    }

    #[test]
    fn the_libraries_folder_falls_back_past_one_without_them() {
        use std::path::{Path, PathBuf};
        let env = PathBuf::from(r"C:\sdk\xess-sr");
        let sub = PathBuf::from(r"C:\game\xess");
        let own = PathBuf::from(r"C:\game");
        let all = [env.clone(), sub.clone(), own.clone()];
        assert_eq!(pick_dir(&all, |d: &Path| d == env), Ok(env.clone()));
        // LARP_XESS_PATH named a folder with only libxess.dll: frame generation finds its own beside the program.
        assert_eq!(pick_dir(&all, |d: &Path| d == sub), Ok(sub.clone()));
        assert_eq!(pick_dir(&all, |d: &Path| d == own), Ok(own.clone()));
        let why = pick_dir(&all, |_: &Path| false).unwrap_err();
        assert!(why.contains("libxess_fg.dll and libxell.dll"), "{why}");
        assert!(why.contains(r"C:\game\xess") && why.contains("LARP_XESS_PATH"), "{why}");
        assert!(pick_dir(&[], |_: &Path| true).unwrap_err().contains("no folder"));
    }

    #[test]
    fn last_multiplier_clears_on_plain_disabled_and_failed_presents_then_recovers() {
        for (enabled, code, result, frames) in [
            (true, SUCCESS, 0, 1),
            (true, SUCCESS, 0, 0),
            (true, -1, 0, 2),
            (true, SUCCESS, -1, 2),
            (false, SUCCESS, 0, 2),
        ] {
            let shown = AtomicU32::new(0);
            let generated = AtomicU64::new(0);
            let first = PresentStatus { frames_presented: 2, ..Default::default() };
            assert!(record_present(&shown, &generated, true, SUCCESS, &first));
            assert_eq!(shown.load(Relaxed), 2);
            assert_eq!(generated.load(Relaxed), 1);
            let next = PresentStatus { frames_presented: frames, frame_gen_result: result, ..Default::default() };
            assert!(!record_present(&shown, &generated, enabled, code, &next));
            assert_eq!(shown.load(Relaxed), 0);
            assert_eq!(generated.load(Relaxed), 1);
            let resumed = PresentStatus { frames_presented: 4, ..Default::default() };
            assert!(!record_present(&shown, &generated, true, SUCCESS, &resumed));
            assert_eq!(shown.load(Relaxed), 4);
            assert_eq!(generated.load(Relaxed), 4);
        }
    }

    fn running(shown: u32, pause: Pause) -> Facts {
        Facts {
            wanted: 2,
            phase: Startup::Active,
            shown,
            pause,
            most: 2,
            installed: true,
            version: "3.0.2".to_owned(),
            failed: String::new(),
            fell_back: false,
        }
    }

    #[test]
    fn f10_says_what_xess_does_and_never_claims_it_runs_when_it_cannot() {
        // Generating on an RTX 5070: the rate it shows, and nothing about a restart.
        let line = describe(&running(2, Pause::None), true, 1).unwrap();
        assert!(line.starts_with("XeSS FG 3.0.2 generates 2x"), "{line}");
        assert!(!line.contains("Restart"), "{line}");
        // 4x asked on a 2x card.
        let line = describe(&Facts { wanted: 4, ..running(2, Pause::None) }, true, 3).unwrap();
        assert!(line.contains("4x was asked") && line.contains("Intel offers 2x"), "{line}");
        // On, but not one frame generated yet: never "generates".
        for pause in [Pause::None, Pause::NoInputs] {
            let line = describe(&running(0, pause), true, 1).unwrap();
            assert!(line.contains("waiting for frames") && line.contains("Upscaler"), "{line}");
            assert!(!line.contains("generates 2x"), "{line}");
        }
        for (pause, word) in [(Pause::Off, "paused"), (Pause::Mismatch, "motion vectors"), (Pause::Tagging, "refused"), (Pause::Generating, "retries")] {
            let line = describe(&running(1, pause), true, 1).unwrap();
            assert!(line.contains(word), "{pause:?}: {line}");
            assert!(!line.starts_with("Restart required"), "{line}");
        }

        // Chosen at startup and failed: the reported case. The why, a restart banner, and what stands in.
        let failed = Facts { phase: Startup::PlainFallback, failed: "initialization (-3)".to_owned(), shown: 0, ..running(0, Pause::None) };
        let line = describe(&failed, true, 1).unwrap();
        assert!(line.starts_with("Restart required: XeSS FG could not start this session (initialization (-3))."), "{line}");
        assert!(line.contains("without generation"), "{line}");
        let line = describe(&Facts { fell_back: true, ..failed.clone() }, true, 1).unwrap();
        assert!(line.contains("FSR frame generation stands in"), "{line}");
        let line = describe(&Facts { installed: false, ..failed }, true, 1).unwrap();
        assert!(line.contains("libxess_fg.dll and libxell.dll"), "{line}");

        // Chosen in the settings but not started with this run.
        let idle = Facts { phase: Startup::Disabled, most: 0, ..running(0, Pause::None) };
        let line = describe(&idle, true, 1).unwrap();
        assert!(line.starts_with("Restart required: XeSS FG 2x is chosen but did not start"), "{line}");
        assert!(line.contains("LARP_XESS_FG"), "{line}");
        let line = describe(&Facts { installed: false, ..idle.clone() }, true, 2).unwrap();
        assert!(line.starts_with("Restart required: XeSS FG needs"), "{line}");
        // Not chosen, or no frames asked for: the layer's own generators' line stands.
        assert_eq!(describe(&idle, false, 1), None);
        assert_eq!(describe(&idle, true, 0), None);
        assert!(describe(&Facts { phase: Startup::Pending, ..idle }, false, 0).unwrap().contains("window"));
    }

    #[test]
    fn the_overlay_pill_follows_what_xess_shows() {
        assert_eq!(badge_of(&running(2, Pause::None)), Some("XeSS FG 2x".to_owned()));
        assert_eq!(badge_of(&running(4, Pause::None)), Some("XeSS FG 4x".to_owned()));
        assert_eq!(badge_of(&running(0, Pause::NoInputs)), Some("XeSS FG waiting".to_owned()));
        assert_eq!(badge_of(&running(0, Pause::Off)), None);
        let failed = Facts { phase: Startup::PlainFallback, ..running(0, Pause::None) };
        assert_eq!(badge_of(&failed), Some("XeSS FG failed".to_owned()));
        assert_eq!(badge_of(&Facts { fell_back: true, ..failed }), None);
        for phase in [Startup::Disabled, Startup::Pending] {
            assert_eq!(badge_of(&Facts { phase, ..running(0, Pause::None) }), None);
        }
        for pause in Pause::ALL {
            assert_eq!(Pause::from_u8(pause as u8), pause);
        }
        assert_eq!(Pause::from_u8(200), Pause::None);
    }
}
