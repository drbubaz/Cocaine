//! The shadows of the sun and of the lamps raw to DLSS Ray Reconstruction while that upscales, and
//! as before otherwise (`LARP_RAW_SHADOWS`).
//!
//! Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later
//! (`crates/larp-gpu/src/raw_shadows.rs`, S3 `3693847`..`c460325`, A4 `0b50429`).
//!
//! Ray Reconstruction averages the noise of single rays over the frames by itself, but takes for
//! part of the scene what a filter in front of it has smeared over several pixels. So while it
//! upscales, the programs of these shadows run in their raw versions (`shaders/replace/raw`):
//! compact traces with no history and no spatial filter, writing directly to the final shadow
//! targets, and the redundant blur/dilate passes after them are skipped before binding
//! ([`Chains::skip`]): with both groups raw, ten dispatches a frame fewer and the sun's two blurs
//! thinned to a passthrough (outside skin). Whenever it does not (off in
//! the settings, no upscaler at all, the frames the layer upscales with DLSS SR in its place, FSR or
//! XeSS), the programs run as before: the replacements of `shaders/replace` and all game post-passes.
//!
//! The game makes each of the two shadows with a chain of compute programs in one list, traces
//! first, then dilate/copy helpers and one or two blurs ([`Group`]). Which version is right changes
//! while the game runs: the player turns Ray Reconstruction on or off in the settings, and for some
//! frames at a load or a cut the layer itself upscales with DLSS SR in its place. `crate::draw::State`
//! picks or skips them per dispatch with no restart ([`Chains`]).
//!
//! Tequila departure (Wave 12B): the second pipelines are not made beside the host pipelines (NEAT's
//! `pipeline::host`), but lazily, on a thread of their own, for the host pipelines bound once Ray
//! Reconstruction has upscaled a frame ([`armed`]): until then `crate::draw` reads one relaxed atomic
//! per compute bind and does nothing else, so a run without Ray Reconstruction (Tequila's True Native
//! 4K, DLSS SR, FSR, XeSS) has not a pipeline, root signature, warm-manifest digest or command more. A
//! chain goes raw only once the pipelines of its group seen so far are all made ([`Run::allowed`]).
//!
//! What one program leaves for the next is not the same in the two ways. So the first trace of a
//! chain decides for all of it ([`Chain`]), the sun's and the lamps' each for itself ([`Chains`]).
//!
//! `LARP_RAW_SHADOWS` (opt-in, default off): unset, empty, `0`, `off`, `false` or `no`, never raw;
//! `sun`, only the sun's, the lamps' as before; anything else (`1`, `on`, `both`...) both ([`Mode`]).
//! Unset, no raw program is read and nothing is armed. `LARP_SUN_LEAF_SHADOWS=0` keeps the raw sun traces committing
//! near shadow foliage solid instead of alpha-testing it by its vertex UVs.

use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, Once, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12Device, ID3D12PipelineState,
    ID3D12RootSignature,
};
use windows::core::{IUnknown, Interface};

use crate::pipeline::host::HostPipeline;

/// What `LARP_RAW_SHADOWS` asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    /// Unset, empty, `0`, `off`, `false` or `no` (the default): never raw, the programs as before.
    Off,
    /// `sun`: the sun's shadows raw while Ray Reconstruction upscales, the lamps' as before.
    Sun,
    /// Anything else (`1`, `on`, `both`...): both.
    Both,
}

impl Mode {
    /// The mode of the variable's value (`None`: not set).
    fn of(value: Option<&str>) -> Mode {
        match value.map(str::trim) {
            None => Mode::Off,
            Some(v)
                if v.is_empty()
                    || v == "0"
                    || ["off", "false", "no"].iter().any(|w| v.eq_ignore_ascii_case(w)) =>
            {
                Mode::Off
            }
            Some(v) if v.eq_ignore_ascii_case("sun") => Mode::Sun,
            Some(_) => Mode::Both,
        }
    }

    /// Whether `group` goes raw in this mode while Ray Reconstruction upscales.
    pub(crate) fn covers(self, group: Group) -> bool {
        match self {
            Mode::Off => false,
            Mode::Sun => group == Group::Sun,
            Mode::Both => true,
        }
    }
}

/// `LARP_RAW_SHADOWS`, read once: at the start, where the replacements' folder is read
/// (`crate::shader_replace::open`), and logged then.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::of(std::env::var("LARP_RAW_SHADOWS").ok().as_deref());
        let what = match mode {
            // The default: nothing logged, as before.
            Mode::Off => return mode,
            Mode::Sun => {
                "the sun's raw while Ray Reconstruction upscales, the lamps' as before (LARP_RAW_SHADOWS=sun)"
            }
            Mode::Both => {
                "the sun's and the lamps' raw while Ray Reconstruction upscales, as before otherwise"
            }
        };
        tracing::info!("raw shadows: {what}");
        mode
    })
}

/// Parses `LARP_SUN_LEAF_SHADOWS` (`0` or `off` disables; default on).
fn sun_leaf_shadows_of(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some(v) if v == "0" || v.eq_ignore_ascii_case("off"))
}

/// Whether raw sun traces run per-triangle vertex-UV alpha testing on non-opaque near shadow
/// foliage (`LARP_SUN_LEAF_SHADOWS`, default on; `0` or `off` disables).
pub(crate) fn sun_leaf_shadows() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = sun_leaf_shadows_of(std::env::var("LARP_SUN_LEAF_SHADOWS").ok().as_deref());
        if !on {
            tracing::info!(
                "sun leaf shadows: off (LARP_SUN_LEAF_SHADOWS), committing class-3 near shadow triangles solid as before"
            );
        }
        on
    })
}

/// Logs once when raw sun shadows first activate vertex-UV alpha testing on near shadow foliage.
pub(crate) fn note_sun_leaf_active() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::info!("sun shadows: vertex-UV alpha testing near shadow foliage (LARP_SUN_LEAF_SHADOWS)");
    });
}

// ---- Ray Reconstruction: armed, and whether it cleans the frame now recorded ----

/// Ray Reconstruction upscaled a frame in this run (and `LARP_RAW_SHADOWS` is not off): from then on
/// `crate::draw` looks the shadow programs up. Never set without Ray Reconstruction.
static ARMED: AtomicBool = AtomicBool::new(false);
/// The frame Ray Reconstruction last upscaled, counted as `crate::queue::presented() + 1`; 0 since
/// DLSS SR did, or since Ray Reconstruction stopped ([`stopped`]).
static LAST_FRAME: AtomicU64 = AtomicU64::new(0);

/// Whether `crate::draw` has anything to do for raw shadows: one relaxed load per compute bind,
/// false for the whole of a run without Ray Reconstruction.
#[inline(always)]
pub(crate) fn armed() -> bool {
    ARMED.load(Relaxed)
}

/// The upscaler took the frame now presented (`crate::dlss`): Ray Reconstruction (`by_rr`) or
/// DLSS SR.
pub(crate) fn took(by_rr: bool) {
    LAST_FRAME.store(if by_rr { crate::queue::presented() + 1 } else { 0 }, Relaxed);
    if by_rr && !ARMED.load(Relaxed) && mode() != Mode::Off {
        ARMED.store(true, Relaxed);
        tracing::info!("raw shadows: Ray Reconstruction upscales, making the raw programs as they are bound");
    }
}

/// Ray Reconstruction stopped (its feature failed or was released, `crate::dlss`): no chain begins
/// raw until it upscales again.
pub(crate) fn stopped() {
    LAST_FRAME.store(0, Relaxed);
}

/// `LARP_RR_FRESH_FRAMES` as `crate::rr` reads it: the frames a G-buffer binding stays usable.
fn fresh_frames() -> u64 {
    const MAX_FRESH_FRAMES: u64 = 4;
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("LARP_RR_FRESH_FRAMES")
            .unwrap_or_default()
            .trim()
            .parse::<u64>()
            .unwrap_or(MAX_FRESH_FRAMES)
            .clamp(1, MAX_FRESH_FRAMES)
    })
}

/// Whether Ray Reconstruction is going to upscale the frame now recorded, as far as that can be
/// known before the upscaling is: for what is drawn ahead of it and leaves its noise to it. In doubt
/// it is not: raw shadows through DLSS SR are grain, and filtered ones through Ray Reconstruction
/// only a little softer.
fn cleans() -> bool {
    crate::rr::ready() && {
        let bound = crate::rr::gbuffer::latest().map(|bound| bound.frame);
        goes_on(crate::queue::presented() + 1, LAST_FRAME.load(Relaxed), bound, fresh_frames())
    }
}

/// [`cleans`] in frame `now`: Ray Reconstruction upscaled the frame before (`last`), and a G-buffer
/// was `bound` that `crate::rr::gather` will still take. The lists of a frame can be recorded before
/// the one ahead of it is presented, so one frame more is let pass. FSR and XeSS do not say that
/// they took over: after that `last` no longer moves.
fn goes_on(now: u64, last: u64, bound: Option<u64>, limit: u64) -> bool {
    let within = |frame: u64, limit: u64| now.saturating_sub(frame) <= limit;
    last != 0 && within(last, 2) && bound.is_some_and(|frame| within(frame, limit))
}

// ---- The groups and their programs ----

/// The shadows that go raw, each made by a chain of programs of its own.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Group {
    Sun,
    Lamps,
}

/// The sun's raw-compiled programs: three traces (at half, a quarter and an eighth of the rate),
/// the blur along the rows, and the blur down the columns. Their order gives their bits in
/// [`Run::made`]; [`Group::hashes`] returns only these.
///
/// The two blur passes run their raw PSOs (`shaders/replace/raw/raw.hlsli`) instead of being
/// skipped: non-SSS pixels pass through untouched for DLSS Ray Reconstruction, while skin/SSS
/// pixels get a separable depth+normal+material bilateral pre-filter before the game's pre-RR
/// SSSS pass.
const SUN: [(&str, Part); 5] = [
    ("ffd9788ba9fec033", Part::Trace),
    ("693d1d787d4a22eb", Part::Trace),
    ("7ec122fc9eedf367", Part::Trace),
    ("c256ba4a5ae07ebe", Part::First),
    ("58eaf4a171102e0a", Part::Last),
];

/// The bits of the sun's two blurs in [`Run::made`]: a sun chain goes raw only with both made.
const SUN_BLURS: u8 = 1 << 3 | 1 << 4;

/// Non-replaced sun post-passes skipped in raw mode (no raw `.dxil`, no extra PSO).
const SUN_EXTRA: [(&str, Part); 1] = [
    // 3x blur radius dilate.
    ("7f2808ba4a8ce8ad", Part::Skip),
];

/// The lamps' raw-compiled programs: four traces (at an eighth, a quarter, half and full rate),
/// and the two forms of their blur (`b1eb5db3` unpacked, `c0782359` packed).
const LAMPS: [(&str, Part); 6] = [
    ("96ccb14ef981fd85", Part::Trace),
    ("0e64f14fae060d04", Part::Trace),
    ("002e93a6cc2aa355", Part::Trace),
    ("dbdbf36298727135", Part::Trace),
    ("b1eb5db361c10621", Part::SkipLast),
    ("c07823591d4c66c0", Part::Last),
];

/// Non-replaced lamp post-passes skipped in raw unpacked mode, plus the packed-mode trace sentinel
/// (`07c93bfb77fecebb`), which disables post-pass skipping whenever packed mode runs.
const LAMPS_EXTRA: [(&str, Part); 5] = [
    // Packed lamp trace: not dispatched in unpacked mode; disables post-pass skipping when run.
    ("07c93bfb77fecebb", Part::Packed),
    // Copy vtable.
    ("2818f3c910f74e70", Part::Skip),
    // 3x denoise dilate (must be skipped whenever b1eb5db3 is skipped).
    ("03546d9c50d82518", Part::Skip),
    // Copy denoise info.
    ("2f0101814913d7df", Part::Skip),
    // Clear denoise info (runs right after b1eb5db3).
    ("16a299aaa23d8bfb", Part::SkipAfter),
];

impl Group {
    pub(crate) const ALL: [Group; 2] = [Group::Sun, Group::Lamps];

    /// Its raw-compiled programs (compute), each with its place in the chain, in the order of
    /// their bits in [`Run::made`].
    fn programs(self) -> &'static [(&'static str, Part)] {
        match self {
            Group::Sun => &SUN,
            Group::Lamps => &LAMPS,
        }
    }

    /// Its non-raw-compiled passes: skippable game post-passes and the packed-mode sentinel.
    fn extras(self) -> &'static [(&'static str, Part)] {
        match self {
            Group::Sun => &SUN_EXTRA,
            Group::Lamps => &LAMPS_EXTRA,
        }
    }

    /// The hashes of its programs that have a raw version in `shader-replace/raw/`.
    pub(crate) fn hashes(self) -> impl Iterator<Item = &'static str> {
        self.programs().iter().map(|&(hash, _)| hash)
    }

    /// For the log.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Group::Sun => "sun shadows",
            Group::Lamps => "lamp shadows",
        }
    }

    fn run(self) -> &'static Run {
        &RUN[self as usize]
    }
}

/// The place of a program in its group's chain.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Part {
    /// A trace with a raw version; begins a chain.
    Trace,
    /// Packed lamp trace (`07c93bfb77fecebb`): disables post-pass skipping for its chain so
    /// packed helpers and `c0782359` still run (while `c0782359` may still use its raw PSO).
    Packed,
    /// A non-replaced helper pass between traces and blur, skipped in raw mode.
    Skip,
    /// The sun's blur along the rows (`c256ba4a5ae07ebe`): runs its raw PSO (skin-only bilateral
    /// pre-filter + raw passthrough for non-SSS) and pins the chain state for [`Part::Last`] so a
    /// split-list RR toggle between blur X and blur Y never mixes raw and game blurs.
    First,
    /// A final blur skipped in raw mode (`b1eb5db361c10621`), ending the chain (`Chain::Over`).
    /// Retains its raw PSO as fallback when post-pass skipping is off.
    SkipLast,
    /// A final blur that is not skipped (`58eaf4a171102e0a`, `c07823591d4c66c0`), ending the
    /// chain and using its raw PSO when raw.
    Last,
    /// A non-replaced cleanup pass right after the final blur (`16a299aaa23d8bfb`), skipped when
    /// the chain is raw with post-pass skipping active.
    SkipAfter,
}

impl Part {
    /// Whether this pass can be skipped before binding when its chain runs raw.
    fn skippable(self) -> bool {
        matches!(self, Part::Skip | Part::SkipLast | Part::SkipAfter)
    }

    /// The group and the part of compute program `hash`, and its bit in the group's [`Run::made`]
    /// (`0` for non-raw-compiled extras).
    fn of(hash: &str) -> Option<(Group, Part, u8)> {
        Group::ALL.into_iter().find_map(|group| {
            if let Some(at) = group.programs().iter().position(|&(program, _)| program == hash) {
                return Some((group, group.programs()[at].1, 1 << at));
            }
            group
                .extras()
                .iter()
                .find(|&&(program, _)| program == hash)
                .map(|&(_, part)| (group, part, 0))
        })
    }
}

/// The bits of all of `group`'s raw-compiled programs.
#[cfg(test)]
fn all(group: Group) -> u8 {
    (1 << group.programs().len()) - 1
}

/// What a group's programs did in this run.
struct Run {
    /// The raw-compiled programs whose pipelines succeeded (or whose raw version is the program
    /// itself), a bit each. A refused pipeline never sets its bit.
    made: AtomicU8,
    /// Raw pipelines of the group being made on their thread, or about to be: no chain of the
    /// group begins raw while one is.
    pending: AtomicU32,
    /// One of them could not be made for the raw way: the group stays as before for this run.
    refused: AtomicBool,
    /// How its last chain went ([`AS_BEFORE`], [`RAW`], or [`RAW_PACKED`]), 0 before the first.
    last: AtomicU8,
    /// Pinned decision of the last [`Part::First`] (`c256ba4a`, encoded as [`AS_BEFORE`],
    /// [`RAW`], or [`RAW_PACKED`]; `0` when none is pending), consumed by [`Part::Last`]
    /// (`58eaf4a1`) so a split-list RR toggle between blur X and blur Y can never run raw X with
    /// game Y (or vice versa).
    blur_skip: AtomicU8,
    /// The changes between raw and as-before, for the log.
    changes: AtomicU64,
}

impl Run {
    const fn new() -> Run {
        Run {
            made: AtomicU8::new(0),
            pending: AtomicU32::new(0),
            refused: AtomicBool::new(false),
            last: AtomicU8::new(0),
            blur_skip: AtomicU8::new(0),
            changes: AtomicU64::new(0),
        }
    }

    fn encode_state(raw: bool, skip_post: bool) -> u8 {
        match (raw, skip_post) {
            (false, _) => AS_BEFORE,
            (true, true) => RAW,
            (true, false) => RAW_PACKED,
        }
    }

    fn decode_state(code: u8) -> (bool, bool) {
        match code {
            RAW => (true, true),
            RAW_PACKED => (true, false),
            _ => (false, false),
        }
    }

    fn pin_blur(&self, raw: bool, skip_post: bool) {
        self.blur_skip.store(Self::encode_state(raw, skip_post), Release);
    }

    fn clear_blur(&self) {
        self.blur_skip.store(0, Release);
    }

    /// Last chain state for `part`: for [`Part::Last`], honours a pinned [`Part::First`] decision
    /// ahead of `self.last`.
    fn last_for(&self, part: Part) -> (bool, bool) {
        if part == Part::Last {
            let pinned = self.blur_skip.load(Acquire);
            if pinned != 0 {
                return Self::decode_state(pinned);
            }
        }
        Self::decode_state(self.last.load(Relaxed))
    }

    /// Records the build outcome of one raw-compiled program: sets its bit only on success, and
    /// marks the group refused on failure (both with `Release` ordering for [`Self::allowed`]).
    fn record_build(&self, bit: u8, ok: bool) {
        if ok {
            self.made.fetch_or(bit, Release);
        } else {
            self.refused.store(true, Release);
        }
    }

    /// Whether `group`'s pipelines made so far permit a chain to go raw: none refused, none still
    /// being made, and the ones the group needs made ([`ready`]).
    fn allowed(&self, group: Group) -> bool {
        !self.refused.load(Acquire) && self.pending.load(Acquire) == 0 && ready(group, self.made.load(Acquire))
    }
}

/// The sun's, then the lamps' ([`Group`] as an index).
static RUN: [Run; 2] = [Run::new(), Run::new()];
const AS_BEFORE: u8 = 1;
const RAW: u8 = 2;
const RAW_PACKED: u8 = 3;

/// Whether the pipelines of `group` made so far (`made`, [`Run::made`]) let a chain of it go raw.
///
/// The sun's: once both its blurs are made, which pass the raw traces' words on. NEAT waits for all
/// five; here the pipelines are made as they are bound ([`program`]), and a trace of a rate the game
/// never runs would hold the sun as before for good. A trace bound and not yet made is held by
/// [`Run::pending`].
///
/// The lamps' are not waited for: at some settings the game may never have the pipeline of one of
/// their six programs made (`c07823591d4c66c0`, or a trace of a rate it does not use), and lamps that
/// waited for all six would then never go raw.
fn ready(group: Group, made: u8) -> bool {
    match group {
        Group::Sun => made & SUN_BLURS == SUN_BLURS,
        Group::Lamps => true,
    }
}

// ---- The programs, made as they are bound ----

/// A made raw pipeline and its pre-cast handle (`crate::draw::State::keep_binding`).
#[derive(Clone)]
pub(crate) struct Made {
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) unk: Option<IUnknown>,
}

// SAFETY: both name one D3D12 pipeline state, a free-threaded object (the `IUnknown` is its
// pre-cast handle, never used apart from it), as `crate::pipeline::host::HostPipeline` keeps them.
unsafe impl Send for Made {}
unsafe impl Sync for Made {}

/// One of the programs of a group, as a host pipeline of it is bound.
pub(crate) struct Program {
    hash: &'static str,
    group: Group,
    part: Part,
    bit: u8,
    /// The pipeline of its raw version, once made: under the host pipeline's root signature, so what
    /// is bound for the one serves the other. Never set for non-raw-compiled post-passes/sentinels,
    /// a raw version that is the program itself, one still being made, or one refused (its group is
    /// then refused).
    raw: OnceLock<Made>,
}

impl Program {
    /// Whether this program is one of the sun's three trace passes (`ffd9788b`, `693d1d78`,
    /// `7ec122fc`).
    pub(crate) fn is_sun_trace(&self) -> bool {
        self.group == Group::Sun && self.part == Part::Trace
    }
}

/// A program met, by its hash and the root signature of its host pipeline (kept, so its address is
/// not another's while the entry lives).
struct Entry {
    hash: &'static str,
    root: ID3D12RootSignature,
    program: Arc<Program>,
}

/// The programs met since [`armed`]: a few dozen at most (two groups, a host pipeline or two each).
static PROGRAMS: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

/// The program of the sun's or the lamps' shadows that compute pipeline `p` runs, if it is one and
/// its group goes raw in this run (`LARP_RAW_SHADOWS`, `crate::shader_replace::raw_ready`). Met the
/// first time, its raw pipeline is begun on a thread of its own (until made the chain of its group
/// begins as before). Only called once [`armed`].
pub(crate) fn program(p: &HostPipeline) -> Option<Arc<Program>> {
    let stage = p.stages.first()?;
    let (group, part, bit) = Part::of(&stage.shader.hash)?;
    if !mode().covers(group) || !crate::shader_replace::raw_ready(group) {
        return None;
    }
    let hash = group.programs().iter().chain(group.extras()).find(|&&(h, _)| h == stage.shader.hash)?.0;
    let mut programs = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = programs.iter().find(|e| e.hash == hash && e.root == p.root) {
        return Some(entry.program.clone());
    }
    let program = Arc::new(Program { hash, group, part, bit, raw: OnceLock::new() });
    programs.push(Entry { hash, root: p.root.clone(), program: program.clone() });
    if bit == 0 {
        return Some(program);
    }
    // Pending before the entry is seen by another list, so no chain begins raw without it.
    let run = group.run();
    run.pending.fetch_add(1, AcqRel);
    drop(programs);
    let t = stage.translated();
    match crate::shader_replace::raw_code(hash, &t.host, t.replaced) {
        Ok(None) => {
            // The raw version is the program itself: it serves both ways.
            run.record_build(bit, true);
            run.pending.fetch_sub(1, AcqRel);
        }
        Err(why) => refuse(&program, hash, &why),
        Ok(Some(code)) => {
            let root = p.root.clone();
            let made = program.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("raw shadows {hash}"))
                .spawn(move || match make(&root, code) {
                    Ok(pso) => {
                        let unk = pso.cast::<IUnknown>().ok();
                        let _ = made.raw.set(Made { pso, unk });
                        let run = made.group.run();
                        run.record_build(made.bit, true);
                        run.pending.fetch_sub(1, AcqRel);
                        tracing::info!(hash, "{}: raw pipeline made", made.group.name());
                    }
                    Err(e) => refuse(&made, hash, &e.to_string()),
                });
            if let Err(e) = spawned {
                refuse(&program, hash, &format!("no thread to make it on ({e})"));
            }
        }
    }
    Some(program)
}

/// The raw version of `program` is not usable: its group stays as before for the run.
fn refuse(program: &Program, hash: &str, why: &str) {
    let run = program.group.run();
    run.record_build(program.bit, false);
    run.pending.fetch_sub(1, AcqRel);
    tracing::warn!(hash, "{}: never raw in this run, a program for that is not usable: {why}", program.group.name());
}

/// A compute pipeline of `code` under `root`.
fn make(root: &ID3D12RootSignature, code: &[u8]) -> windows::core::Result<ID3D12PipelineState> {
    // SAFETY: a live root signature of a live device.
    let mut device: Option<ID3D12Device> = None;
    unsafe { root.GetDevice(&mut device) }?;
    let device = device.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_POINTER))?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
        ..Default::default()
    };
    // SAFETY: the description points at live data for the call; the device is free-threaded.
    unsafe { device.CreateComputePipelineState(&desc) }
}

// ---- The chains of a list ----

/// How the shadows a list makes now go: the chain of each group ([`Chain`]), apart, as the game may
/// run the sun's programs and the lamps' in one list.
///
/// Can a frame mix the two ways? Each chain goes one way. The chains of one frame, in one list or in
/// several that threads record side by side, differ only where [`cleans`] changes while the frame's
/// lists are recorded; where a blur runs in a list with no trace of its group before it (it goes as
/// the group's last chain did, which may be another list's, of the frame before); and where a
/// program met in the middle of the run has no raw pipeline yet (the chain under way binds it as
/// before, and [`decide`] keeps every later chain as before until it is made). Each is the change of
/// one moment: in the next frame all chains of a group go the same way again, so a mix is not seen
/// for more than one frame. Nor is it garbage then: a raw blur passes on what the game's traces left,
/// unblurred, and the game's blur blurs the raw rays as it blurs its own traces' words; for the
/// lamps, whose traces run light by light, a mix between lights only gives one light's shadow more
/// noise than another's.
#[derive(Default)]
pub(crate) struct Chains {
    sun: Chain,
    lamps: Chain,
    /// The last host pipeline looked up in this list (by its PSO) and its program: a dispatch looks
    /// its pipeline up twice ([`Self::skip_pipeline`], then [`Self::bind_pipeline`]), and the game
    /// runs a pipeline many times in a row.
    seen: Option<(usize, Option<Arc<Program>>)>,
}

/// What a bind of a host pipeline takes from [`Chains::bind_pipeline`].
#[derive(Default)]
pub(crate) struct Bound {
    /// It is a program of the sun's or the lamps' shadows: never a cached bind (its PSO and, for a
    /// raw sun trace, user-data dword 0 change with the chain).
    pub(crate) shadow: bool,
    /// The raw pipeline to bind in place of its own (or its twin), where its chain goes raw.
    pub(crate) pso: Option<Made>,
    /// A raw sun trace: user-data dword 0, which none of the three reads otherwise, carries
    /// [`sun_leaf_shadows`] (1: vertex-UV alpha test of near shadow foliage).
    pub(crate) leaf: bool,
}

impl Chains {
    /// The program of compute pipeline `p` ([`program`]), by the list's last lookup where that was
    /// of the same PSO and (for a program) of the same hash.
    fn program_of(&mut self, p: &HostPipeline) -> Option<Arc<Program>> {
        let pso = p.pso.as_raw() as usize;
        if let Some((at, program)) = &self.seen
            && *at == pso
            && program.as_ref().is_none_or(|program| p.stages.first().is_some_and(|s| s.shader.hash == program.hash))
        {
            return program.clone();
        }
        let program = program(p);
        self.seen = Some((pso, program.clone()));
        program
    }

    /// [`Self::skip`] for a dispatch of compute pipeline `p`, before it is bound.
    pub(crate) fn skip_pipeline(&mut self, p: &HostPipeline) -> bool {
        self.program_of(p).is_some_and(|program| self.skip(&program))
    }

    /// [`Self::pipeline`] for a bind of compute pipeline `p`: advances its group's chain once.
    pub(crate) fn bind_pipeline(&mut self, p: &HostPipeline) -> Bound {
        let Some(program) = self.program_of(p) else { return Bound::default() };
        let pso = self.pipeline(&program);
        let leaf = pso.is_some() && program.is_sun_trace();
        if leaf && sun_leaf_shadows() {
            note_sun_leaf_active();
        }
        Bound { shadow: true, pso, leaf }
    }

    /// Whether `program`'s dispatch should be skipped entirely (before binding and indirect-arg
    /// clamping) because its group's chain is currently raw with post-pass skipping active.
    ///
    /// Mutates the chain only when returning `true`. When returning `false`, the caller proceeds
    /// to `bind()` where [`Self::pipeline`] advances the chain once.
    pub(crate) fn skip(&mut self, program: &Program) -> bool {
        self.skip_with(program.group, program.part, program.group.run())
    }

    fn skip_with(&mut self, group: Group, part: Part, run: &Run) -> bool {
        self.try_skip(group, part, |_| run.last_for(part))
    }

    fn try_skip(&mut self, group: Group, part: Part, last: impl FnOnce(Group) -> (bool, bool)) -> bool {
        let chain = match group {
            Group::Sun => &mut self.sun,
            Group::Lamps => &mut self.lamps,
        };
        let (next, skipped) = chain.try_skip(part, || last(group));
        *chain = next;
        skipped
    }

    /// The pipeline to bind for `program` in place of its host pipeline's own: that of its raw
    /// version, where its group's chain goes raw and the program has one made.
    pub(crate) fn pipeline(&mut self, program: &Program) -> Option<Made> {
        let raw = self.step_with(program.group, program.part, program.group.run(), decide);
        if raw { program.raw.get().cloned() } else { None }
    }

    fn step_with(&mut self, group: Group, part: Part, run: &Run, decide_fn: impl FnOnce(Group, bool) -> bool) -> bool {
        let skip_post = part != Part::Packed;
        let raw = self.step(group, part, |group| decide_fn(group, skip_post), |_| run.last_for(part));
        if part == Part::Packed && raw {
            let _ = run.last.compare_exchange(RAW, RAW_PACKED, Relaxed, Relaxed);
        }
        if part == Part::First {
            let chain = match group {
                Group::Sun => &self.sun,
                Group::Lamps => &self.lamps,
            };
            let skip_post = match *chain {
                Chain::Runs { skip_post, .. } | Chain::Over { skip_post, .. } => skip_post,
                Chain::Before => false,
            };
            run.pin_blur(raw, skip_post);
        } else if part == Part::Last {
            run.clear_blur();
        }
        raw
    }

    /// [`Chain::step`] of `group`'s chain, for a program of it that is bound as `part`.
    fn step(
        &mut self,
        group: Group,
        part: Part,
        decide: impl FnOnce(Group) -> bool,
        last: impl FnOnce(Group) -> (bool, bool),
    ) -> bool {
        let chain = match group {
            Group::Sun => &mut self.sun,
            Group::Lamps => &mut self.lamps,
        };
        let (next, raw) = chain.step(part, || decide(group), || last(group));
        *chain = next;
        raw
    }
}

/// How the programs of one group's shadows go that a list runs now.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Chain {
    /// None ran yet.
    #[default]
    Before,
    /// The chain is on its way: whether raw, and whether skippable post-passes are skipped.
    Runs { raw: bool, skip_post: bool },
    /// Its last blur ran (or was skipped): whether raw, and whether post-passes (including
    /// `SkipAfter`) are skipped.
    Over { raw: bool, skip_post: bool },
}

impl Chain {
    /// Checks whether `part` should be skipped before binding. Mutates the chain only when
    /// returning `true`; returning `false` leaves `self` unchanged so [`Self::step`] in `bind()`
    /// advances the chain exactly once.
    fn try_skip(self, part: Part, last: impl FnOnce() -> (bool, bool)) -> (Chain, bool) {
        if !part.skippable() {
            return (self, false);
        }
        let (raw, skip_post) = match (self, part) {
            (Chain::Runs { raw, skip_post }, _) => (raw, skip_post),
            (Chain::Over { raw, skip_post }, Part::SkipLast | Part::SkipAfter) => (raw, skip_post),
            (Chain::Before | Chain::Over { .. }, _) => last(),
        };
        if !(raw && skip_post) {
            return (self, false);
        }
        let next = if matches!(part, Part::SkipLast | Part::SkipAfter) {
            Chain::Over { raw: true, skip_post: true }
        } else {
            Chain::Runs { raw: true, skip_post: true }
        };
        (next, true)
    }

    /// The chain once `part` is bound, and whether that goes raw. A trace that begins a chain asks
    /// `decide`; a blur/helper with no trace before it in its list goes as the `last` chain did,
    /// whose traces it most likely follows. A last blur or cleanup bound after a last blur keeps
    /// the way: the same one bound again (its dispatch was dropped, or comes in parts), the lamps'
    /// second form after the first, or `16a299aa` right after `b1eb5db3`.
    fn step(self, part: Part, decide: impl FnOnce() -> bool, last: impl FnOnce() -> (bool, bool)) -> (Chain, bool) {
        let (raw, skip_post) = match (self, part) {
            (Chain::Runs { raw, .. }, Part::Packed) => (raw, false),
            (_, Part::Packed) => (decide(), false),
            (Chain::Runs { raw, skip_post }, _) => (raw, skip_post),
            (Chain::Over { raw, skip_post }, Part::Last | Part::SkipLast | Part::SkipAfter) => (raw, skip_post),
            (_, Part::Trace) => (decide(), true),
            (_, Part::Skip | Part::First | Part::SkipLast | Part::Last | Part::SkipAfter) => last(),
        };
        let next = if matches!(part, Part::Last | Part::SkipLast | Part::SkipAfter) {
            Chain::Over { raw, skip_post }
        } else {
            Chain::Runs { raw, skip_post }
        };
        (next, raw)
    }
}

/// Whether a chain of `group` that begins now goes raw: while Ray Reconstruction upscales
/// ([`cleans`]), once its pipelines are [`ready`], none being made and none refused.
fn decide(group: Group, skip_post: bool) -> bool {
    let run = group.run();
    let raw = run.allowed(group) && cleans();
    let now = Run::encode_state(raw, skip_post);
    let prev = run.last.swap(now, Relaxed);
    if prev == 0 || (prev != AS_BEFORE) != raw {
        let changes = run.changes.fetch_add(1, Relaxed) + 1;
        if changes <= 10 || changes.is_multiple_of(100) {
            let way = if raw { "raw, Ray Reconstruction cleans them" } else { "as before" };
            tracing::info!(changes, "{}: {way}", group.name());
        }
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::{Chain, Chains, Group, Mode, Part, Run, SUN_BLURS, all, goes_on, ready, sun_leaf_shadows_of};

    /// What a dispatch does under `draw.rs`'s `skip()` -> `bind()/pipeline()` flow.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Action {
        /// Skipped before `bind()` and indirect-arg clamping.
        Skipped,
        /// Bound and dispatched; `true` selects raw PSO (if present), `false` normal PSO.
        Run(bool),
    }

    /// Runs `parts` of one group in one list through `try_skip` then `step` (if not skipped),
    /// matching `State::dispatch` / `State::execute_indirect` + `State::bind`.
    fn run_dispatch(parts: &[Part], answers: &[bool], last: (bool, bool)) -> Vec<Action> {
        let mut answers = answers.iter();
        let mut chain = Chain::default();
        let went = parts
            .iter()
            .map(|&part| {
                let (next, skipped) = chain.try_skip(part, || last);
                chain = next;
                if skipped {
                    return Action::Skipped;
                }
                let (next, raw) = chain.step(part, || *answers.next().expect("asked once a chain"), || last);
                chain = next;
                Action::Run(raw)
            })
            .collect();
        assert!(answers.next().is_none(), "every answer was asked for");
        went
    }

    #[test]
    fn the_programs_have_their_groups_parts_and_a_bit_each() {
        use Part::{First, Last, Packed, Skip, SkipAfter, SkipLast, Trace};
        let sun = ["ffd9788ba9fec033", "693d1d787d4a22eb", "7ec122fc9eedf367", "c256ba4a5ae07ebe", "58eaf4a171102e0a"];
        let lamps =
            ["96ccb14ef981fd85", "0e64f14fae060d04", "002e93a6cc2aa355", "dbdbf36298727135", "b1eb5db361c10621", "c07823591d4c66c0"];
        let of = |hashes: &[&str], group: Group| {
            let found: Vec<_> = hashes.iter().map(|hash| Part::of(hash).expect("one of the group's")).collect();
            assert!(found.iter().all(|&(g, _, _)| g == group), "{group:?}");
            assert_eq!(found.iter().fold(0u8, |bits, &(_, _, bit)| bits | bit), all(group));
            assert_eq!(found.iter().map(|(_, _, bit)| bit.count_ones()).sum::<u32>() as usize, hashes.len());
            assert_eq!(Group::hashes(group).collect::<Vec<_>>(), hashes);
            found.into_iter().map(|(_, part, _)| part).collect::<Vec<_>>()
        };
        assert_eq!(of(&sun, Group::Sun), [Trace, Trace, Trace, First, Last]);
        assert_eq!(of(&lamps, Group::Lamps), [Trace, Trace, Trace, Trace, SkipLast, Last]);
        assert_eq!((all(Group::Sun), all(Group::Lamps)), (0x1f, 0x3f));
        // The sun's blurs are its First and Last.
        assert_eq!(SUN_BLURS, Part::of(sun[3]).unwrap().2 | Part::of(sun[4]).unwrap().2);

        // Non-raw-compiled extras: bit 0, not in Group::hashes().
        let extras = [
            ("7f2808ba4a8ce8ad", Group::Sun, Skip),
            ("07c93bfb77fecebb", Group::Lamps, Packed),
            ("2818f3c910f74e70", Group::Lamps, Skip),
            ("03546d9c50d82518", Group::Lamps, Skip),
            ("2f0101814913d7df", Group::Lamps, Skip),
            ("16a299aaa23d8bfb", Group::Lamps, SkipAfter),
        ];
        let all_raw: Vec<_> = Group::ALL.into_iter().flat_map(Group::hashes).collect();
        for (hash, group, part) in extras {
            assert_eq!(Part::of(hash), Some((group, part, 0)), "{hash}");
            assert!(!all_raw.contains(&hash), "{hash} must not be in Group::hashes()");
        }
        assert!(Part::of("191ecaed66eea3b1").is_none());
    }

    #[test]
    fn the_sun_waits_for_its_two_blurs_and_the_lamps_for_none() {
        for made in [0x1f, 0x18, 0x19, 0x1e] {
            assert!(ready(Group::Sun, made), "{made:#x}");
        }
        for made in [0, 0x07, 0x0f, 0x17, 0x0b] {
            assert!(!ready(Group::Sun, made), "{made:#x}");
        }
        for made in [0, 0x01, 0x0f, 0x2f, 0x3f] {
            assert!(ready(Group::Lamps, made), "{made:#x}");
        }
    }

    #[test]
    fn refused_or_pending_programs_hold_their_group_as_before() {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let sun = Run::new();
        sun.record_build(1, true);
        assert!(!sun.allowed(Group::Sun), "no blur made");
        sun.record_build(SUN_BLURS, true);
        assert!(sun.allowed(Group::Sun));
        // A trace met later and still being made holds the group until made.
        sun.pending.fetch_add(1, AcqRel);
        assert!(!sun.allowed(Group::Sun));
        sun.pending.fetch_sub(1, AcqRel);
        assert!(sun.allowed(Group::Sun));
        // A refused program never sets its bit and holds the group for the run.
        sun.record_build(1 << 2, false);
        assert_eq!(sun.made.load(Acquire), 0x19);
        assert!(!sun.allowed(Group::Sun));

        let lamps = Run::new();
        assert!(lamps.allowed(Group::Lamps));
        lamps.record_build(1 << 2, false);
        assert_eq!(lamps.made.load(Acquire), 0);
        assert!(!lamps.allowed(Group::Lamps));
    }

    #[test]
    fn sun_chain_skips_dilate_and_runs_raw_blurs_when_raw() {
        use Action::{Run, Skipped};
        use Part::{First, Last, Skip, Trace};
        let frame = [Trace, Trace, Trace, Skip, Skip, Skip, First, Last];
        assert_eq!(
            run_dispatch(&frame, &[true], (false, false)),
            [Run(true), Run(true), Run(true), Skipped, Skipped, Skipped, Run(true), Run(true)]
        );
        assert_eq!(run_dispatch(&frame, &[false], (true, true)), [Run(false); 8]);

        // Two frames in one list: raw then non-raw; repeated Last does not ask anew.
        let two = [Trace, Skip, First, Last, Last, Trace, Skip, First, Last];
        assert_eq!(
            run_dispatch(&two, &[true, false], (false, false)),
            [Run(true), Skipped, Run(true), Run(true), Run(true), Run(false), Run(false), Run(false), Run(false)]
        );
    }

    #[test]
    fn lamps_unpacked_chain_skips_all_seven_post_passes_when_raw() {
        use Action::{Run, Skipped};
        use Part::{Skip, SkipAfter, SkipLast, Trace};
        let frame = [
            Trace, Trace, Trace, Trace, // 96cc, 0e64, 002e, dbdb
            Skip, Skip, Skip, Skip, Skip, // 2818, 3x 0354, 2f01
            SkipLast,  // b1eb5db3
            SkipAfter, // 16a299aa
        ];
        assert_eq!(
            run_dispatch(&frame, &[true], (false, false)),
            [Run(true), Run(true), Run(true), Run(true), Skipped, Skipped, Skipped, Skipped, Skipped, Skipped, Skipped]
        );
        assert_eq!(run_dispatch(&frame, &[false], (true, true)), [Run(false); 11]);

        // Next frame starts with Trace and asks anew.
        let two = [Trace, Skip, SkipLast, SkipAfter, Trace, Skip, SkipLast, SkipAfter];
        assert_eq!(
            run_dispatch(&two, &[true, false], (false, false)),
            [Run(true), Skipped, Skipped, Skipped, Run(false), Run(false), Run(false), Run(false)]
        );
    }

    /// A frame with both groups raw (unpacked lamps): the sun's three radius dilates (`7f2808ba`)
    /// and the lamps' seven post-passes (`2818f3c9`, three `03546d9c`, `2f010181`, `b1eb5db3`,
    /// `16a299aa`) are skipped; the sun's two blurs (`c256ba4a`, `58eaf4a1`) still run, as their
    /// compact raw passthrough in place of the game's taps (NEAT skipped them too before
    /// `001cc92`, twelve then).
    #[test]
    fn both_groups_raw_skip_ten_passes_a_frame_and_thin_two() {
        use Part::{First, Last, Skip, SkipAfter, SkipLast, Trace};
        let sun = [Trace, Skip, Skip, Skip, First, Last];
        let lamps = [Trace, Skip, Skip, Skip, Skip, Skip, SkipLast, SkipAfter];
        let went = |parts: &[Part]| run_dispatch(parts, &[true], (false, false));
        let count = |parts: &[Part], what: Action| went(parts).iter().filter(|&&a| a == what).count();
        assert_eq!(count(&sun, Action::Skipped) + count(&lamps, Action::Skipped), 10);
        assert_eq!(went(&sun)[4..], [Action::Run(true), Action::Run(true)]);
    }

    #[test]
    fn packed_sentinel_disables_post_pass_skipping_while_keeping_c0782359_raw() {
        use Action::Run;
        use Part::{Last, Packed, Skip, SkipAfter, SkipLast, Trace};
        // Packed trace starts the chain: helpers and 16a299aa run; c0782359 still uses raw PSO.
        let packed = [Packed, Skip, Skip, Skip, Skip, Skip, Last, SkipAfter];
        assert_eq!(run_dispatch(&packed, &[true], (true, true)), [Run(true); 8]);
        assert_eq!(run_dispatch(&packed, &[false], (true, true)), [Run(false); 8]);

        // Packed trace after an unpacked trace in the same chain: disables skip_post without re-asking.
        let mixed = [Trace, Packed, Skip, SkipLast, Last, SkipAfter];
        assert_eq!(run_dispatch(&mixed, &[true], (false, false)), [Run(true); 6]);
    }

    #[test]
    fn split_list_post_passes_follow_last_chain_state() {
        use Action::{Run, Skipped};
        use Part::{First, Last, Skip, SkipAfter, SkipLast, Trace};
        // Raw unpacked from previous list -> Skip/SkipLast/SkipAfter skipped, First/Last run raw.
        assert_eq!(run_dispatch(&[Skip, First, Last], &[], (true, true)), [Skipped, Run(true), Run(true)]);
        assert_eq!(run_dispatch(&[SkipLast, SkipAfter], &[], (true, true)), [Skipped; 2]);
        assert_eq!(run_dispatch(&[SkipAfter], &[], (true, true)), [Skipped]);
        assert_eq!(
            run_dispatch(&[First, Last, Trace, First, Last], &[false], (true, true)),
            [Run(true), Run(true), Run(false), Run(false), Run(false)]
        );

        // Non-raw from previous list -> run normally.
        assert_eq!(run_dispatch(&[Skip, First, Last], &[], (false, false)), [Run(false); 3]);
        assert_eq!(run_dispatch(&[SkipLast, SkipAfter], &[], (false, false)), [Run(false); 2]);
        assert_eq!(run_dispatch(&[SkipAfter], &[], (false, false)), [Run(false)]);

        // Raw packed from previous list -> do not skip helpers, keep Last raw.
        assert_eq!(run_dispatch(&[Skip, Last, SkipAfter], &[], (true, false)), [Run(true); 3]);
    }

    #[test]
    fn the_sun_and_the_lamps_chain_apart() {
        use Action::{Run, Skipped};
        use Part::{First, Last, Skip, SkipAfter, SkipLast, Trace};
        let mut chains = Chains::default();
        let mut asked = Vec::new();
        let mut dispatch = |group, part| {
            if chains.try_skip(group, part, |_| panic!("every post-pass follows a trace")) {
                return Skipped;
            }
            let raw = chains.step(
                group,
                part,
                |group| {
                    asked.push(group);
                    group == Group::Sun
                },
                |_| panic!("every post-pass follows a trace"),
            );
            Run(raw)
        };
        let went = [
            dispatch(Group::Sun, Trace),
            dispatch(Group::Lamps, Trace),
            dispatch(Group::Sun, Skip),
            dispatch(Group::Lamps, Skip),
            dispatch(Group::Sun, First),
            dispatch(Group::Lamps, SkipLast),
            dispatch(Group::Sun, Last),
            dispatch(Group::Lamps, SkipAfter),
        ];
        assert_eq!(went, [Run(true), Run(false), Skipped, Run(false), Run(true), Run(false), Run(true), Run(false)]);
        assert_eq!(asked, [Group::Sun, Group::Lamps]);
    }

    #[test]
    fn larp_raw_shadows_names_the_groups() {
        for (value, mode) in [
            (None, Mode::Off),
            (Some(""), Mode::Off),
            (Some("false"), Mode::Off),
            (Some("no"), Mode::Off),
            (Some("1"), Mode::Both),
            (Some("both"), Mode::Both),
            (Some("on"), Mode::Both),
            (Some("lamps"), Mode::Both),
            (Some("0"), Mode::Off),
            (Some(" 0 "), Mode::Off),
            (Some("off"), Mode::Off),
            (Some("OFF"), Mode::Off),
            (Some("sun"), Mode::Sun),
            (Some("Sun "), Mode::Sun),
        ] {
            assert_eq!(Mode::of(value), mode, "{value:?}");
        }
        let covered = |mode: Mode| Group::ALL.map(|group| mode.covers(group));
        assert_eq!(covered(Mode::Off), [false, false]);
        assert_eq!(covered(Mode::Sun), [true, false]);
        assert_eq!(covered(Mode::Both), [true, true]);
    }

    #[test]
    fn larp_sun_leaf_shadows_parses_env_values() {
        for (value, expected) in [
            (None, true),
            (Some(""), true),
            (Some("1"), true),
            (Some("on"), true),
            (Some("true"), true),
            (Some("0"), false),
            (Some(" 0 "), false),
            (Some("off"), false),
            (Some("OFF"), false),
            (Some(" Off "), false),
        ] {
            assert_eq!(sun_leaf_shadows_of(value), expected, "{value:?}");
        }
    }

    #[test]
    fn raw_input_waits_for_a_frame_by_ray_reconstruction_and_a_fresh_gbuffer() {
        // It took the frame before, and the G-buffer is this frame's.
        assert!(goes_on(100, 99, Some(100), 4));
        // Nothing yet, or DLSS SR took the last frame (no RR at all: never raw).
        assert!(!goes_on(100, 0, Some(100), 4));
        assert!(!goes_on(100, 0, None, 4));
        // Another upscaler took over without a word.
        assert!(goes_on(100, 98, Some(100), 4) && !goes_on(100, 97, Some(100), 4));
        // The limit `gather` falls back by, and no G-buffer at all.
        assert!(goes_on(100, 99, Some(96), 4) && !goes_on(100, 99, Some(95), 4));
        assert!(!goes_on(100, 99, None, 4));
        // Noted by another thread after `now` was read.
        assert!(goes_on(100, 101, Some(101), 4));
    }

    #[test]
    fn split_list_rr_toggle_between_sun_blur_x_and_y_keeps_raw_decision_pinned() {
        use std::sync::atomic::Ordering::Relaxed;
        use Action::{Run as ActRun, Skipped};
        use Part::{First, Last, Trace};

        let dispatch = |chains: &mut Chains, run: &Run, part: Part, rr_on: bool| -> Action {
            if chains.skip_with(Group::Sun, part, run) {
                return Skipped;
            }
            let raw = chains.step_with(Group::Sun, part, run, |_, skip_post| {
                run.last.store(Run::encode_state(rr_on, skip_post), Relaxed);
                rr_on
            });
            ActRun(raw)
        };

        // Case 1: RR is ON when blur X (First) runs on list 1 -> X runs raw.
        // RR toggles OFF before blur Y (Last) runs on list 2 -> Y must ALSO run raw.
        let run = Run::new();
        let mut list1 = Chains::default();
        let mut list2 = Chains::default();
        assert_eq!(dispatch(&mut list1, &run, Trace, true), ActRun(true));
        assert_eq!(dispatch(&mut list1, &run, First, true), ActRun(true));
        run.last.store(super::AS_BEFORE, Relaxed);
        assert_eq!(dispatch(&mut list2, &run, Last, false), ActRun(true));
        assert_eq!(run.blur_skip.load(Relaxed), 0, "pin is consumed after Last");

        // Case 2: RR is OFF when blur X runs on list 1 -> X runs non-raw.
        // RR toggles ON before blur Y runs on list 2 -> Y must ALSO run non-raw.
        let mut list3 = Chains::default();
        let mut list4 = Chains::default();
        assert_eq!(dispatch(&mut list3, &run, Trace, false), ActRun(false));
        assert_eq!(dispatch(&mut list3, &run, First, false), ActRun(false));
        run.last.store(super::RAW, Relaxed);
        assert_eq!(dispatch(&mut list4, &run, Last, true), ActRun(false));
        assert_eq!(run.blur_skip.load(Relaxed), 0, "pin is consumed after Last runs");
    }
}
