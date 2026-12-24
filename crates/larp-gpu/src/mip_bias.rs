//! `LARP_MIP_BIAS`: a texture LOD bias added to the samplers the title makes
//! (`CreateSampler` and `CreateSamplerX`). Unset or empty: `stable` (below),
//! which adds zero to ordinary samplers at native resolution and sharpens
//! textures the upscalers would otherwise leave at the render size's mips.
//! `off` (or any value that is not a mode or a number): the title's own
//! bias. The independent anisotropy setting still applies.
//!
//! - `auto`: NVIDIA's advice for DLSS (Programming Guide 3.5, `DlssMipLevelBias
//!   = NativeBias + log2(render width / display width) - 1.0`): the title's
//!   bias plus `log2(ratio) - 1`, only while an upscaler (DLSS/FSR) is active
//!   (else nothing). At 720 to 1080, 1440, 2160: -1.585, -2.0, -2.585.
//! - `auto-soft`: `log2(ratio)` only (the guide's bound when `auto` flickers;
//!   Intel's XeSS / AMD FSR formula): -0.585, -1.0, -1.585.
//! - `stable`: `log2(ratio)` only while upscaling, and only on samplers whose
//!   own bias is not already negative (no stacking on a title bias; Tequila).
//! - a number (`-1.5`, `0.5`): that offset.
//!
//! The offset is added to the title's incoming `desc.MipLODBias` (so it stacks
//! on top of any in-game `manual_mip_bias` or title upscaler bias already
//! written into the descriptor) and the sum is clamped to the D3D12 range.
//! Kept as the title made them: comparison samplers, minimum and maximum
//! reduction samplers, samplers whose LOD range is flat (no mip filter, or
//! `min_lod >= max_lod`), and point samplers (point minification and
//! magnification, not anisotropic).
//!
//! Console samplers marked by a negative secondary bias already contain
//! upscaler compensation. Use their softened bias instead of stacking a
//! second automatic offset. Registered slots are rebuilt on scale changes
//! from their original words (larp-more-better v0.6.3, GPL-3.0-or-later).
//! Static samplers in root signatures are untouched. After 30 s or 256
//! samplers we log the incoming bias histogram and stop collecting stats.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The environment variable name.
pub(crate) const SWITCH: &str = "LARP_MIP_BIAS";

/// Samplers seen after which the summary is logged (or [`SUMMARY_AFTER`]).
const SUMMARY_SAMPLERS: u64 = 256;
const SUMMARY_AFTER: Duration = Duration::from_secs(30);
/// The most an offset can be (the D3D12 range's size).
const MAX_OFFSET: f32 = 16.0;

/// The scene's width over the display's width while DLSS/FSR is active, as f32
/// bits (`0`: upscaler off or unknown). Updated by `crate::dlss` via [`set_scale`].
static RENDER_RATIO: AtomicU32 = AtomicU32::new(0);
/// Set once the one-time histogram summary has been logged so steady-state
/// sampler creation never touches the stats mutex.
static SUMMARISED: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    Off,
    Auto,
    AutoSoft,
    Stable,
    Offset(f32),
}

/// The mode a value names; anything unreadable is off.
pub(crate) fn parse(value: &str) -> Mode {
    let value = value.trim();
    if value.eq_ignore_ascii_case("auto") {
        return Mode::Auto;
    }
    if value.eq_ignore_ascii_case("auto-soft") {
        return Mode::AutoSoft;
    }
    if value.eq_ignore_ascii_case("stable") {
        return Mode::Stable;
    }
    match value.parse::<f32>() {
        Ok(v) if v.is_finite() => Mode::Offset(v.clamp(-MAX_OFFSET, MAX_OFFSET)),
        _ => Mode::Off,
    }
}

/// The mode when `LARP_MIP_BIAS` is unset or empty: Tequila's own
/// `log2(render/display)` that never stacks on a title bias, 0 at native.
pub(crate) const DEFAULT: Mode = Mode::Stable;

/// The mode a `LARP_MIP_BIAS` value configures: [`DEFAULT`] when unset or
/// empty, else what it names ([`parse`]; `off` and anything unreadable: off).
pub(crate) fn configured(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("") => DEFAULT,
        Some(v) => parse(v),
    }
}

/// The mode configured by `LARP_MIP_BIAS` at startup.
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| configured(std::env::var(SWITCH).ok().as_deref()))
}

/// Pass `Some(render_width / display_width)` while an upscaler is active,
/// or `None` when off. Repeated reports from dispatch avoid the heap lock.
pub(crate) fn set_scale(ratio: Option<f32>) {
    let bits = ratio.filter(|r| r.is_finite() && *r > 0.0).map_or(0, f32::to_bits);
    if RENDER_RATIO.swap(bits, Relaxed) != bits && mode() != Mode::Off {
        crate::sampler::render_scale_changed();
    }
}

fn render_ratio() -> Option<f32> {
    let bits = RENDER_RATIO.load(Relaxed);
    (bits != 0).then(|| f32::from_bits(bits))
}

fn describe(mode: Mode) -> String {
    match mode {
        Mode::Off => "off, the title's own bias".into(),
        Mode::Auto => "auto, log2(render/display) - 1 with upscaler on, else 0".into(),
        Mode::AutoSoft => "auto-soft, log2(render/display) with upscaler on, else 0".into(),
        Mode::Stable => "stable, log2(render/display) while upscaling, on non-negative title biases".into(),
        Mode::Offset(v) => format!("offset {v:+.3}"),
    }
}

/// The offset to add for `mode`, given the scene's width over the display's
/// (`None`: upscaler off) and the sampler's own bias. Always finite.
pub(crate) fn offset(mode: Mode, ratio: Option<f32>, own: f32) -> f32 {
    let log = |ratio: Option<f32>| ratio.filter(|r| r.is_finite() && *r > 0.0).map(f32::log2);
    let v = match mode {
        Mode::Off => 0.0,
        Mode::Auto => log(ratio).map_or(0.0, |l| l - 1.0),
        Mode::AutoSoft => log(ratio).unwrap_or(0.0),
        // Below 1 only: DLAA and native output need no compensation.
        Mode::Stable if own.is_finite() && own >= 0.0 => log(ratio.filter(|&r| r < 1.0)).unwrap_or(0.0),
        Mode::Stable => 0.0,
        Mode::Offset(v) => v,
    };
    if v.is_finite() {
        v.clamp(-MAX_OFFSET, MAX_OFFSET)
    } else {
        0.0
    }
}

/// What became of one sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Changed,
    /// The offset was 0 or the sum clamped back to the same bias.
    Same,
    Comparison,
    Reduction,
    FlatLod,
    Point,
}

// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later (#4160).
// D3D12 selects comparison sampling through Filter. A plain filter may carry
// an unused ComparisonFunc, including ALWAYS from CreateSamplerX.
fn keep_reason(desc: &D3D12_SAMPLER_DESC) -> Option<Verdict> {
    let filter = desc.Filter.0;
    match (filter >> 7) & 3 {
        1 => Some(Verdict::Comparison),
        2 | 3 => Some(Verdict::Reduction),
        _ if desc.MinLOD >= desc.MaxLOD => Some(Verdict::FlatLod),
        _ if filter & 0x40 == 0 && filter & 0x14 == 0 => Some(Verdict::Point),
        _ => None,
    }
}

/// Use the same filter classification for initial writes and live scale changes.
pub(crate) fn trackable(desc: &D3D12_SAMPLER_DESC) -> bool {
    desc.MinLOD < desc.MaxLOD && keep_reason(desc).is_none()
}

/// `desc` with `offset` added to its bias, or as it was when it is one of the
/// kinds kept.
fn apply(mut desc: D3D12_SAMPLER_DESC, offset: f32) -> (D3D12_SAMPLER_DESC, Verdict) {
    let verdict = if let Some(reason) = keep_reason(&desc) {
        reason
    } else if offset == 0.0 {
        Verdict::Same
    } else {
        let bias = if desc.MipLODBias.is_nan() { 0.0 } else { desc.MipLODBias };
        let new = (bias + offset).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
        if new == desc.MipLODBias {
            Verdict::Same
        } else {
            desc.MipLODBias = new;
            Verdict::Changed
        }
    };
    (desc, verdict)
}

/// Bucket edges of the title's own biases (upper bounds, the last open).
const EDGES: [f32; 6] = [-1.0, -0.5, -0.01, 0.01, 0.5, 1.0];
const LABELS: [&str; 7] = ["<-1", "-1..-0.5", "-0.5..0", "0", "0..0.5", "0.5..1", ">1"];

#[derive(Default)]
struct Stats {
    first: Option<Instant>,
    announced: bool,
    summarised: bool,
    total: u64,
    buckets: [u64; 7],
    changed: u64,
    same: u64,
    kept: [u64; 4],
}

impl Stats {
    fn add(&mut self, own: f32, verdict: Verdict) {
        self.total += 1;
        let own = if own.is_nan() { 0.0 } else { own };
        self.buckets[EDGES.iter().position(|&e| own < e).unwrap_or(EDGES.len())] += 1;
        match verdict {
            Verdict::Changed => self.changed += 1,
            Verdict::Same => self.same += 1,
            Verdict::Comparison => self.kept[0] += 1,
            Verdict::Reduction => self.kept[1] += 1,
            Verdict::FlatLod => self.kept[2] += 1,
            Verdict::Point => self.kept[3] += 1,
        }
    }

    fn summary(&self) -> String {
        let hist = LABELS
            .iter()
            .zip(self.buckets)
            .map(|(l, n)| format!("{l}: {n}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "LARP_MIP_BIAS: {} samplers; the title's own biases {hist}; changed {}, unchanged by the sum {}, kept: comparison {}, min/max {}, flat LOD range {}, point {}",
            self.total, self.changed, self.same, self.kept[0], self.kept[1], self.kept[2], self.kept[3]
        )
    }
}

fn stats() -> &'static Mutex<Stats> {
    static STATS: OnceLock<Mutex<Stats>> = OnceLock::new();
    STATS.get_or_init(Mutex::default)
}

pub(crate) fn adjust_console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let desc = adjust_with(mode(), crate::sampler::console(words), crate::sampler::secondary(words));
    crate::sampler::one_tap(words, desc)
}

/// Native sampler descriptions have no secondary bias. Anisotropy is
/// independent of the mip bias switch.
pub(crate) fn adjust(desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    let desc = crate::sampler::promote(desc, crate::sampler::aniso16_enabled());
    adjust_with(mode(), desc, 0.0)
}

fn sampler_offset(mode: Mode, ratio: Option<f32>, own: f32, second: f32) -> f32 {
    match mode {
        Mode::Off => 0.0,
        Mode::Offset(_) => crate::sampler::softened(second, ratio) + offset(mode, ratio, own),
        _ if second < 0.0 => crate::sampler::softened(second, ratio),
        _ => second + offset(mode, ratio, own + second),
    }
}

fn adjust_with(mode: Mode, desc: D3D12_SAMPLER_DESC, second: f32) -> D3D12_SAMPLER_DESC {
    if mode == Mode::Off {
        return desc;
    }
    let ratio = render_ratio();
    let delta = sampler_offset(mode, ratio, desc.MipLODBias, second);
    let (out, verdict) = apply(desc, delta);
    if SUMMARISED.load(Relaxed) {
        return out;
    }
    let mut stats = stats().lock().unwrap_or_else(|e| e.into_inner());
    let first = *stats.first.get_or_insert_with(Instant::now);
    if !stats.announced {
        stats.announced = true;
        tracing::info!(
            "LARP_MIP_BIAS: {}; offset now {:+.3} (render/display {})",
            describe(mode),
            delta,
            ratio.map_or("n/a, upscaler off".to_string(), |r| format!("{r:.3}"))
        );
    }
    stats.add(desc.MipLODBias, verdict);
    if stats.total >= SUMMARY_SAMPLERS || first.elapsed() >= SUMMARY_AFTER {
        summarise(&mut stats);
    }
    out
}

fn summarise(stats: &mut Stats) {
    if stats.summarised {
        return;
    }
    stats.summarised = true;
    SUMMARISED.store(true, Relaxed);
    tracing::info!("{}", stats.summary());
}

/// From the periodic report: the summary [`SUMMARY_AFTER`] past the first
/// sampler even when the title makes no further one (it makes its samplers
/// at startup, so the check in [`adjust`] alone may never come).
pub(crate) fn report() {
    if SUMMARISED.load(Relaxed) {
        return;
    }
    let mut stats = stats().lock().unwrap_or_else(|e| e.into_inner());
    if stats.first.is_some_and(|first| first.elapsed() >= SUMMARY_AFTER) {
        summarise(&mut stats);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(words: impl FnOnce(&mut [u32; 27])) -> D3D12_SAMPLER_DESC {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear
        w[2] = 1;
        w[3] = 2; // linear mips
        w[10] = 1000.0f32.to_bits();
        words(&mut w);
        crate::sampler::console(&w)
    }

    #[test]
    fn the_switch_parses() {
        assert_eq!(parse(""), Mode::Off);
        assert_eq!(parse("nonsense"), Mode::Off);
        assert_eq!(parse("NaN"), Mode::Off);
        assert_eq!(parse("inf"), Mode::Off);
        assert_eq!(parse(" auto "), Mode::Auto);
        assert_eq!(parse("AUTO-SOFT"), Mode::AutoSoft);
        assert_eq!(parse(" STABLE "), Mode::Stable);
        assert_eq!(parse("-1.5"), Mode::Offset(-1.5));
        assert_eq!(parse("0.5"), Mode::Offset(0.5));
        assert_eq!(parse("-99"), Mode::Offset(-MAX_OFFSET));
    }

    #[test]
    fn the_offsets_follow_the_guide() {
        let offset = |mode, ratio| super::offset(mode, ratio, 0.0);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-3;
        let r = |render: f32, display: f32| Some(render / display);
        assert!(close(offset(Mode::Auto, r(720.0, 1080.0)), -1.585));
        assert!(close(offset(Mode::Auto, r(720.0, 1440.0)), -2.0));
        assert!(close(offset(Mode::Auto, r(720.0, 2160.0)), -2.585));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 1080.0)), -0.585));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 1440.0)), -1.0));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 2160.0)), -1.585));
        // Without upscaler, or an unusable ratio: nothing.
        for ratio in [None, Some(0.0), Some(-1.0), Some(f32::NAN), Some(f32::INFINITY)] {
            assert_eq!(offset(Mode::Auto, ratio), 0.0, "{ratio:?}");
            assert_eq!(offset(Mode::AutoSoft, ratio), 0.0, "{ratio:?}");
            assert_eq!(offset(Mode::Stable, ratio), 0.0, "{ratio:?}");
        }
        assert_eq!(offset(Mode::Offset(0.5), None), 0.5);
        assert_eq!(offset(Mode::Offset(f32::NAN), None), 0.0);
        assert_eq!(offset(Mode::Off, r(720.0, 1080.0)), 0.0);
    }

    #[test]
    fn stable_only_compensates_upscaling_without_stacking_negative_bias() {
        let stable = |own: f32, ratio| {
            let d = desc(|w| w[11] = own.to_bits());
            let delta = offset(Mode::Stable, Some(ratio), d.MipLODBias);
            apply(d, delta).0.MipLODBias
        };
        assert_eq!(stable(0.0, 0.5), -1.0);
        assert_eq!(stable(0.25, 0.5), -0.75);
        assert_eq!(stable(-0.25, 0.5), -0.25);
        assert_eq!(stable(-1.5, 0.5), -1.5);
        assert_eq!(stable(0.25, 1.0), 0.25);
        assert_eq!(stable(0.25, 1.5), 0.25);
        assert_eq!(offset(Mode::AutoSoft, Some(0.5), -0.25), -1.0);
    }

    #[test]
    fn marked_console_bias_tracks_scale_without_stacking_or_accumulating() {
        let original = desc(|w| w[11] = 0.25f32.to_bits());
        let at = |mode, ratio, second| {
            let delta = sampler_offset(mode, ratio, original.MipLODBias, second);
            apply(original, delta).0.MipLODBias
        };
        let nvidia = std::env::var("LARP_TEXTURE_BIAS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("nvidia"));
        for mode in [Mode::Stable, Mode::Auto, Mode::AutoSoft] {
            for (scale, second, standard, guide) in [
                (1.0, -1.0, -0.17, 0.25),
                (2.0 / 3.0, -1.585, -0.755, -1.285),
                (0.5, -2.0, -0.75, -1.70),
                (1.0 / 3.0, -2.0, -0.50, -2.2849624),
                (0.5, -2.0, -0.75, -1.70),
                (0.5, -0.5, 0.25, -0.20),
            ] {
                let expected = if nvidia { guide } else { standard };
                assert!((at(mode, Some(scale), second) - expected).abs() < 1e-5);
            }
        }
        assert_eq!(at(Mode::Off, Some(0.5), -2.0), 0.25);
        let expected = if nvidia { -1.20 } else { -0.25 };
        assert!((at(Mode::Offset(0.5), Some(0.5), -2.0) - expected).abs() < 1e-5);
        assert_eq!(at(Mode::Stable, None, 0.5), 0.75);
        assert_eq!(at(Mode::Stable, None, 0.0), 0.25);
    }

    #[test]
    fn the_offset_adds_to_the_titles_bias_and_clamps() {
        let own = desc(|w| w[11] = (-0.5f32).to_bits());
        let (d, v) = apply(own, -1.5);
        assert_eq!((d.MipLODBias, v), (-2.0, Verdict::Changed));
        // Everything else is as it was.
        let mut back = d;
        back.MipLODBias = own.MipLODBias;
        assert_eq!(format!("{back:?}"), format!("{own:?}"));
        let (d, _) = apply(own, -100.0);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        let (d, _) = apply(own, 100.0);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        let (d, v) = apply(own, 0.0);
        assert_eq!((d.MipLODBias, v), (-0.5, Verdict::Same));
        // A bias already at the end the offset pushes towards stays.
        let at_min = desc(|w| w[11] = (-16.0f32).to_bits());
        assert_eq!(apply(at_min, -1.0).1, Verdict::Same);
    }

    #[test]
    fn normal_filters_ignore_unused_comparison_functions() {
        // CreateSamplerX maps ALWAYS to an ordinary filter. CreateSampler
        // can also carry an unused comparison function on a plain filter.
        for (min, mag) in [(1, 1), (3, 3)] {
            let plain = desc(|w| (w[1], w[2], w[16]) = (mag, min, 8));
            assert_eq!(plain.ComparisonFunc, D3D12_COMPARISON_FUNC_ALWAYS);
            for func in 1..=8 {
                let mut input = plain;
                input.ComparisonFunc = D3D12_COMPARISON_FUNC(func);
                for bias in [-0.5, 0.5] {
                    let (out, verdict) = apply(input, bias);
                    assert!(trackable(&input));
                    assert_eq!(verdict, Verdict::Changed);
                    assert_eq!(
                        out,
                        D3D12_SAMPLER_DESC {
                            MipLODBias: bias,
                            ..input
                        }
                    );
                }
                assert_eq!(apply(input, 0.0).0, input);
            }
        }
    }

    #[test]
    fn comparison_and_reduction_filters_always_keep_their_bias() {
        for mode in 0..=2 {
            let mut input = desc(|w| (w[5], w[11], w[16]) = (mode, 0.25f32.to_bits(), 4));
            let expected = if mode == 0 {
                Verdict::Comparison
            } else {
                Verdict::Reduction
            };
            for func in 1..=8 {
                input.ComparisonFunc = D3D12_COMPARISON_FUNC(func);
                assert!(!trackable(&input));
                assert_eq!(apply(input, -1.0), (input, expected));
            }
        }
    }

    #[test]
    fn the_kinds_kept_keep_the_titles_bias() {
        let bias = 0.25f32.to_bits();
        let kept = |d: D3D12_SAMPLER_DESC, why: Verdict| {
            let (out, v) = apply(d, -2.0);
            assert_eq!(v, why);
            assert_eq!(out.MipLODBias, 0.25);
        };
        kept(desc(|w| (w[11], w[16]) = (bias, 4)), Verdict::Comparison);
        kept(desc(|w| (w[11], w[5]) = (bias, 1)), Verdict::Reduction);
        kept(desc(|w| (w[11], w[5]) = (bias, 2)), Verdict::Reduction);
        kept(desc(|w| (w[11], w[3]) = (bias, 0)), Verdict::FlatLod);
        kept(desc(|w| (w[11], w[9], w[10]) = (bias, 3.0f32.to_bits(), 3.0f32.to_bits())), Verdict::FlatLod);
        kept(desc(|w| (w[11], w[1], w[2]) = (bias, 0, 0)), Verdict::Point);
        // Point magnification alone, or anisotropic, are biased.
        assert_eq!(apply(desc(|w| (w[11], w[1], w[2]) = (bias, 0, 1)), -2.0).1, Verdict::Changed);
        assert_eq!(apply(desc(|w| (w[11], w[1], w[2], w[13]) = (bias, 3, 3, 8)), -2.0).1, Verdict::Changed);
    }

    #[test]
    fn unset_or_empty_is_stable_and_off_opts_out() {
        assert_eq!(configured(None), Mode::Stable);
        assert_eq!(configured(Some("")), Mode::Stable);
        assert_eq!(configured(Some("  ")), Mode::Stable);
        for off in ["off", "OFF", " false ", "no", "none"] {
            assert_eq!(configured(Some(off)), Mode::Off, "{off}");
        }
        assert_eq!(configured(Some("auto")), Mode::Auto);
        assert_eq!(configured(Some("-1")), Mode::Offset(-1.0));
    }

    /// The default is nothing at native: DLAA, 1.0x and the title's own
    /// upscaling (no ratio) keep every bias, and only upscaling sharpens.
    #[test]
    fn the_default_changes_nothing_at_native_resolution() {
        for own in [-1.0, -0.5, 0.0, 0.25, 2.0] {
            for ratio in [None, Some(1.0), Some(1.5)] {
                assert_eq!(offset(DEFAULT, ratio, own), 0.0, "{own} {ratio:?}");
            }
        }
        let native = desc(|w| w[11] = 0.0f32.to_bits());
        let (out, verdict) = apply(native, offset(DEFAULT, Some(1.0), native.MipLODBias));
        assert_eq!(verdict, Verdict::Same);
        assert_eq!(format!("{out:?}"), format!("{native:?}"));
        // DLSS Quality at 1080p (720p render) and Performance at 4K.
        assert!((offset(DEFAULT, Some(2.0 / 3.0), 0.0) - (-0.585)).abs() < 1e-3);
        assert_eq!(offset(DEFAULT, Some(0.5), 0.0), -1.0);
        // Never stacked on a title's own negative bias.
        assert_eq!(offset(DEFAULT, Some(0.5), -0.5), 0.0);
    }

    /// Off (`LARP_MIP_BIAS=off`) hands the description back as it came.
    #[test]
    fn off_leaves_the_descriptor_alone() {
        for d in [
            desc(|w| w[11] = (-0.75f32).to_bits()),
            desc(|w| w[16] = 4),
            desc(|w| w[3] = 0),
            desc(|_| ()),
        ] {
            assert_eq!(format!("{:?}", adjust_with(Mode::Off, d, -2.0)), format!("{d:?}"));
        }
    }

    /// The configured mode as the environment has it: the default unless set.
    #[test]
    fn the_configured_mode_defaults_to_stable() {
        if std::env::var_os(SWITCH).is_none() {
            assert_eq!(mode(), Mode::Stable);
        }
    }

    #[test]
    fn the_histogram_buckets_the_titles_biases() {
        let mut s = Stats::default();
        for (own, v) in [
            (-2.0, Verdict::Changed),
            (-1.0, Verdict::Changed),
            (0.0, Verdict::Same),
            (0.0, Verdict::Point),
            (0.4, Verdict::Comparison),
            (7.0, Verdict::Reduction),
            (f32::NAN, Verdict::FlatLod),
        ] {
            s.add(own, v);
        }
        assert_eq!(s.buckets, [1, 1, 0, 3, 1, 0, 1]);
        assert_eq!((s.total, s.changed, s.same, s.kept), (7, 2, 1, [1, 1, 1, 1]));
        assert!(s.summary().contains("7 samplers"));
    }

    static SCALE_TEST: Mutex<()> = Mutex::new(());

    #[test]
    fn set_scale_updates_and_clears_render_ratio() {
        let _guard = SCALE_TEST.lock().unwrap();
        set_scale(Some(0.6667));
        assert_eq!(render_ratio(), Some(0.6667));
        set_scale(Some(0.0));
        assert_eq!(render_ratio(), None);
        set_scale(Some(-0.5));
        assert_eq!(render_ratio(), None);
        set_scale(Some(f32::NAN));
        assert_eq!(render_ratio(), None);
        set_scale(Some(0.5));
        assert_eq!(render_ratio(), Some(0.5));
        set_scale(None);
        assert_eq!(render_ratio(), None);
    }

    #[test]
    fn sampler_heap_rewrites_only_live_marked_slots_when_scale_changes() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;

        let _guard = SCALE_TEST.lock().unwrap();
        let warp = || -> windows::core::Result<ID3D12Device> {
            // SAFETY: a standalone software adapter, independent of the gameplay device.
            unsafe {
                let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
                let mut device = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
                Ok(device.unwrap())
            }
        };
        let Ok(device) = warp() else {
            eprintln!("WARP unavailable, skipping live descriptor test");
            return;
        };
        // SAFETY: a CPU-only heap with one slot, never used by a GPU queue.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 1,
                ..Default::default()
            })
        }.unwrap();
        let live = crate::sampler::note_heap(&heap).unwrap();
        // SAFETY: slot zero is within this live heap.
        let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let mut words = [0u32; 27];
        words[1..4].copy_from_slice(&[1, 1, 2]);
        words[6..9].fill(1);
        words[10] = 12.0f32.to_bits();
        words[12] = (-2.0f32).to_bits();
        words[16] = 8; // ordinary filter with unused ALWAYS
        set_scale(Some(0.5));
        live.write(at, Some(&words), || {
            // SAFETY: the test owns this sampler slot.
            unsafe { device.CreateSampler(&adjust_console(&words), at) };
        });
        set_scale(Some(1.0 / 3.0));
        let count = usize::from(mode() != Mode::Off);
        assert_eq!(live.rewrites(), count);
        set_scale(Some(1.0 / 3.0));
        assert_eq!(live.rewrites(), count);
        words[12] = 0;
        live.write(at, None, || {
            // SAFETY: replace the marked descriptor in the same live slot.
            unsafe { device.CreateSampler(&crate::sampler::console(&words), at) };
        });
        set_scale(None);
        assert_eq!(live.rewrites(), count);
        let weak = std::sync::Arc::downgrade(&live);
        drop(live);
        assert!(weak.upgrade().is_none());
    }
}
