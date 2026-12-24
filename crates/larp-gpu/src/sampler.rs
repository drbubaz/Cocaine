//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)
//! Secondary bias, live sampler updates and anisotropy adapted from
//! larp-more-better v0.6.3 (GPL-3.0-or-later).
//! Existing anisotropic filters default to 16x. Set `LARP_ANISO_16=0` to keep the title's limit.
//! `LARP_TEXTURE_BIAS=nvidia` opts negative secondary biases into the DLSS guide curve.
//! Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use windows::Win32::Graphics::Direct3D12::*;

fn parse_aniso16(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None | Some("") => true,
        Some(v) => !["0", "off", "false", "no"]
            .iter()
            .any(|off| v.eq_ignore_ascii_case(off)),
    }
}

pub(crate) fn aniso16_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_aniso16(std::env::var("LARP_ANISO_16").ok().as_deref()))
}

/// Raises plain anisotropic samplers only: comparison, minimum and maximum
/// ones keep the title's ratio (VODKA v0.9.0 951d0324e, larp-more-better,
/// GPL-3.0-or-later).
pub(crate) fn promote(mut desc: D3D12_SAMPLER_DESC, enabled: bool) -> D3D12_SAMPLER_DESC {
    if enabled && desc.Filter == D3D12_FILTER_ANISOTROPIC {
        desc.MaxAnisotropy = 16;
    }
    desc
}

/// Signed 2.4 fixed-point secondary bias, already decoded by the title.
pub(crate) fn secondary(words: &[u32; 27]) -> f32 {
    let bias = f32::from_bits(words[12]);
    if bias.is_finite() {
        bias.clamp(-2.0, 31.0 / 16.0)
    } else {
        0.0
    }
}

const QUALITY_OFFSET: f32 = 0.58;

/// Soften the negative secondary bias without crossing zero. Before the
/// first scale observation infer the ratio from the title's log2(r) - 1.
fn auto_offset_for_scale(scale: f32, second: f32) -> f32 {
    let x = if scale > 0.2 && scale <= 1.0 {
        -scale.log2()
    } else {
        (-(second + 1.0)).max(0.0)
    };
    let offset = if x <= 1.0 {
        x
    } else {
        1.0 + (x - 1.0) * (0.25 / 0.585)
    };
    ((offset * 100.0).round() / 100.0).max(QUALITY_OFFSET)
}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
fn parse_nvidia_curve(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("nvidia"))
}

fn nvidia_curve() -> bool {
    static NVIDIA: OnceLock<bool> = OnceLock::new();
    *NVIDIA.get_or_init(|| {
        let on = parse_nvidia_curve(std::env::var("LARP_TEXTURE_BIAS").ok().as_deref());
        if on {
            tracing::info!("samplers: NVIDIA DLSS mip bias curve active (LARP_TEXTURE_BIAS=nvidia)");
        }
        on
    })
}

/// Match the DLSS guide with a 0.05 margin, easing to zero at DLAA.
/// Subtract the bias already encoded by the title, including its -2 limit.
fn nvidia_offset_for_scale(scale: f32, second: f32) -> f32 {
    const DLAA: f32 = 0.99;
    const FULL_BIAS: f32 = 0.85;
    let scale = if scale.is_finite() && scale > 0.2 {
        scale
    } else {
        2.0f32.powf((second.clamp(-2.0, 0.0) + 1.0).min(0.0))
    };
    if scale >= DLAA {
        return 1.0;
    }
    let log = scale.log2();
    let ramp = ((DLAA - scale) / (DLAA - FULL_BIAS)).clamp(0.0, 1.0);
    let target = log - ramp * 0.95;
    (target - (log - 1.0).clamp(-2.0, 0.0)).clamp(-1.0, 1.0)
}

fn marked_bias(second: f32, scale: f32, nvidia: bool) -> f32 {
    let offset = if nvidia {
        nvidia_offset_for_scale(scale, second)
    } else {
        auto_offset_for_scale(scale, second)
    };
    (second + offset).clamp(-3.0, 0.0)
}

pub(crate) fn softened(second: f32, ratio: Option<f32>) -> f32 {
    if second < 0.0 {
        marked_bias(second, ratio.unwrap_or_default(), nvidia_curve())
    } else {
        second
    }
}

/// Original unadjusted sampler description for live `LARP_MIP_BIAS`
/// rebuilding when upscaler render scale changes (adapted from
/// larp-more-better v0.6.3, GPL-3.0-or-later, extended to cover ordinary
/// `Mode::Stable` console and native `CreateSampler` descriptors).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Tracked {
    Console([u32; 27]),
    Native(D3D12_SAMPLER_DESC),
}

/// Keep the original descriptors, never a previously adjusted descriptor.
#[derive(Default)]
struct Marked(HashMap<usize, Tracked>);

impl Marked {
    fn written(&mut self, at: usize, words: Option<&[u32; 27]>) {
        if let Some(words) = words.filter(|w| crate::mip_bias::trackable(&console(w))) {
            self.0.insert(at, Tracked::Console(*words));
        } else {
            self.0.remove(&at);
        }
    }

    fn written_native(&mut self, at: usize, raw: Option<&D3D12_SAMPLER_DESC>) {
        if let Some(raw) = raw.filter(|d| crate::mip_bias::trackable(d)) {
            self.0.insert(at, Tracked::Native(*raw));
        } else {
            self.0.remove(&at);
        }
    }
}

/// One registration owned by the sampler heap. The registry holds only
/// weak references so retiring a heap also retires its slot addresses.
pub(crate) struct LiveHeap {
    device: ID3D12Device,
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    count: usize,
    marked: Mutex<Marked>,
    #[cfg(test)]
    rewrites: std::sync::atomic::AtomicUsize,
}

static HEAPS: Mutex<Vec<Weak<LiveHeap>>> = Mutex::new(Vec::new());

pub(crate) fn note_heap(heap: &ID3D12DescriptorHeap) -> Option<Arc<LiveHeap>> {
    // SAFETY: query the live heap and its owning device, retaining both.
    let (desc, start, device, step) = unsafe {
        let desc = heap.GetDesc();
        if desc.Type != D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
            return None;
        }
        let mut device: Option<ID3D12Device> = None;
        heap.GetDevice(&mut device).ok()?;
        let device = device?;
        let step = device.GetDescriptorHandleIncrementSize(desc.Type) as usize;
        (
            desc,
            heap.GetCPUDescriptorHandleForHeapStart().ptr,
            device,
            step,
        )
    };
    let live = Arc::new(LiveHeap {
        device,
        _heap: heap.clone(),
        start,
        step,
        count: desc.NumDescriptors as usize,
        marked: Mutex::default(),
        #[cfg(test)]
        rewrites: Default::default(),
    });
    let mut heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.strong_count() > 0);
    heaps.push(Arc::downgrade(&live));
    Some(live)
}

impl LiveHeap {
    #[cfg(test)]
    pub(crate) fn rewrites(&self) -> usize {
        self.rewrites.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Serialize the initial write and slot reuse with scale changes.
    /// Pass None to clear any tracked entry when overwriting a slot with a
    /// plain/untracked sampler.
    pub(crate) fn write(
        &self,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
        words: Option<&[u32; 27]>,
        create: impl FnOnce(),
    ) {
        let mut marked = self.marked.lock().unwrap_or_else(|e| e.into_inner());
        create();
        if contains_slot(self.start, self.step, self.count, at.ptr) {
            marked.written(at.ptr, words);
        }
    }

    /// Serialize a native `CreateSampler` write with scale changes and track
    /// its unadjusted descriptor for live `mip_bias` rewriting.
    pub(crate) fn write_native(
        &self,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
        raw: Option<&D3D12_SAMPLER_DESC>,
        create: impl FnOnce(),
    ) {
        let mut marked = self.marked.lock().unwrap_or_else(|e| e.into_inner());
        create();
        if contains_slot(self.start, self.step, self.count, at.ptr) {
            marked.written_native(at.ptr, raw);
        }
    }

    fn remake(&self) -> usize {
        let marked = self.marked.lock().unwrap_or_else(|e| e.into_inner());
        let mut made = 0usize;
        for (&ptr, entry) in &marked.0 {
            let desc = match entry {
                Tracked::Console(words) => crate::mip_bias::adjust_console(words),
                Tracked::Native(raw) => crate::mip_bias::adjust(*raw),
            };
            // SAFETY: write recorded only aligned slots in this retained
            // sampler heap. Slot overwrites take the same lock.
            unsafe {
                self.device
                    .CreateSampler(&desc, D3D12_CPU_DESCRIPTOR_HANDLE { ptr })
            };
            made += 1;
            #[cfg(test)]
            self.rewrites
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        made
    }
}

fn find_heap(at: usize) -> Option<Arc<LiveHeap>> {
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(Weak::upgrade)
        .find(|h| contains_slot(h.start, h.step, h.count, at))
}

/// Serializes a console sampler write (`CreateSamplerX`) with live scale
/// rewrites and tracks it for [`render_scale_changed`].
pub(crate) fn write_console(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    words: &[u32; 27],
    create: impl FnOnce(),
) {
    if let Some(live) = find_heap(at.ptr) {
        live.write(at, Some(words), create);
    } else {
        create();
    }
}

/// Serializes a native `CreateSampler` write with live scale rewrites and
/// tracks its unadjusted descriptor for [`render_scale_changed`].
pub(crate) fn write_native(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    raw: &D3D12_SAMPLER_DESC,
    create: impl FnOnce(),
) {
    if let Some(live) = find_heap(at.ptr) {
        live.write_native(at, Some(raw), create);
    } else {
        create();
    }
}

/// Clears any tracked sampler entry when a slot is overwritten with a plain
/// or null sampler.
pub(crate) fn clear_slot(at: D3D12_CPU_DESCRIPTOR_HANDLE, create: impl FnOnce()) {
    if let Some(live) = find_heap(at.ptr) {
        live.write(at, None, create);
    } else {
        create();
    }
}

fn contains_slot(start: usize, step: usize, count: usize, ptr: usize) -> bool {
    step != 0
        && ptr
            .checked_sub(start)
            .is_some_and(|n| n.is_multiple_of(step) && n / step < count)
}

pub(crate) fn render_scale_changed() {
    let live: Vec<_> = HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(Weak::upgrade)
        .collect();
    let mut rewritten = 0usize;
    for heap in live {
        rewritten += heap.remake();
    }
    if rewritten != 0 {
        tracing::info!(
            samplers = rewritten,
            "samplers: live mip LOD bias updated after render scale change"
        );
    }
}

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            // Tequila 94e3ef8: leave LARP_MIP_BIAS to the shared host policy.
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    let desc = Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host();
    promote(desc, aniso16_enabled())
}

/// `desc`, made of `words` and biased, as a point sampler if the title asks
/// for anisotropic point with one tap: that reads one texel, where an
/// anisotropic sampler of the host smooths. None for every other sampler.
fn as_point(words: &[u32; 27], mut desc: D3D12_SAMPLER_DESC) -> Option<D3D12_SAMPLER_DESC> {
    if words[1] != 2 || words[2] != 2 || words[13] > 1 {
        return None;
    }
    desc.Filter.0 = desc.Filter.0 & !0x7f | i32::from(words[3] == 2);
    desc.MaxAnisotropy = 1;
    Some(desc)
}

/// `LARP_SAMPLER_ONE_TAP=1`: [`as_point`], off until its pictures are
/// compared. The switch is read, and so logged, only if the title has such a
/// sampler. After the bias, which `crate::mip_bias` keeps from point
/// samplers: the title's bias for its upscaler still picks the mip.
/// Adapted from VODKA v0.9.0 (951d0324e) and larp-more-better, GPL-3.0-or-later.
pub(crate) fn one_tap(words: &[u32; 27], desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = || crate::perf_flags::env_bool_default_off(&ON, "LARP_SAMPLER_ONE_TAP", "one-tap anisotropic point samplers read one texel");
    as_point(words, desc).filter(|_| on()).unwrap_or(desc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_floor_stabilizes_dlaa_and_softens_lower_scales() {
        for (scale, expected) in [
            (1.0, 0.58),
            (2.0 / 3.0, 0.58),
            (0.58, 0.79),
            (0.5, 1.0),
            (1.0 / 3.0, 1.25),
        ] {
            assert_eq!(auto_offset_for_scale(scale, -2.0), expected);
        }
        for scale in [1.0f32, 0.77, 0.7, 2.0 / 3.0] {
            let on_screen = marked_bias(scale.log2() - 1.0, scale, false) - scale.log2();
            assert!((on_screen + 0.42).abs() < 0.001);
        }
        assert_eq!(marked_bias(-0.25, 0.5, false), 0.0);
        assert_eq!(marked_bias(-2.0, 0.0, false), -1.0);
        assert_eq!(softened(0.5, Some(0.5)), 0.5);
    }

    #[test]
    fn nvidia_bias_is_opt_in_and_tracks_the_guide_below_the_console_limit() {
        for value in [None, Some(""), Some("auto"), Some("0.5"), Some("nv")] {
            assert!(!parse_nvidia_curve(value));
        }
        for value in ["nvidia", " NVIDIA ", "Nvidia\r\n"] {
            assert!(parse_nvidia_curve(Some(value)));
        }
        for (scale, guide) in [(0.5f32, -1.95), (0.58, -1.736), (2.0 / 3.0, -1.535), (1.0 / 3.0, -2.535)] {
            let second = (scale.log2() - 1.0).max(-2.0);
            let bias = marked_bias(second, scale, true);
            assert!((bias - guide).abs() < 0.002, "scale={scale} bias={bias}");
        }
        for scale in [1.0, 1.5, 0.0, f32::NAN, f32::INFINITY] {
            assert_eq!(marked_bias(-1.0, scale, true), 0.0);
        }
        assert_eq!(marked_bias(-2.0, 0.0, true), marked_bias(-2.0, 0.5, true));
        assert_eq!(marked_bias(-2.0, 0.21, true), -3.0);
        assert_eq!(marked_bias(-0.25, 0.99, true), 0.0);
        let ramp = marked_bias(0.92f32.log2() - 1.0, 0.92, true);
        assert!((ramp - (0.92f32.log2() - 0.475)).abs() < 1e-5);
    }

    #[test]
    fn configured_texture_bias_only_changes_marked_samplers() {
        let asked = parse_nvidia_curve(std::env::var("LARP_TEXTURE_BIAS").ok().as_deref());
        let expected = if asked { -1.95 } else { -1.0 };
        assert!((softened(-2.0, Some(0.5)) - expected).abs() < 1e-5);
        for second in [0.0f32, -0.0, 0.5] {
            assert_eq!(softened(second, Some(0.5)).to_bits(), second.to_bits());
        }
    }

    #[test]
    fn slot_reuse_tracks_stable_console_and_native_samplers_and_validates_heap_stride() {
        assert!(contains_slot(64, 16, 2, 64));
        assert!(contains_slot(64, 16, 2, 80));
        for ptr in [0, 63, 65, 96, usize::MAX] {
            assert!(!contains_slot(64, 16, 2, ptr));
        }
        assert!(!contains_slot(64, 0, 2, 64));
        let mut marked = Marked::default();
        // Mip-filtered linear console sampler (ordinary own=0.0, secondary=0.0 AND negative secondary).
        let mut w = [0u32; 27];
        w[1..4].copy_from_slice(&[1, 1, 2]);
        w[6..9].fill(1);
        w[10] = 12.0f32.to_bits();
        w[12] = (-2.585f32).to_bits();
        assert_eq!(secondary(&w), -2.0);
        marked.written(64, Some(&w));
        marked.written(80, Some(&w));
        marked.written(64, None);
        assert_eq!(marked.0.len(), 1);
        assert_eq!(marked.0[&80], Tracked::Console(w));
        // Ordinary Mode::Stable console samplers (secondary == 0.0, own >= 0.0) stay tracked!
        w[12] = 0.0f32.to_bits();
        w[16] = 8; // ALWAYS is unused on this ordinary filter.
        marked.written(80, Some(&w));
        assert_eq!(marked.0[&80], Tracked::Console(w));
        // Point or flat-LOD console samplers are not tracked and clear prior marks.
        let mut point = w;
        point[1..4].copy_from_slice(&[0, 0, 1]);
        marked.written(80, Some(&point));
        assert!(marked.0.is_empty());
        // Native CreateSampler descriptors (linear/aniso with mip range) are tracked too.
        let native_linear = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_ANISOTROPIC,
            MaxAnisotropy: 8,
            ComparisonFunc: D3D12_COMPARISON_FUNC_LESS, // unused on an ordinary native filter
            MinLOD: 0.0,
            MaxLOD: f32::MAX,
            ..Default::default()
        };
        marked.written_native(96, Some(&native_linear));
        assert_eq!(marked.0[&96], Tracked::Native(native_linear));
        let native_cmp = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
            ComparisonFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
            ..native_linear
        };
        marked.written_native(96, Some(&native_cmp));
        assert!(marked.0.is_empty());
        w[12] = 3.0f32.to_bits();
        assert_eq!(secondary(&w), 31.0 / 16.0);
    }

    #[test]
    fn aniso16_defaults_on_and_only_promotes_anisotropic_filters() {
        for raw in [None, Some(""), Some("1"), Some(" ON "), Some("true"), Some("Yes")] {
            assert!(parse_aniso16(raw));
        }
        for raw in ["0", " OFF ", "false", "no"] {
            assert!(!parse_aniso16(Some(raw)));
        }
        for (filter, expected) in [
            (D3D12_FILTER_MIN_MAG_MIP_LINEAR, 4),
            (D3D12_FILTER_MIN_MAG_MIP_POINT, 4),
            (D3D12_FILTER_ANISOTROPIC, 16),
            (D3D12_FILTER_COMPARISON_ANISOTROPIC, 4),
            (D3D12_FILTER_MINIMUM_ANISOTROPIC, 4),
            (D3D12_FILTER_MAXIMUM_ANISOTROPIC, 4),
        ] {
            let d = D3D12_SAMPLER_DESC {
                Filter: filter,
                MaxAnisotropy: 4,
                ..Default::default()
            };
            assert_eq!(promote(d, false).MaxAnisotropy, 4);
            assert_eq!(promote(d, true).MaxAnisotropy, expected);
            assert_eq!(promote(d, true).Filter, filter);
        }
    }

    #[test]
    fn an_anisotropic_point_sampler_with_one_tap_reads_one_texel() {
        let mut words = [0; 27];
        words[10] = 12.0f32.to_bits();
        for (mip, compare, filter) in [
            (1, 0, D3D12_FILTER_MIN_MAG_MIP_POINT),
            (2, 0, D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR),
            (2, 4, D3D12_FILTER_COMPARISON_MIN_MAG_POINT_MIP_LINEAR),
        ] {
            words[1..4].copy_from_slice(&[2, 2, mip]);
            words[16] = compare;
            for taps in [0, 1] {
                words[13] = taps;
                // Its bias stays: it still picks the mip.
                let point = as_point(&words, D3D12_SAMPLER_DESC { MipLODBias: -0.75, ..console(&words) }).unwrap();
                assert_eq!((point.Filter, point.MaxAnisotropy), (filter, 1));
                assert_eq!((point.MipLODBias, point.MinLOD, point.MaxLOD), (-0.75, 0.0, 12.0));
            }
        }
        for (mag, min, taps) in [(2, 2, 2), (2, 1, 1), (1, 2, 1), (2, 3, 1), (3, 3, 1), (0, 0, 1), (1, 1, 1)] {
            (words[1], words[2], words[13]) = (mag, min, taps);
            assert!(as_point(&words, console(&words)).is_none(), "{mag} {min} {taps}");
        }
    }

    #[test]
    fn console_passes_title_bias_to_the_shared_policy_unchanged() {
        let mut words = [0; 27];
        words[10] = 8.0f32.to_bits();
        for filters in [[1, 1, 2], [3, 3, 2], [0, 0, 1], [1, 1, 0]] {
            words[1..=3].copy_from_slice(&filters);
            for bias in [-1.5f32, -0.0, 0.5] {
                words[11] = bias.to_bits();
                assert_eq!(console(&words).MipLODBias.to_bits(), words[11]);
            }
        }
    }
}
