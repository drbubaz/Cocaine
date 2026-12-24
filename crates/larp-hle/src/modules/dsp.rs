// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
// Performance changes adapted from VODKA v0.7.7 (2b49376), GPL-3.0-or-later.
//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Supported convolutions run on dedicated workers by default.
//!
//! Mono convolutions of 1024-frame blocks are computed on the CPU ([`conv`]):
//! the only streams the title activates (one wet-only convolution on each
//! channel of its two reverb submixes; four 256-frame mixer blocks make one
//! command, gains 1 and 1). The impulse response is
//! the title's wave asset as stored, in the coprocessor's own layout:
//! 2048-float partitions of interleaved complex bins (a last partition
//! starting with the word 0xFFFFACE1 is a marker, not response), convolved
//! with a ring of the input blocks' spectra. The title's code computes no
//! transform, so the layout is read off the assets, not off the code.
// shortcut: stereo and 512-frame convolutions, and the other block
// transforms, are not computed (the title activates none); their outputs
// are zeros.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use super::apu::workers::{Pool, Workers};
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<UnsafeCell<Status>>,
    id: u32,
    asynchronous: bool,
    blocks: Blocks,
    /// A mono convolution of 1024-frame blocks, computed here ([`conv`]);
    /// `None` for every other stream, whose output is silence.
    conv: Mutex<Option<conv::Convolver>>,
}

const MAX_IN_FLIGHT: u32 = 2;
static LATE: AtomicU64 = AtomicU64::new(0);
static FULL: AtomicU64 = AtomicU64::new(0);

/// The mixer must let the worker run when both slots are occupied. Share
/// the buffer pool's lock so checking capacity and parking cannot miss a
/// completion. The worker never holds this lock while convolving.
#[derive(Default)]
struct Blocks {
    state: Mutex<BlockState>,
    completed: Condvar,
}

#[derive(Default)]
struct BlockState {
    in_flight: u32,
    waiters: u32,
    spare: Vec<Vec<f32>>,
}

impl Blocks {
    fn new(asynchronous: bool) -> Self {
        let mut blocks = Self::default();
        if asynchronous {
            // A late block may overlap the next one. Keep both buffers
            // across bursts instead of allocating a second one every time.
            blocks.state.get_mut().unwrap().spare = (0..MAX_IN_FLIGHT)
                .map(|_| Vec::with_capacity(conv::BLOCK))
                .collect();
        }
        blocks
    }

    // The second result permits inline completion only when this command
    // has no predecessor in flight. The title has one submitter per stream.
    fn reserve(&self, copy: bool, ticket: u32) -> (Option<Vec<f32>>, bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let full = state.in_flight >= MAX_IN_FLIGHT;
        if full {
            state.waiters += 1;
            state = self
                .completed
                .wait_while(state, |s| s.in_flight >= MAX_IN_FLIGHT)
                .unwrap_or_else(|e| e.into_inner());
            state.waiters -= 1;
        }
        let late = state.in_flight != 0;
        state.in_flight += 1;
        let input = copy.then(|| state.spare.pop().unwrap_or_default());
        drop(state);
        if full && FULL.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(
                "audio DSP: a block waited for room, {MAX_IN_FLIGHT} of its stream's blocks still in flight (said once)"
            );
        }
        if late && LATE.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::debug!(
                ticket,
                "audio DSP: block reserved while previous block still running"
            );
        }
        (input, !late)
    }

    /// Last access to the stream. Notify under the lock so teardown cannot
    /// free the condition variable before this worker has finished using it.
    fn complete(&self, input: Option<Vec<f32>>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(input) = input {
            state.spare.push(input);
        }
        state.in_flight -= 1;
        if state.waiters != 0 {
            self.completed.notify_all();
        }
    }

    fn drain(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.in_flight == 0 {
            return;
        }
        state.waiters += 1;
        let (mut state, timeout) = self
            .completed
            .wait_timeout_while(state, Duration::from_secs(5), |s| s.in_flight != 0)
            .unwrap_or_else(|e| e.into_inner());
        if timeout.timed_out() {
            let left = state.in_flight;
            drop(state);
            tracing::error!(
                left,
                "audio DSP: deactivate still waiting after 5 s for worker threads to drain"
            );
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state = self
                .completed
                .wait_while(guard, |s| s.in_flight != 0)
                .unwrap_or_else(|e| e.into_inner());
        }
        state.waiters -= 1;
    }
}

fn asynchronous() -> bool {
    super::apu::asynchronous()
}


struct Job {
    stream: *const Stream,
    input: Option<Vec<f32>>,
    title_input: *const f32,
    gains: [f32; 2],
    output: *mut f32,
    ticket: u32,
}

// SAFETY: stream outlives its blocks (deactivation drains `in_flight`), and
// `output` is the title's buffer for this block.
unsafe impl Send for Job {}

fn workers() -> &'static Workers<Job> {
    static WORKERS: OnceLock<Workers<Job>> = OnceLock::new();
    WORKERS.get_or_init(|| Workers::new(Pool::Dsp, run))
}

/// CPU convolution of mono 1024-frame blocks with a partitioned
/// frequency-domain impulse response.
pub mod conv {
    use std::sync::OnceLock;

    /// Frames in one block.
    pub const BLOCK: usize = 1024;
    /// The transform's size, and the floats in one impulse response
    /// partition (bins 0..1024, interleaved re/im).
    const N: usize = 2 * BLOCK;
    /// The first word of a trailing partition that is not response.
    const MARKER: u32 = 0xFFFF_ACE1;

    const FFT_LOG2: u32 = N.trailing_zeros();
    const IFFT_SCALE: f32 = 2.0 / N as f32;

    struct FftPlan {
        bit_rev: [u16; N],
        fwd_re: Vec<f32>,
        fwd_im: Vec<f32>,
        inv_re: Vec<f32>,
        inv_im: Vec<f32>,
    }

    static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

    fn fft_plan() -> &'static FftPlan {
        FFT_PLAN.get_or_init(|| {
            let mut bit_rev = [0; N];
            let shift = u16::BITS - FFT_LOG2;
            for i in 0..N {
                bit_rev[i] = (i as u16).reverse_bits() >> shift;
            }
            let mut fwd_re = Vec::with_capacity(N - 1);
            let mut fwd_im = Vec::with_capacity(N - 1);
            let mut inv_re = Vec::with_capacity(N - 1);
            let mut inv_im = Vec::with_capacity(N - 1);
            for stage in 0..FFT_LOG2 {
                let half = 1usize << stage;
                let len = (half << 1) as f64;
                for k in 0..half {
                    let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                    let (sin, cos) = angle.sin_cos();
                    let (c, s) = (cos as f32, sin as f32);
                    fwd_re.push(c);
                    fwd_im.push(-s);
                    inv_re.push(c);
                    inv_im.push(s);
                }
            }
            FftPlan {
                bit_rev,
                fwd_re,
                fwd_im,
                inv_re,
                inv_im,
            }
        })
    }

    #[inline(always)]
    fn fft_butterfly_block(
        are: &mut [f32],
        aim: &mut [f32],
        bre: &mut [f32],
        bim: &mut [f32],
        wr: &[f32],
        wi: &[f32],
    ) {
        let len = are
            .len()
            .min(aim.len())
            .min(bre.len())
            .min(bim.len())
            .min(wr.len())
            .min(wi.len());
        let are = &mut are[..len];
        let aim = &mut aim[..len];
        let bre = &mut bre[..len];
        let bim = &mut bim[..len];
        let wr = &wr[..len];
        let wi = &wi[..len];
        for k in 0..len {
            let (ar, ai) = (are[k], aim[k]);
            let (br, bi) = (bre[k], bim[k]);
            let (cr, ci) = (wr[k], wi[k]);
            let tr = br * cr - bi * ci;
            let ti = br * ci + bi * cr;
            are[k] = ar + tr;
            aim[k] = ai + ti;
            bre[k] = ar - tr;
            bim[k] = ai - ti;
        }
    }

    /// In-place radix-2 DIT FFT over split real/imaginary arrays (unnormalized for
    /// both forward and inverse) so butterfly stages auto-vectorize cleanly.
    fn fft(re: &mut [f32; N], im: &mut [f32; N], inverse: bool, _kernels: DspKernels) {
        let plan = fft_plan();
        let (tw_re, tw_im) = if inverse {
            (plan.inv_re.as_slice(), plan.inv_im.as_slice())
        } else {
            (plan.fwd_re.as_slice(), plan.fwd_im.as_slice())
        };
        #[cfg(target_arch = "x86_64")]
        if _kernels.avx2_fma {
            // SAFETY: DspKernels::select checked both CPU features.
            return unsafe { simd::fft_stages(re, im, inverse, plan, tw_re, tw_im) };
        }
        for i in 0..N {
            let j = plan.bit_rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        // Stage 0 (half = 1): twiddle is (1.0, 0.0).
        for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
            let (ar, br) = (rc[0], rc[1]);
            let (ai, bi) = (ic[0], ic[1]);
            rc[0] = ar + br;
            rc[1] = ar - br;
            ic[0] = ai + bi;
            ic[1] = ai - bi;
        }
        // Stage 1 (half = 2): two butterflies per 4-element block.
        let (c0r, c0i, c1r, c1i) = (tw_re[1], tw_im[1], tw_re[2], tw_im[2]);
        for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
            let (t0r, t0i) = (rc[2] * c0r - ic[2] * c0i, rc[2] * c0i + ic[2] * c0r);
            let (t1r, t1i) = (rc[3] * c1r - ic[3] * c1i, rc[3] * c1i + ic[3] * c1r);
            let (a0r, a0i, a1r, a1i) = (rc[0], ic[0], rc[1], ic[1]);
            rc[0] = a0r + t0r;
            ic[0] = a0i + t0i;
            rc[2] = a0r - t0r;
            ic[2] = a0i - t0i;
            rc[1] = a1r + t1r;
            ic[1] = a1i + t1i;
            rc[3] = a1r - t1r;
            ic[3] = a1i - t1i;
        }
        for stage in 2..FFT_LOG2 {
            let half = 1usize << stage;
            let step = half << 1;
            let wr = &tw_re[(half - 1)..(half - 1 + half)];
            let wi = &tw_im[(half - 1)..(half - 1 + half)];
            for (rc, ic) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
                let (are, bre) = rc.split_at_mut(half);
                let (aim, bim) = ic.split_at_mut(half);
                fft_butterfly_block(are, aim, bre, bim, wr, wi);
            }
        }
    }

    #[derive(Clone, Copy)]
    struct DspKernels {
        #[cfg(target_arch = "x86_64")]
        avx2_fma: bool,
    }

    impl DspKernels {
        fn configured() -> Self {
            static KERNELS: OnceLock<DspKernels> = OnceLock::new();
            *KERNELS.get_or_init(|| Self::select(std::env::var("LARP_DSP_SIMD").ok().as_deref()))
        }

        fn select(_setting: Option<&str>) -> Self {
            Self {
                #[cfg(target_arch = "x86_64")]
                avx2_fma: _setting.map(str::trim) != Some("0")
                    && is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma"),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod simd {
        use super::*;
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn fft_stages(
            re: &mut [f32; N],
            im: &mut [f32; N],
            inverse: bool,
            plan: &FftPlan,
            tw_re: &[f32],
            tw_im: &[f32],
        ) {
            // Fold bit reversal into the first two radix-2 stages. In
            // bit-reversed groups of four the high bits are 00, 10, 01, 11.
            if inverse {
                let (xr, xi) = (*re, *im);
                for i in (0..N).step_by(4) {
                    let a = plan.bit_rev[i] as usize;
                    let b = a + BLOCK;
                    let c = a + BLOCK / 2;
                    let d = c + BLOCK;
                    let (r0, r1) = (xr[a] + xr[b], xr[a] - xr[b]);
                    let (i0, i1) = (xi[a] + xi[b], xi[a] - xi[b]);
                    let (r2, r3) = (xr[c] + xr[d], xr[c] - xr[d]);
                    let (i2, i3) = (xi[c] + xi[d], xi[c] - xi[d]);
                    re[i..i + 4].copy_from_slice(&[r0 + r2, r1 - i3, r0 - r2, r1 + i3]);
                    im[i..i + 4].copy_from_slice(&[i0 + i2, i1 + r3, i0 - i2, i1 - r3]);
                }
            } else {
                // Real, zero-padded forward input: each group is [a, 0, b, 0].
                let input: [f32; BLOCK] = re[..BLOCK].try_into().unwrap();
                for i in (0..N).step_by(4) {
                    let j = plan.bit_rev[i] as usize;
                    let (a, b) = (input[j], input[j + BLOCK / 2]);
                    re[i..i + 4].copy_from_slice(&[a + b, a, a - b, a]);
                    im[i..i + 4].copy_from_slice(&[0.0, -b, 0.0, b]);
                }
            }
            for (r, i) in re.chunks_exact_mut(8).zip(im.chunks_exact_mut(8)) {
                let (ar, br) = r.split_at_mut(4);
                let (ai, bi) = i.split_at_mut(4);
                fft_butterfly_block(ar, ai, br, bi, &tw_re[3..7], &tw_im[3..7]);
            }
            for stage in 3..FFT_LOG2 {
                let half = 1usize << stage;
                let wr = &tw_re[half - 1..2 * half - 1];
                let wi = &tw_im[half - 1..2 * half - 1];
                for start in (0..N).step_by(2 * half) {
                    for k in (0..half).step_by(8) {
                        let a = start + k;
                        let b = a + half;
                        // SAFETY: half is a multiple of eight, 2 * half divides N,
                        // and both checked twiddle slices have half entries.
                        unsafe {
                            let ar = _mm256_loadu_ps(re.as_ptr().add(a));
                            let ai = _mm256_loadu_ps(im.as_ptr().add(a));
                            let br = _mm256_loadu_ps(re.as_ptr().add(b));
                            let bi = _mm256_loadu_ps(im.as_ptr().add(b));
                            let cr = _mm256_loadu_ps(wr.as_ptr().add(k));
                            let ci = _mm256_loadu_ps(wi.as_ptr().add(k));
                            let tr = _mm256_fmsub_ps(br, cr, _mm256_mul_ps(bi, ci));
                            let ti = _mm256_fmadd_ps(br, ci, _mm256_mul_ps(bi, cr));
                            _mm256_storeu_ps(re.as_mut_ptr().add(a), _mm256_add_ps(ar, tr));
                            _mm256_storeu_ps(im.as_mut_ptr().add(a), _mm256_add_ps(ai, ti));
                            _mm256_storeu_ps(re.as_mut_ptr().add(b), _mm256_sub_ps(ar, tr));
                            _mm256_storeu_ps(im.as_mut_ptr().add(b), _mm256_sub_ps(ai, ti));
                        }
                    }
                }
            }
        }

        // Keep all 32 complex sums in eight YMM registers across the entire
        // lag list. Preserve the two fused operations per component per lag.
        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn accumulate<const SPARSE: bool>(c: &mut Convolver, head: usize, active_tiles: u32) {
            let parts = c.ring_live.len();
            assert!(c.active.iter().all(|&(r, p)| r < parts && p < parts));
            for t in 0..NUM_TILES {
                if !c.prepare_tile(head, t, active_tiles) {
                    continue;
                }
                let b = t * TILE_BINS;
                let range = t * parts..(t + 1) * parts;
                let ring = &c.ring[range.clone()];
                let ir = &c.ir[range];

                // SAFETY: both slabs have parts entries and the lag indices
                // were checked above. Each tile consists of two consecutive
                // 32-float planes. The four 8-float accesses per plane and
                // FFT output tile are aligned and in bounds (see layout checks).
                unsafe {
                    let mut ar0 = _mm256_setzero_ps();
                    let mut ai0 = _mm256_setzero_ps();
                    let mut ar1 = _mm256_setzero_ps();
                    let mut ai1 = _mm256_setzero_ps();
                    let mut ar2 = _mm256_setzero_ps();
                    let mut ai2 = _mm256_setzero_ps();
                    let mut ar3 = _mm256_setzero_ps();
                    let mut ai3 = _mm256_setzero_ps();

                    let r_const = ring.as_ptr();
                    let ir_ptr = ir.as_ptr();
                    for &(r, p) in &c.active {
                        if SPARSE && c.ir_tiles[p] & (1 << t) == 0 {
                            continue;
                        }
                        let rf = r_const.add(r).cast::<f32>();
                        let hf = ir_ptr.add(p).cast::<f32>();
                        macro_rules! tile_cmac {
                            ($ar:ident, $ai:ident, $o:expr) => {{
                                let xr = _mm256_load_ps(rf.add($o));
                                let xi = _mm256_load_ps(rf.add(TILE_BINS + $o));
                                let hr = _mm256_load_ps(hf.add($o));
                                let hi = _mm256_load_ps(hf.add(TILE_BINS + $o));
                                $ar = _mm256_fmadd_ps(xr, hr, $ar);
                                $ar = _mm256_fnmadd_ps(xi, hi, $ar);
                                $ai = _mm256_fmadd_ps(xr, hi, $ai);
                                $ai = _mm256_fmadd_ps(xi, hr, $ai);
                            }};
                        }
                        tile_cmac!(ar0, ai0, 0);
                        tile_cmac!(ar1, ai1, 8);
                        tile_cmac!(ar2, ai2, 16);
                        tile_cmac!(ar3, ai3, 24);
                    }

                    let r_dst = c.fft_re.0.as_mut_ptr().add(b);
                    let i_dst = c.fft_im.0.as_mut_ptr().add(b);
                    _mm256_store_ps(r_dst, ar0);
                    _mm256_store_ps(i_dst, ai0);
                    _mm256_store_ps(r_dst.add(8), ar1);
                    _mm256_store_ps(i_dst.add(8), ai1);
                    _mm256_store_ps(r_dst.add(16), ar2);
                    _mm256_store_ps(i_dst.add(16), ai2);
                    _mm256_store_ps(r_dst.add(24), ar3);
                    _mm256_store_ps(i_dst.add(24), ai3);
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn ramp(re: &[f32; N], output: &mut [f32], start: f32, step: f32) {
            let lanes = _mm256_setr_ps(0., 1., 2., 3., 4., 5., 6., 7.);
            for (i, dst) in output[..BLOCK]
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .enumerate()
            {
                let idx = _mm256_add_ps(lanes, _mm256_set1_ps((8 * i) as f32));
                let gain = _mm256_fmadd_ps(idx, _mm256_set1_ps(step), _mm256_set1_ps(start));
                // SAFETY: each eight-sample output maps into the upper half of re.
                unsafe {
                    let x = _mm256_loadu_ps(re.as_ptr().add(BLOCK + 8 * i));
                    let scaled = _mm256_mul_ps(x, _mm256_set1_ps(IFFT_SCALE));
                    _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_mul_ps(scaled, gain));
                }
            }
        }
    }

    const TILE_BINS: usize = 32;
    const NUM_TILES: usize = BLOCK / TILE_BINS;

    // Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
    // Both slabs are [frequency tile][partition]. The ring head moves
    // backwards so increasing lags stream forward in two runs, avoiding
    // the 4 KiB stride between spectrum planes. Keep liveness out of the
    // four-cacheline tile so consecutive partitions stay contiguous.
    #[repr(C, align(256))]
    #[derive(Clone, Copy)]
    struct FreqTile {
        re: [f32; TILE_BINS],
        im: [f32; TILE_BINS],
    }

    impl FreqTile {
        const ZERO: Self = Self {
            re: [0.0; TILE_BINS],
            im: [0.0; TILE_BINS],
        };

        #[inline(always)]
        fn capture(&mut self, re: &AlignedFftBuf, im: &AlignedFftBuf, b: usize) {
            self.re.copy_from_slice(&re.0[b..b + TILE_BINS]);
            self.im.copy_from_slice(&im.0[b..b + TILE_BINS]);
        }
    }

    #[repr(C, align(64))]
    struct AlignedFftBuf([f32; N]);

    const _: () = {
        assert!(BLOCK.is_multiple_of(TILE_BINS));
        assert!(NUM_TILES == u32::BITS as usize);
        assert!(TILE_BINS == 32);
        assert!(std::mem::offset_of!(FreqTile, re) == 0);
        assert!(std::mem::offset_of!(FreqTile, im) == TILE_BINS * std::mem::size_of::<f32>());
        assert!(std::mem::size_of::<FreqTile>() == 2 * TILE_BINS * std::mem::size_of::<f32>());
        assert!(std::mem::align_of::<FreqTile>() == 256);
        assert!(std::mem::align_of::<AlignedFftBuf>() == 64);
    };

    pub struct Convolver {
        ir: Box<[FreqTile]>,
        ring: Box<[FreqTile]>,
        // Bit t is set only for a nonempty 32-bin tile in this lag.
        ir_tiles: Box<[u32]>,
        all_tiles: u32,
        sparse: bool,
        ring_live: Box<[bool]>,
        live_blocks: usize,
        ring_head: usize,
        active: Vec<(usize, usize)>,
        kernels: DspKernels,
        fft_re: Box<AlignedFftBuf>,
        fft_im: Box<AlignedFftBuf>,
    }

    impl Convolver {
        /// From the title's impulse response, excluding its trailing marker.
        pub fn new(ir_slice: &[f32]) -> Option<Self> {
            let mut num_partitions = ir_slice.len() / N;
            if num_partitions > 0 && ir_slice[(num_partitions - 1) * N].to_bits() == MARKER {
                num_partitions -= 1;
            }
            if num_partitions == 0 {
                return None;
            }
            let total = NUM_TILES.checked_mul(num_partitions)?;
            let mut ir = vec![FreqTile::ZERO; total].into_boxed_slice();
            let mut ir_tiles = vec![0u32; num_partitions].into_boxed_slice();
            for (p, src) in ir_slice.chunks_exact(N).take(num_partitions).enumerate() {
                for (t, bins) in src.chunks_exact(2 * TILE_BINS).enumerate() {
                    if bins.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    ir_tiles[p] |= 1 << t;
                    let tile = &mut ir[t * num_partitions + p];
                    for (i, bin) in bins.chunks_exact(2).enumerate() {
                        tile.re[i] = bin[0];
                        tile.im[i] = bin[1];
                    }
                }
            }
            Some(Self {
                ir,
                ring: vec![FreqTile::ZERO; total].into_boxed_slice(),
                all_tiles: ir_tiles.iter().fold(0, |mask, &tiles| mask | tiles),
                sparse: ir_tiles.iter().any(|&mask| mask != 0 && mask != u32::MAX),
                ir_tiles,
                ring_live: vec![false; num_partitions].into_boxed_slice(),
                live_blocks: 0,
                ring_head: 0,
                active: Vec::with_capacity(num_partitions),
                kernels: DspKernels::configured(),
                fft_re: Box::new(AlignedFftBuf([0.0; N])),
                fft_im: Box::new(AlignedFftBuf([0.0; N])),
            })
        }

        // Capture live input even if only a future lag needs this tile.
        // An inactive tile must contribute exact zeros to the inverse FFT.
        #[inline]
        fn prepare_tile(&mut self, head: usize, t: usize, active_tiles: u32) -> bool {
            let b = t * TILE_BINS;
            let bit = 1 << t;
            if self.ring_live[head] && self.all_tiles & bit != 0 {
                self.ring[t * self.ring_live.len() + head].capture(&self.fft_re, &self.fft_im, b);
            }
            if active_tiles & bit != 0 {
                return true;
            }
            if active_tiles != 0 {
                self.fft_re.0[b..b + TILE_BINS].fill(0.0);
                self.fft_im.0[b..b + TILE_BINS].fill(0.0);
            }
            false
        }

        fn accumulate<const SPARSE: bool>(&mut self, head: usize, active_tiles: u32) {
            #[cfg(target_arch = "x86_64")]
            if self.kernels.avx2_fma {
                // SAFETY: DspKernels::select checked both CPU features.
                return unsafe { simd::accumulate::<SPARSE>(self, head, active_tiles) };
            }
            let parts = self.ring_live.len();
            for t in 0..NUM_TILES {
                if !self.prepare_tile(head, t, active_tiles) {
                    continue;
                }
                let b = t * TILE_BINS;
                let range = t * parts..(t + 1) * parts;
                let ring = &self.ring[range.clone()];
                let ir = &self.ir[range];
                let mut sum = FreqTile::ZERO;
                for &(r, p) in &self.active {
                    if SPARSE && self.ir_tiles[p] & (1 << t) == 0 {
                        continue;
                    }
                    let (x, h) = (&ring[r], &ir[p]);
                    for i in 0..TILE_BINS {
                        sum.re[i] += x.re[i] * h.re[i] - x.im[i] * h.im[i];
                        sum.im[i] += x.re[i] * h.im[i] + x.im[i] * h.re[i];
                    }
                }
                self.fft_re.0[b..b + TILE_BINS].copy_from_slice(&sum.re);
                self.fft_im.0[b..b + TILE_BINS].copy_from_slice(&sum.im);
            }
        }

        fn advance(&mut self) -> usize {
            let parts = self.ring_live.len();
            let head = self.ring_head;
            self.ring_head = if head == 0 { parts - 1 } else { head - 1 };
            self.active.clear();
            head
        }

        // An empty active list alone is insufficient: a later lag may
        // still need an old input even after multiple silent partitions.
        pub(super) fn skip_silence(&mut self, input: &[f32]) -> bool {
            if self.all_tiles == 0 || (self.live_blocks == 0 && silent(input)) {
                self.advance();
                return true;
            }
            false
        }

        pub fn process(&mut self, input: &[f32; BLOCK], gains: [f32; 2], output: &mut [f32]) {
            if self.skip_silence(input) {
                output[..BLOCK].fill(0.0);
                return;
            }
            let parts = self.ring_live.len();
            let head = self.advance();
            // A single NaN or infinity would contaminate every bin and stay
            // in the ring for the entire response (LarpCity #5132).
            let mut nonzero = false;
            for (dst, &sample) in self.fft_re.0[..BLOCK].iter_mut().zip(input) {
                *dst = if sample.is_finite() { sample } else { 0.0 };
                nonzero |= *dst != 0.0;
            }
            let was_live = self.ring_live[head];
            self.ring_live[head] = nonzero;
            self.live_blocks = self.live_blocks - usize::from(was_live) + usize::from(nonzero);
            if nonzero {
                self.fft_re.0[BLOCK..].fill(0.0);
                self.fft_im.0.fill(0.0);
                fft(&mut self.fft_re.0, &mut self.fft_im.0, false, self.kernels);
            } else if was_live {
                for slab in self.ring.chunks_exact_mut(parts) {
                    slab[head] = FreqTile::ZERO;
                }
            }

            // Even a silent block advances the ring. Older spectra may
            // still contribute a tail, including after silent IR partitions.
            let mut active_tiles = 0;
            for (p, r) in (head..parts).chain(0..head).enumerate() {
                if self.ir_tiles[p] != 0 && self.ring_live[r] {
                    active_tiles |= self.ir_tiles[p];
                    self.active.push((r, p));
                }
            }
            // Capture even when lag zero is dead: a later IR partition
            // may need this input after several silent blocks.
            if nonzero || active_tiles != 0 {
                // Choose once per block. Dense impulses keep the original
                // tight inner loop without a mask lookup for every lag.
                if self.sparse {
                    self.accumulate::<true>(head, active_tiles);
                } else {
                    self.accumulate::<false>(head, active_tiles);
                }
            }
            if active_tiles == 0 {
                output[..BLOCK].fill(0.0);
                return;
            }

            self.fft_re.0[BLOCK] = 0.0;
            self.fft_im.0[BLOCK] = 0.0;
            for b in 1..BLOCK {
                self.fft_re.0[N - b] = self.fft_re.0[b];
                self.fft_im.0[N - b] = -self.fft_im.0[b];
            }

            fft(&mut self.fft_re.0, &mut self.fft_im.0, true, self.kernels);

            let gain_start = gains[0];
            let gain_step = (gains[1] - gains[0]) / (BLOCK as f32);
            #[cfg(target_arch = "x86_64")]
            if self.kernels.avx2_fma {
                // SAFETY: DspKernels::select checked both CPU features.
                return unsafe { simd::ramp(&self.fft_re.0, output, gain_start, gain_step) };
            }
            for (i, (dst, &re)) in output[..BLOCK]
                .iter_mut()
                .zip(&self.fft_re.0[BLOCK..N])
                .enumerate()
            {
                let gain = gain_start + gain_step * (i as f32);
                *dst = re * IFFT_SCALE * gain;
            }
        }
    }

    fn silent(input: &[f32]) -> bool {
        input.iter().all(|&v| v == 0.0 || !v.is_finite())
    }

    #[cfg(test)]
    fn noise(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed as i32) as f32 / 2147483648.0
    }

    #[test]
    fn empty_response_and_idle_blocks_leave_fft_scratch_untouched() {
        let mut ir = vec![0.0; N * 3];
        for live in [false, true] {
            if live {
                ir[2 * N] = 0.25;
            }
            let mut c = Convolver::new(&ir).unwrap();
            let mut input = [if live { -0.0 } else { 1.0 }; BLOCK];
            input[7] = f32::NAN;
            let mut output = [1.0; BLOCK + 1];
            c.fft_re.0.fill(13.0);
            c.fft_im.0.fill(17.0);
            let capacity = c.active.capacity();
            for _ in 0..7 {
                c.process(&input, [1.0; 2], &mut output);
                assert!(output[..BLOCK].iter().all(|v| *v == 0.0));
                assert_eq!(output[BLOCK], 1.0);
                assert_eq!(c.active.capacity(), capacity);
            }
            assert_eq!(c.ring_head, 2);
            assert_eq!(c.live_blocks, 0);
            assert!(c.fft_re.0.iter().all(|v| *v == 13.0));
            assert!(c.fft_im.0.iter().all(|v| *v == 17.0));
        }
    }

    #[test]
    fn silent_partitions_preserve_delayed_tail_and_clear_reused_slots() {
        let mut ir = vec![-0.0; 5 * N];
        ir[0] = 0.5;
        ir[3 * N] = -0.25;
        ir[4 * N + 3] = f32::MIN_POSITIVE;
        for setting in [Some("0"), None] {
            let mut c = Convolver::new(&ir).unwrap();
            c.kernels = DspKernels::select(setting);
            let mut output = [17.0; BLOCK + 1];
            let mut silence = [-0.0; BLOCK];
            silence[..3].copy_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
            for i in 0..=5 {
                let input = if i == 0 { &[1.0; BLOCK] } else { &silence };
                c.process(input, [1.0; 2], &mut output);
                let expected = match i {
                    0 => 0.5,
                    3 => -0.25,
                    _ => 0.0,
                };
                assert!(output[..BLOCK].iter().all(|&v| (v - expected).abs() < 1e-5));
                assert_eq!(output[BLOCK], 17.0);
                if matches!(i, 0 | 3 | 4) {
                    assert_eq!(c.active, [(0, i)]);
                } else {
                    assert!(c.active.is_empty());
                    assert!(output[..BLOCK].iter().all(|&v| v == 0.0));
                }
            }
            for slab in c.ring.chunks_exact(c.ring_live.len()) {
                assert!(slab[0].re.iter().chain(&slab[0].im).all(|&v| v == 0.0));
            }
        }
    }

    #[test]
    fn tiled_reverb_matches_untiled_lag_order_bit_exact() {
        // Independent partition-major history, newest first. In particular,
        // do not derive the expected lags or tile offsets from the convolver.
        let mut seed = 23;
        for setting in [Some("0"), None] {
            let kernels = DspKernels::select(setting);
            #[cfg(target_arch = "x86_64")]
            let fused = kernels.avx2_fma;
            #[cfg(not(target_arch = "x86_64"))]
            let fused = false;
            for (parts, sparse) in [(1, false), (7, false), (33, false), (7, true), (33, true)] {
                let mut ir: Vec<_> = (0..parts * N).map(|_| noise(&mut seed) * 0.25).collect();
                if parts > 1 {
                    // The first block must be captured even with no live lag.
                    for part in ir.chunks_exact_mut(N).step_by(4) {
                        part.fill(-0.0);
                    }
                }
                if sparse {
                    // Vary empty tiles per lag. Include the top mask bit
                    // and frequency bands needed only by delayed lags.
                    for (p, part) in ir.chunks_exact_mut(N).enumerate() {
                        for (t, tile) in part.chunks_exact_mut(2 * TILE_BINS).enumerate() {
                            if (p + t) % 3 == 0 || t == 6 {
                                tile.fill(0.0);
                            }
                        }
                    }
                }
                ir.push(f32::from_bits(MARKER));
                ir.resize((parts + 1) * N + 3, 1.0);
                let mut c = Convolver::new(&ir).unwrap();
                assert_eq!(c.sparse, sparse);
                c.kernels = kernels;
                let mut history = std::collections::VecDeque::with_capacity(parts);
                for block in 0..2 * parts + 3 {
                    let mut input = [0.0; BLOCK];
                    let mut xr = [0.0; N];
                    let mut xi = [0.0; N];
                    let live = block % 5 != 3;
                    if live {
                        input.fill_with(|| noise(&mut seed));
                        xr[..BLOCK].copy_from_slice(&input);
                        fft(&mut xr, &mut xi, false, kernels);
                    }
                    if history.len() == parts {
                        history.pop_back();
                    }
                    history.push_front((xr, xi, live));
                    let mut re = [0.0; N];
                    let mut im = [0.0; N];
                    let mut any = false;
                    for ((xr, xi, live), h) in history.iter().zip(ir.chunks_exact(N)) {
                        if !live || h.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        any = true;
                        for b in 0..BLOCK {
                            let (hr, hi) = (h[2 * b], h[2 * b + 1]);
                            if fused {
                                re[b] = (-xi[b]).mul_add(hi, xr[b].mul_add(hr, re[b]));
                                im[b] = xi[b].mul_add(hr, xr[b].mul_add(hi, im[b]));
                            } else {
                                re[b] += xr[b] * hr - xi[b] * hi;
                                im[b] += xr[b] * hi + xi[b] * hr;
                            }
                        }
                    }
                    if any {
                        for b in 1..BLOCK {
                            re[N - b] = re[b];
                            im[N - b] = -im[b];
                        }
                        fft(&mut re, &mut im, true, kernels);
                    }
                    let mut output = [0.0; BLOCK];
                    c.process(&input, [1.0; 2], &mut output);
                    for (i, &sample) in output.iter().enumerate() {
                        let expected = re[BLOCK + i] * IFFT_SCALE;
                        assert_eq!(
                            sample.to_bits(),
                            expected.to_bits(),
                            "fma={fused}, parts={parts}, block={block}, sample={i}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_matches_scalar_reverb() {
        let fast = DspKernels::select(None);
        if !fast.avx2_fma {
            return;
        }
        let mut seed = 17;
        let mut max_error = 0.0f32;
        for count in [1, 2, 3, 4, 5, 7, 16, 64] {
            let mut ir: Vec<_> = (0..N * count).map(|_| noise(&mut seed) * 0.25).collect();
            for sparse in [false, true] {
                if sparse {
                    for part in ir.chunks_exact_mut(N).skip(1).step_by(3) {
                        part.fill(0.0);
                    }
                    ir[(count - 1) * N..].fill(0.0);
                }
                let mut reference = Convolver::new(&ir).unwrap();
                reference.kernels = DspKernels::select(Some("0"));
                assert!(!reference.kernels.avx2_fma);
                let mut candidate = Convolver::new(&ir).unwrap();
                candidate.kernels = fast;
                for i in 0..(3 * count + 5) {
                    let mut input = [0.0; BLOCK];
                    if i == 0 {
                        input[BLOCK - 1] = 1.0;
                    } else if i <= 2 * count && i % 7 != 0 {
                        input.fill_with(|| noise(&mut seed));
                    }
                    if i % 5 == 2 {
                        input[..3].copy_from_slice(&[f32::NAN, f32::NEG_INFINITY, f32::INFINITY]);
                    }
                    let gains = [noise(&mut seed), noise(&mut seed)];
                    let mut a = [0.0; BLOCK];
                    let mut b = [0.0; BLOCK];
                    reference.process(&input, gains, &mut a);
                    candidate.process(&input, gains, &mut b);
                    for (j, (x, y)) in a.into_iter().zip(b).enumerate() {
                        let err = (x - y).abs();
                        assert!(
                            err < 1e-5,
                            "{count} partitions, block {i}, sample {j}: {x} vs {y}"
                        );
                        max_error = max_error.max(err);
                    }
                }
            }
        }
        eprintln!("max absolute PCM error {max_error:e}");
    }

    #[test]
    fn convolution_keeps_partition_order_as_ring_wraps() {
        let weights = [0.5, 0.25, -0.125];
        let mut ir = vec![0.0; N * (weights.len() + 1)];
        for (i, &weight) in weights.iter().enumerate() {
            ir[i * N] = weight;
        }
        ir[weights.len() * N] = f32::from_bits(MARKER);
        for setting in [Some("0"), None] {
            let mut convolver = Convolver::new(&ir).unwrap();
            convolver.kernels = DspKernels::select(setting);
            let inputs = [1.0, 3.0, -2.0, 0.0, 5.0, -4.0, 0.5, 1.0];
            let mut output = [0.0; BLOCK];
            for (i, &value) in inputs.iter().enumerate() {
                convolver.process(&[value; BLOCK], [0.5, 1.0], &mut output);
                let expected: f32 = weights
                    .iter()
                    .zip(inputs[..=i].iter().rev())
                    .map(|(w, x)| w * x)
                    .sum();
                for (j, &sample) in output.iter().enumerate() {
                    let gain = 0.5 + 0.5 * j as f32 / BLOCK as f32;
                    assert!(
                        (sample - expected * gain).abs() < 1e-5,
                        "block {i}, sample {j}"
                    );
                }
            }
        }
    }
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP: connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected once.
    let active = *unsafe { &*dsp }.active.lock().unwrap_or_else(|e| e.into_inner());
    if active != 0 {
        tracing::warn!(active, "audio DSP: disconnected with streams still active; keeping connection alive for them");
        return S_OK;
    }
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let conv = if kind == CONVOLUTION && channels == 1 && frames == conv::BLOCK as u32 {
        let (ir, ir_floats) = (desc.ir, desc.ir_floats);
        // SAFETY: the title's impulse response, `ir_floats` floats, read
        // (copied) here at activation as the hardware takes it.
        let ir = (!ir.is_null() && ir_floats != 0)
            .then(|| unsafe { std::slice::from_raw_parts(ir, ir_floats as usize) });
        ir.and_then(conv::Convolver::new)
    } else {
        None
    };
    static IDS: AtomicU32 = AtomicU32::new(0);
    let async_mode = conv.is_some() && asynchronous();
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(UnsafeCell::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        })),
        id: IDS.fetch_add(1, Ordering::Relaxed),
        asynchronous: async_mode,
        blocks: Blocks::new(async_mode),
        conv: Mutex::new(conv),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(new.status.get().cast_const());
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // Wait for any in-flight worker block before freeing the stream.
    // SAFETY: made by `XDspActivate`, not yet deactivated.
    unsafe { &(*stream).blocks }.drain();
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Submits one block: mono 1024-frame convolution runs asynchronously on
/// high-priority DSP workers (`LARP_AUDIO_ASYNC`, default on) off the title's
/// mixer thread; other modes write silence and complete at once.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (s, command) = unsafe { (&*stream, &*command) };
    let status = s.status.get();
    // SAFETY: only the submitting thread writes `submitted`.
    let next = unsafe { std::ptr::read_volatile(&raw const (*status).submitted) }.wrapping_add(1);
    let mut silent = false;
    let input = if s.asynchronous {
        let copy = !command.output.is_null() && !command.input.is_null();
        let (input, first) = s.blocks.reserve(copy, next);
        input.map(|mut block| {
            // SAFETY: mono 1024-frame convolution input block.
            let raw = unsafe { std::slice::from_raw_parts(command.input, conv::BLOCK) };
            // No predecessor and no live history: avoid the worker queue,
            // input copy and FFT. Never block the mixer on a running FFT.
            silent = first && s.conv.try_lock().is_ok_and(|mut c| {
                c.as_mut().is_none_or(|c| c.skip_silence(raw))
            });
            if !silent {
                block.clear();
                block.extend_from_slice(raw);
            }
            block
        })
    } else {
        None
    };
    let job = Job {
        stream: s,
        input,
        title_input: command.input,
        gains: command.gains,
        output: command.output,
        ticket: next,
    };
    // SAFETY: the status block is read by title code on other threads.
    unsafe { std::ptr::write_volatile(&raw mut (*status).submitted, next) };
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    if silent {
        // SAFETY: both buffers were present and the input borrow has ended,
        // including when the title submitted an in-place convolution.
        unsafe { std::ptr::write_bytes(job.output, 0, conv::BLOCK) };
        finish(s, job.input, next, S_OK);
    } else if s.asynchronous {
        if let Err(job) = workers().send(s.id as usize, job) {
            run(job);
        }
    } else {
        run(job);
    }
    S_OK
}

fn run(job: Job) {
    let Job { stream, input, title_input, gains, output, ticket } = job;
    // SAFETY: stream outlives its blocks (deactivation drains `in_flight`).
    let s = unsafe { &*stream };
    let mut result = S_OK;
    if !output.is_null() {
        let mut conv = s.conv.lock().unwrap_or_else(|e| e.into_inner());
        let inline;
        let given: Option<&[f32; conv::BLOCK]> = match input.as_deref() {
            Some(copied) => copied.try_into().ok(),
            None if !title_input.is_null() && conv.is_some() => {
                // The title can convolve in place. Finish reading its input
                // before borrowing any of the same samples for output.
                // SAFETY: synchronous submission keeps the full input block live.
                inline = unsafe { title_input.cast::<[f32; conv::BLOCK]>().read_unaligned() };
                Some(&inline)
            }
            None => None,
        };
        match (conv.as_mut(), given) {
            (Some(c), Some(in_arr)) => {
                // SAFETY: output holds one block and input is a private copy.
                let out_slice = unsafe { std::slice::from_raw_parts_mut(output, conv::BLOCK) };
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    c.process(in_arr, gains, out_slice);
                }));
                if ran.is_err() {
                    tracing::error!("audio DSP: convolution panicked; outputting silence and disabling stream reverb");
                    out_slice.fill(0.0);
                    *conv = None;
                    result = E_FAIL;
                }
            }
            _ => {
                let samples = (s.frames * s.channels) as usize;
                // SAFETY: title's output buffer holds one block of the stream.
                unsafe { std::ptr::write_bytes(output, 0, samples) };
            }
        }
    }
    finish(s, input, ticket, result);
}

fn finish(s: &Stream, input: Option<Vec<f32>>, ticket: u32, result: HRESULT) {
    let status = s.status.get();
    // SAFETY: release fence ensures output samples are visible before `completed`.
    unsafe {
        std::ptr::write_volatile(&raw mut (*status).result, result);
        fence(Ordering::Release);
        std::ptr::write_volatile(&raw mut (*status).completed, ticket);
    }
    if s.asynchronous {
        s.blocks.complete(input);
    }
}

#[cfg(test)]
#[test]
fn idle_async_dsp_completes_in_place_without_copying_or_queuing() {
    let mut ir = [0.0; 4 * conv::BLOCK];
    ir[2 * conv::BLOCK] = 1.0;
    let mut stream = Stream {
        dsp: std::ptr::null_mut(),
        frames: conv::BLOCK as u32,
        channels: 1,
        status: Box::new(UnsafeCell::new(Status {
            submitted: 0, completed: 0, reserved: 0, result: E_FAIL,
        })),
        id: 0,
        asynchronous: true,
        blocks: Blocks::new(true),
        conv: Mutex::new(conv::Convolver::new(&ir)),
    };
    let mut samples = [-0.0; conv::BLOCK];
    let mut ticket = 0;
    for i in 1..=4 {
        samples[0] = f32::NAN;
        let buffer = samples.as_mut_ptr();
        let command = Command {
            gains: [1.0; 2], input: buffer, output: buffer, reserved: 0,
        };
        assert_eq!(XDspSubmitCommand(&mut stream, &command, &mut ticket), S_OK);
        stream.blocks.drain();
        let status = stream.status.get_mut();
        assert_eq!((ticket, status.submitted, status.completed, status.result), (i, i, i, S_OK));
        assert!(samples.iter().all(|v| v.to_bits() == 0));
        let state = stream.blocks.state.lock().unwrap();
        assert_eq!(state.spare.len(), MAX_IN_FLIGHT as usize);
        assert!(state.spare.iter().all(Vec::is_empty));
    }
}

#[cfg(test)]
#[test]
fn overlapping_dsp_submissions_reuse_both_preallocated_buffers() {
    let blocks = Blocks::new(true);
    let mut original = [0; 2];
    for i in 0..8 {
        let (a, first) = blocks.reserve(true, i * 2);
        let (b, next) = blocks.reserve(true, i * 2 + 1);
        assert!(first && !next);
        let (a, b) = (a.unwrap(), b.unwrap());
        assert!(a.capacity() >= conv::BLOCK && b.capacity() >= conv::BLOCK);
        let mut ptrs = [a.as_ptr() as usize, b.as_ptr() as usize];
        ptrs.sort_unstable();
        assert_ne!(ptrs[0], ptrs[1]);
        if i == 0 {
            original = ptrs;
        }
        assert_eq!(ptrs, original);
        blocks.complete(Some(a));
        blocks.complete(Some(b));
    }
}

#[cfg(test)]
#[test]
fn full_stream_parks_until_one_completion_and_drains_after_the_last() {
    use std::sync::{Arc, mpsc};
    use std::time::Instant;

    const TIMEOUT: Duration = Duration::from_secs(2);
    let blocks = Arc::new(Blocks::default());
    let wait_for_park = |expected| {
        let start = Instant::now();
        loop {
            let state = blocks.state.lock().unwrap();
            assert_eq!(state.in_flight, expected);
            if state.waiters == 1 {
                break;
            }
            drop(state);
            assert!(start.elapsed() < TIMEOUT, "waiter did not park");
            std::thread::yield_now();
        }
    };

    let mut first = blocks.reserve(true, 1).0.unwrap();
    first.push(0.25);
    assert_eq!(blocks.reserve(false, 2), (None, false));
    let (sent, received) = mpsc::channel();
    let producer = Arc::clone(&blocks);
    let submit = std::thread::spawn(move || sent.send(producer.reserve(true, 3).0).unwrap());
    wait_for_park(2);
    blocks.complete(Some(first));
    let third = received.recv_timeout(TIMEOUT).unwrap().unwrap();
    submit.join().unwrap();
    assert_eq!(third, [0.25]);
    assert_eq!(blocks.state.lock().unwrap().in_flight, 2);

    // A command without a copy still releases its slot. Teardown must wait
    // for the remaining command before the owner can reclaim the stream.
    blocks.complete(None);
    let (sent, received) = mpsc::channel();
    let owner = Arc::clone(&blocks);
    let deactivate = std::thread::spawn(move || {
        owner.drain();
        sent.send(()).unwrap();
    });
    wait_for_park(1);
    blocks.complete(Some(third));
    received.recv_timeout(TIMEOUT).unwrap();
    deactivate.join().unwrap();
    let state = blocks.state.lock().unwrap();
    assert_eq!((state.in_flight, state.waiters), (0, 0));
}

#[cfg(test)]
#[test]
fn in_place_convolution_silences_only_invalid_samples_across_blocks() {
    let mut dsp = Dsp {
        max_streams: 1,
        active: Mutex::new(0),
    };
    let mut ir = vec![0.0; 4 * conv::BLOCK];
    ir[0] = 0.75;
    ir[2 * conv::BLOCK] = -0.25;
    let mut reference = conv::Convolver::new(&ir).unwrap();
    let desc = StreamDesc {
        kind: CONVOLUTION,
        options: 0,
        frames: conv::BLOCK as u32,
        channels: 1,
        ir_floats: ir.len() as u32,
        ir: ir.as_ptr(),
    };
    let mut status = std::ptr::null();
    let mut stream = std::ptr::null_mut();
    assert_eq!(
        XDspActivate(&mut dsp, &desc, &mut status, &mut stream),
        S_OK
    );
    // Tests submit synchronously. Check the damaged block, its reverb tail
    // and the first block after the two-partition ring has wrapped.
    for block in 0..3 {
        let mut samples = [0.0; conv::BLOCK];
        if block == 0 {
            samples[23] = 1.0;
        }
        let gains = [0.5, 1.0];
        let mut expected = [0.0; conv::BLOCK];
        reference.process(&samples, gains, &mut expected);
        if block == 0 {
            samples[0] = f32::NAN;
            samples[99] = f32::INFINITY;
            samples[conv::BLOCK - 1] = f32::NEG_INFINITY;
        }
        let buffer = samples.as_mut_ptr();
        let command = Command {
            gains,
            input: buffer,
            output: buffer,
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        assert_eq!(ticket, block + 1);
        assert_eq!(samples, expected);
        assert_eq!(samples.iter().any(|&x| x != 0.0), block < 2);
    }
    assert_eq!(XDspDeactivate(stream), S_OK);
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}
