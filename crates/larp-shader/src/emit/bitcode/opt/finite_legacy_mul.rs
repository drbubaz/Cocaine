//! Finite-operand legacy multiplies (`LARP_FLM3`): drops or narrows the zero
//! guard of `v_mul_legacy_f32` / `v_mac_legacy_f32` / `v_mad_legacy_f32`
//! products (`select(a == 0 | b == 0, +0.0, a * b)`, as `Lower::legacy_mul`
//! emits it) when a forward finiteness fixpoint and a backward `-0.0`
//! insensitivity proof show the plain product gives bit-identical outputs,
//! and contracts such products into `dx.op.tertiary.f32(FMad)` under the
//! same gates Tequila's own `FMad` contraction has, plus overflow, `-0.0`
//! and sqrt/rsqrt/log domain gates.
//!
//! GPL-3.0-or-later adaptation of `larp-more-better` v0.6.1
//! (`crates/larp-shader/src/emit/bitcode/opt/finite_legacy_mul.rs`,
//! "W14-FINITE-LEGACY-MUL" with its `deccb2f` exponent-mask guard and hardened
//! f16 guards), ported onto Tequila's `bitcode::Module` IR.
//!
//! Differences from the reference, all toward keeping more guards:
//! - Data the program reads (inputs, constant buffers, buffers, textures,
//!   LDS, system values) is never assumed finite: a NaN or infinity stored by
//!   the title must give the console's `0 * inf = 0`.
//! - Tequila records no legacy-product sites, so a guard is recognised by its
//!   shape alone; the proof covers whatever produced the shape.
//! - `saturate(-0.0)` is not assumed to be `+0.0`, a `-0.0`-flip through a
//!   multiply needs the other factor finite (no NaN sign games), and the
//!   fixpoints give up (all non-finite) instead of returning half-settled
//!   facts when their budget runs out.
//! - Contraction keeps Tequila's `fast_fp && allow_fmad_contract` switch and
//!   never touches the strict cone of `SV_Position` / `SV_Depth` /
//!   class checks ([`Module::strict_fp_insts`]).

use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, for_each_operand, pred, resolve};

/// Exponent bits of an IEEE-754 `f32` (`bits 30..23`).
const F32_EXP_MASK: u64 = 0x7F80_0000;
/// Exponent bits of an IEEE-754 `f16` in the low 16 bits (`bits 14..10`).
const F16_EXP_MASK: u64 = 0x7C00;

/// Monotone power-of-two exponent upper bound lattice (`-127..=127`, `128` = unbounded).
const EXP_BOT: i16 = -128;
const EXP_MIN: i16 = -127;
const EXP_MAX_FINITE: i16 = 127;
const EXP_UNBOUNDED: i16 = 128;

/// The least `e` with `|k| <= 2^e` (`128` if non-finite or `> 2^127`).
fn exact_pow2_ceil_i16(k: f32) -> i16 {
    if !k.is_finite() {
        return EXP_UNBOUNDED;
    }
    let abs_bits = k.to_bits() & 0x7FFF_FFFF;
    if abs_bits == 0 {
        return EXP_MIN;
    }
    let exp = ((abs_bits >> 23) as i32) - 127;
    if exp < -126 {
        return -126;
    }
    let mant = abs_bits & 0x007F_FFFF;
    let ce = exp + i32::from(mant != 0);
    if ce > i32::from(EXP_MAX_FINITE) {
        EXP_UNBOUNDED
    } else {
        ce as i16
    }
}

/// The greatest `e` with `|k| >= 2^e`, for a normal `k`.
fn exact_pow2_floor(k: f32) -> i32 {
    let abs_bits = k.to_bits() & 0x7FFF_FFFF;
    ((abs_bits >> 23) as i32) - 127
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FiniteState {
    /// The value may be `NaN` or `±Inf` as an `f32` (`(bits & 0x7F80_0000) == 0x7F80_0000`).
    nf_f32: bool,
    /// The low 16 bits may be `NaN` or `±Inf` as an `f16` (`(bits & 0x7C00) == 0x7C00`).
    nf_f16: bool,
}

impl FiniteState {
    const BOTH_FINITE: Self = Self {
        nf_f32: false,
        nf_f16: false,
    };
    const BOTH_BAD: Self = Self {
        nf_f32: true,
        nf_f16: true,
    };
    const F32_ONLY: Self = Self {
        nf_f32: false,
        nf_f16: true,
    };
}

/// The guard of a legacy product, by which factor(s) its compare tests.
enum GuardKind {
    /// `a == 0 | b == 0`: the compares of `a` and of `b`.
    Both(V, V),
    SingleA,
    SingleB,
}

/// What the finiteness, sign and `-0.0` analyses found for one module.
struct Facts {
    st: Vec<FiniteState>,
    exp_hi: Vec<i16>,
    no_nz: Vec<bool>,
    nonneg: Vec<bool>,
    nz_insens: Vec<bool>,
}

impl Module {
    /// The f32 bits of a constant (through bitcasts; `i32` constants too).
    fn flm_float_bits_k(&self, v: V) -> Option<u32> {
        let mut cur = v;
        for _ in 0..4 {
            match cur {
                V::Const(i) => {
                    let (cty, cval) = self.consts.get(i as usize)?;
                    return match (self.types.get(cty.0 as usize), cval) {
                        (Some(TypeDef::Float), Const::Float(bits)) => Some(*bits),
                        (Some(TypeDef::Int(32)), Const::Int(bits)) => Some(*bits as u32),
                        _ => None,
                    };
                }
                V::Inst(i) => match self.insts.get(i as usize)?.op {
                    Op::Cast(Cast::Bitcast, inner) => cur = inner,
                    _ => return None,
                },
                _ => return None,
            }
        }
        None
    }

    fn flm_float_k(&self, v: V) -> Option<f32> {
        self.flm_float_bits_k(v).map(f32::from_bits)
    }

    fn flm_const_finite_f32(&self, v: V) -> bool {
        if let Some(bits) = self.flm_float_bits_k(v) {
            return (bits as u64 & F32_EXP_MASK) != F32_EXP_MASK;
        }
        self.int_k(v).is_some_and(|(bits, x)| {
            bits < 32 || (bits == 32 && (x & F32_EXP_MASK) != F32_EXP_MASK)
        })
    }

    fn flm_const_finite_f16(&self, v: V) -> bool {
        if let Some((_, x)) = self.int_k(v) {
            return (x & F16_EXP_MASK) != F16_EXP_MASK;
        }
        if let Some(bits) = self.flm_float_bits_k(v) {
            return (bits as u64 & F16_EXP_MASK) != F16_EXP_MASK;
        }
        false
    }

    fn flm_finite_f32(&self, v: V, st: &[FiniteState]) -> bool {
        match v {
            V::Inst(i) => st.get(i as usize).is_some_and(|s| !s.nf_f32),
            V::Const(_) => self.flm_const_finite_f32(v),
            _ => false,
        }
    }

    fn flm_finite_f16(&self, v: V, st: &[FiniteState]) -> bool {
        match v {
            V::Inst(i) => st.get(i as usize).is_some_and(|s| !s.nf_f16),
            V::Const(_) => self.flm_const_finite_f16(v),
            _ => false,
        }
    }

    fn flm_strip(&self, mut v: V) -> V {
        while let V::Inst(i) = v {
            match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => v = x,
                _ => break,
            }
        }
        v
    }

    /// A lower bound of `v` (a number at least this, flushed as SM 6.x FTZ
    /// flushes it); `None` when unknown.
    fn flm_floor(&self, v: V, st: &[FiniteState]) -> Option<f32> {
        self.flm_floor_in(v, st, 12)
    }

    fn flm_floor_in(&self, v: V, st: &[FiniteState], depth: u32) -> Option<f32> {
        let ftz = |x: f32| if x.abs() < f32::MIN_POSITIVE { 0.0 } else { x };
        if let Some(k) = self.flm_float_k(v) {
            return k.is_finite().then(|| ftz(k));
        }
        let depth = depth.checked_sub(1)?;
        let V::Inst(i) = v else { return None };
        let fin = |x: V| self.flm_finite_f32(x, st);
        let float = self.flm_is_f32(self.insts[i as usize].ty);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) => self.flm_floor_in(*x, st, depth),
            Op::Bin(Bin::Mul | Bin::ExactMul, a, b)
                if float && self.flm_strip(*a) == self.flm_strip(*b) =>
            {
                fin(*a).then_some(0.0)
            }
            Op::Bin(Bin::Add | Bin::ExactAdd, a, b) if float => {
                let fa = ftz(self.flm_floor_in(*a, st, depth)?);
                let fb = ftz(self.flm_floor_in(*b, st, depth)?);
                let sum = ftz(fa + fb);
                sum.is_finite().then_some(sum)
            }
            Op::Call(..) => {
                let (code, args) = self.flm_dx(i)?;
                match (code, args) {
                    (35, [a, b]) => {
                        let (k, x) = match (self.flm_float_k(*a), self.flm_float_k(*b)) {
                            (Some(k), _) => (k, *b),
                            (_, Some(k)) => (k, *a),
                            _ => return None,
                        };
                        (k.is_finite() && fin(x)).then(|| ftz(k))
                    }
                    (6 | 7, [x]) => fin(*x).then_some(0.0),
                    (46, [a, b, c]) if self.flm_strip(*a) == self.flm_strip(*b) => {
                        let fc = ftz(self.flm_floor_in(*c, st, depth)?);
                        (fin(*a) && fc >= 0.0).then_some(fc)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn exp_hi_of_val(&self, v: V, exp_hi: &[i16]) -> i16 {
        if let Some(k) = self.flm_float_k(v) {
            return exact_pow2_ceil_i16(k);
        }
        match v {
            V::Inst(i) => exp_hi.get(i as usize).copied().unwrap_or(EXP_UNBOUNDED),
            _ => EXP_UNBOUNDED,
        }
    }

    fn eval_exp_hi_inst(&self, i: usize, exp_hi: &[i16], st: &[FiniteState]) -> i16 {
        let is_float = self.flm_is_f32(self.insts[i].ty);
        let get = |v: V| self.exp_hi_of_val(v, exp_hi);
        let join = |a: i16, b: i16| -> i16 {
            if a == EXP_UNBOUNDED || b == EXP_UNBOUNDED {
                EXP_UNBOUNDED
            } else {
                a.max(b)
            }
        };
        let clamp_e = |e: i32| -> i16 {
            if e > i32::from(EXP_MAX_FINITE) {
                EXP_UNBOUNDED
            } else if e < i32::from(EXP_MIN) {
                EXP_MIN
            } else {
                e as i16
            }
        };
        match &self.insts[i].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, src) => self
                .int_bits(self.type_of(*src))
                .map_or(EXP_UNBOUNDED, |b| (b.min(127) as i16).min(EXP_MAX_FINITE)),
            Op::Cast(Cast::Bitcast, x) => {
                if self.flm_is_f32(self.type_of(*x)) || is_float {
                    get(*x)
                } else {
                    EXP_UNBOUNDED
                }
            }
            Op::Select(_, a, b) => join(get(*a), get(*b)),
            Op::Phi(inc) => {
                if inc.is_empty() {
                    return EXP_UNBOUNDED;
                }
                let mut best = EXP_BOT;
                for &(x, _) in inc {
                    let ex = get(x);
                    if ex == EXP_BOT {
                        continue;
                    }
                    if ex == EXP_UNBOUNDED {
                        return EXP_UNBOUNDED;
                    }
                    best = best.max(ex);
                }
                best
            }
            Op::Bin(Bin::Add | Bin::ExactAdd | Bin::Sub, a, b) if is_float => {
                let (ea, eb) = (get(*a), get(*b));
                if ea == EXP_BOT || eb == EXP_BOT {
                    return EXP_BOT;
                }
                if ea == EXP_UNBOUNDED || eb == EXP_UNBOUNDED {
                    return EXP_UNBOUNDED;
                }
                clamp_e(i32::from(ea.max(eb)) + 1)
            }
            Op::Bin(Bin::Mul | Bin::ExactMul, a, b) if is_float => {
                let (ea, eb) = (get(*a), get(*b));
                if ea == EXP_BOT || eb == EXP_BOT {
                    return EXP_BOT;
                }
                if ea == EXP_UNBOUNDED || eb == EXP_UNBOUNDED {
                    return EXP_UNBOUNDED;
                }
                clamp_e(i32::from(ea) + i32::from(eb))
            }
            Op::Bin(Bin::SDiv, a, b) if is_float => {
                let ea = get(*a);
                if ea == EXP_BOT {
                    return EXP_BOT;
                }
                if ea == EXP_UNBOUNDED {
                    return EXP_UNBOUNDED;
                }
                let eb = if let Some(k) = self.flm_float_k(*b) {
                    if k.is_finite() && k.abs() >= f32::MIN_POSITIVE {
                        exact_pow2_floor(k)
                    } else {
                        return EXP_UNBOUNDED;
                    }
                } else if let Some(fl) = self.flm_floor(*b, st)
                    && fl >= f32::MIN_POSITIVE
                {
                    exact_pow2_floor(fl)
                } else {
                    return EXP_UNBOUNDED;
                };
                clamp_e(i32::from(ea) - eb)
            }
            Op::Call(..) => {
                let Some((code, args)) = self.flm_dx(i as u32) else {
                    return EXP_UNBOUNDED;
                };
                match (code, args) {
                    // Saturate: [0, 1].
                    (7, [_]) => 0,
                    // FAbs, lane reads.
                    (6, [x]) | (117 | 118 | 122 | 123, [x, ..]) => get(*x),
                    // Cos, Sin, Frc: [-1, 1] of a number.
                    (12 | 13 | 22, [x]) => {
                        let ex = get(*x);
                        if ex == EXP_BOT {
                            EXP_BOT
                        } else if ex < EXP_UNBOUNDED || self.flm_finite_f32(*x, st) {
                            0
                        } else {
                            EXP_UNBOUNDED
                        }
                    }
                    (24, [x]) => {
                        if !self.flm_finite_f32(*x, st)
                            || !self.flm_floor(*x, st).is_some_and(|f| f >= 0.0)
                        {
                            EXP_UNBOUNDED
                        } else {
                            let ex = get(*x);
                            if ex == EXP_BOT {
                                EXP_BOT
                            } else if ex < EXP_UNBOUNDED {
                                ((i32::from(ex) + 1) >> 1).max(0) as i16
                            } else {
                                64
                            }
                        }
                    }
                    (23, [x]) => {
                        if self.flm_finite_f32(*x, st)
                            && self
                                .flm_floor(*x, st)
                                .is_some_and(|f| f >= f32::MIN_POSITIVE)
                        {
                            7
                        } else {
                            EXP_UNBOUNDED
                        }
                    }
                    (25, [x]) => {
                        if self.flm_finite_f32(*x, st)
                            && self
                                .flm_floor(*x, st)
                                .is_some_and(|f| f >= f32::MIN_POSITIVE)
                        {
                            63
                        } else {
                            EXP_UNBOUNDED
                        }
                    }
                    // LegacyF16ToF32 of finite half bits: |x| <= 65504 < 2^16.
                    (131, [x]) => {
                        if self.flm_finite_f16(*x, st) {
                            16
                        } else {
                            EXP_UNBOUNDED
                        }
                    }
                    (26..=29, [x]) => {
                        let ex = get(*x);
                        if ex == EXP_BOT {
                            EXP_BOT
                        } else if ex == EXP_UNBOUNDED {
                            EXP_UNBOUNDED
                        } else {
                            ex.max(0)
                        }
                    }
                    (35 | 36, [a, b]) => {
                        let (ea, eb) = (get(*a), get(*b));
                        if ea < EXP_UNBOUNDED && eb < EXP_UNBOUNDED {
                            join(ea, eb)
                        } else {
                            // A clamp: `FMin(FMax(x, lo), hi)` or `FMax(FMin(x, hi), lo)`.
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.flm_float_k(*b).is_some() {
                                (*a, *b)
                            } else {
                                (*b, *a)
                            };
                            let Some(kf) = self.flm_float_k(k) else {
                                return EXP_UNBOUNDED;
                            };
                            let kb = exact_pow2_ceil_i16(kf);
                            if kb == EXP_UNBOUNDED {
                                return EXP_UNBOUNDED;
                            }
                            let V::Inst(j) = inner else {
                                return EXP_UNBOUNDED;
                            };
                            let Some((icode, iargs)) = self.flm_dx(j) else {
                                return EXP_UNBOUNDED;
                            };
                            if icode != other {
                                return EXP_UNBOUNDED;
                            }
                            let Some(lf) = iargs.iter().find_map(|x| self.flm_float_k(*x)) else {
                                return EXP_UNBOUNDED;
                            };
                            let lb = exact_pow2_ceil_i16(lf);
                            join(kb, lb)
                        }
                    }
                    (46, [a, b, c]) => {
                        let (ea, eb, ec) = (get(*a), get(*b), get(*c));
                        if ea == EXP_BOT || eb == EXP_BOT || ec == EXP_BOT {
                            EXP_BOT
                        } else if ea == EXP_UNBOUNDED || eb == EXP_UNBOUNDED || ec == EXP_UNBOUNDED
                        {
                            EXP_UNBOUNDED
                        } else {
                            let prod = i32::from(ea) + i32::from(eb);
                            clamp_e(prod.max(i32::from(ec)) + 1)
                        }
                    }
                    // Dot2 / Dot3 / Dot4.
                    (54..=56, dot) if !dot.is_empty() && dot.len() % 2 == 0 => {
                        let half = dot.len() / 2;
                        let mut max_prod = i32::from(EXP_MIN);
                        for k in 0..half {
                            let (ea, eb) = (get(dot[k]), get(dot[k + half]));
                            if ea == EXP_BOT || eb == EXP_BOT {
                                return EXP_BOT;
                            }
                            if ea == EXP_UNBOUNDED || eb == EXP_UNBOUNDED {
                                return EXP_UNBOUNDED;
                            }
                            max_prod = max_prod.max(i32::from(ea) + i32::from(eb));
                        }
                        clamp_e(max_prod + 2)
                    }
                    _ => EXP_UNBOUNDED,
                }
            }
            _ => EXP_UNBOUNDED,
        }
    }

    /// Monotone exponent upper-bound fixpoint over the reached blocks, a join
    /// widened to unbounded after it grew twice. `None` when it did not settle.
    fn compute_exp_hi(&self, st: &[FiniteState], order: &[usize]) -> Option<Vec<i16>> {
        let n = self.insts.len();
        let mut exp_hi = vec![EXP_BOT; n];
        let mut phi_bumps = vec![0u8; n];
        let num_phis: usize = order.iter().map(|&b| self.blocks[b].phis.len()).sum();
        // Each join grows at most three times (bottom, finite, finite, unbounded).
        let max_iters = num_phis.saturating_mul(4).saturating_add(32).max(64);
        let mut converged = false;
        for _ in 0..max_iters {
            let mut changed = false;
            for &b in order {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    let idx = i as usize;
                    let cur = exp_hi[idx];
                    if cur == EXP_UNBOUNDED {
                        continue;
                    }
                    let mut next = self.eval_exp_hi_inst(idx, &exp_hi, st);
                    if next > cur {
                        if matches!(self.insts[idx].op, Op::Phi(_)) && cur != EXP_BOT {
                            phi_bumps[idx] = phi_bumps[idx].saturating_add(1);
                            if phi_bumps[idx] > 2 {
                                next = EXP_UNBOUNDED;
                            }
                        }
                        exp_hi[idx] = next;
                        changed = true;
                    }
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            return None;
        }
        // Whatever was never reached or never grounded is unbounded.
        for e in &mut exp_hi {
            if *e == EXP_BOT {
                *e = EXP_UNBOUNDED;
            }
        }
        Some(exp_hi)
    }

    /// May instruction `i` be a non-finite f32 (or carry non-finite f16 low
    /// bits), given `st` for its operands and `exp_hi` for overflow.
    fn flm_eval_nonfinite(&self, i: usize, st: &[FiniteState], exp_hi: &[i16]) -> FiniteState {
        let inst = &self.insts[i];
        let is_float = self.flm_is_f32(inst.ty);
        let bad32 = |x: V| !self.flm_finite_f32(x, st);
        let bad16 = |x: V| !self.flm_finite_f16(x, st);
        let get_e = |v: V| self.exp_hi_of_val(v, exp_hi);
        let self_e = exp_hi.get(i).copied().unwrap_or(EXP_UNBOUNDED);
        match &inst.op {
            Op::Cast(Cast::Bitcast, x) => FiniteState {
                nf_f32: bad32(*x),
                nf_f16: bad16(*x),
            },
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => FiniteState::F32_ONLY,
            Op::Cast(Cast::SExt, x) => {
                // A negative i16 sign-extends into an all-ones f32 exponent.
                let src_bits = self.int_bits(self.type_of(*x)).unwrap_or(0);
                FiniteState {
                    nf_f32: true,
                    nf_f16: if src_bits >= 16 { bad16(*x) } else { true },
                }
            }
            Op::Cast(Cast::ZExt, x) => {
                let src_bits = self.int_bits(self.type_of(*x)).unwrap_or(0);
                FiniteState {
                    nf_f32: src_bits > 16 || src_bits == 0,
                    nf_f16: if src_bits == 0 {
                        true
                    } else if src_bits <= 10 {
                        false
                    } else if src_bits >= 16 {
                        bad16(*x)
                    } else {
                        true
                    },
                }
            }
            Op::Cast(Cast::Trunc, x) => {
                let dst_bits = self.int_bits(inst.ty).unwrap_or(0);
                FiniteState {
                    nf_f32: true,
                    nf_f16: if dst_bits >= 16 { bad16(*x) } else { true },
                }
            }
            Op::Cast(..) => FiniteState::BOTH_BAD,
            Op::Bin(Bin::SDiv, a, b) if is_float => {
                // |a / b| <= |a| when |b| >= 1; otherwise the quotient's bound must hold.
                let div_ge_one = self
                    .flm_float_k(*b)
                    .is_some_and(|k| k.is_finite() && k.abs() >= 1.0)
                    || self.flm_floor(*b, st).is_some_and(|f| f >= 1.0);
                let div_nonzero = div_ge_one
                    || self
                        .flm_float_k(*b)
                        .is_some_and(|k| k.is_finite() && k.abs() >= f32::MIN_POSITIVE)
                    || self
                        .flm_floor(*b, st)
                        .is_some_and(|f| f >= f32::MIN_POSITIVE);
                let no_overflow = div_ge_one || (div_nonzero && self_e <= EXP_MAX_FINITE);
                FiniteState {
                    nf_f32: bad32(*a) || bad32(*b) || !no_overflow,
                    nf_f16: true,
                }
            }
            Op::Bin(Bin::Add | Bin::ExactAdd | Bin::Sub, a, b) if is_float => FiniteState {
                nf_f32: bad32(*a) || bad32(*b) || self_e > EXP_MAX_FINITE,
                nf_f16: true,
            },
            Op::Bin(Bin::Mul | Bin::ExactMul, a, b) if is_float => {
                // A factor of magnitude <= 1 cannot make a finite product overflow.
                let no_overflow = self_e <= EXP_MAX_FINITE || get_e(*a) <= 0 || get_e(*b) <= 0;
                FiniteState {
                    nf_f32: bad32(*a) || bad32(*b) || !no_overflow,
                    nf_f16: true,
                }
            }
            Op::Bin(..) if is_float => FiniteState::BOTH_BAD,
            // `deccb2f`: a constant mask clearing an exponent bit makes the
            // value finite in that format whatever the other operand is.
            Op::Bin(Bin::And, a, b) => {
                let ka = self.int_k(*a);
                let kb = self.int_k(*b);
                let nf_f32 = match (ka, kb) {
                    (_, Some((32, k))) if (k & F32_EXP_MASK) != F32_EXP_MASK => false,
                    (Some((32, k)), _) if (k & F32_EXP_MASK) != F32_EXP_MASK => false,
                    (_, Some(_)) => bad32(*a),
                    (Some(_), _) => bad32(*b),
                    _ => bad32(*a) && bad32(*b),
                };
                let nf_f16 = match (ka, kb) {
                    (_, Some((_, k))) if (k & F16_EXP_MASK) != F16_EXP_MASK => false,
                    (Some((_, k)), _) if (k & F16_EXP_MASK) != F16_EXP_MASK => false,
                    (_, Some(_)) => bad16(*a),
                    (Some(_), _) => bad16(*b),
                    _ => bad16(*a) && bad16(*b),
                };
                FiniteState { nf_f32, nf_f16 }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                let ka = self.int_k(*a);
                let kb = self.int_k(*b);
                let nf_f32 = match (ka, kb) {
                    (_, Some((_, k))) if (k & F32_EXP_MASK) == 0 => bad32(*a),
                    (Some((_, k)), _) if (k & F32_EXP_MASK) == 0 => bad32(*b),
                    _ => true,
                };
                let nf_f16 = match (ka, kb) {
                    (_, Some((_, k))) if (k & F16_EXP_MASK) == 0 => bad16(*a),
                    (Some((_, k)), _) if (k & F16_EXP_MASK) == 0 => bad16(*b),
                    _ => true,
                };
                FiniteState { nf_f32, nf_f16 }
            }
            Op::Bin(..) => FiniteState::BOTH_BAD,
            Op::Select(_, a, b) => FiniteState {
                nf_f32: bad32(*a) || bad32(*b),
                nf_f16: bad16(*a) || bad16(*b),
            },
            Op::Phi(inc) => FiniteState {
                nf_f32: inc.is_empty() || inc.iter().any(|&(x, _)| bad32(x)),
                nf_f16: inc.is_empty() || inc.iter().any(|&(x, _)| bad16(x)),
            },
            Op::Call(..) => {
                let Some((code, args)) = self.flm_dx(i as u32) else {
                    return FiniteState::BOTH_BAD;
                };
                match (code, args) {
                    // A lane's value read by another lane: finite as every lane's is.
                    (117 | 118 | 122 | 123, [x, ..]) => FiniteState {
                        nf_f32: bad32(*x),
                        nf_f16: bad16(*x),
                    },
                    // Saturate: [0, 1] whatever its operand.
                    (7, [_]) => FiniteState::F32_ONLY,
                    (35 | 36, [a, b]) => FiniteState {
                        nf_f32: self_e > EXP_MAX_FINITE && (bad32(*a) || bad32(*b)),
                        nf_f16: true,
                    },
                    // Abs, frac, roundings, cos, sin of a number are numbers.
                    (6 | 22 | 26..=29 | 12 | 13, [x]) => FiniteState {
                        nf_f32: bad32(*x),
                        nf_f16: true,
                    },
                    (46, [a, b, c]) => FiniteState {
                        nf_f32: bad32(*a) || bad32(*b) || bad32(*c) || self_e > EXP_MAX_FINITE,
                        nf_f16: true,
                    },
                    // exp2(x) for |x| <= 64 is at most 2^64.
                    (21, [x]) => FiniteState {
                        nf_f32: bad32(*x) || get_e(*x) > 6,
                        nf_f16: true,
                    },
                    (24, [x]) => FiniteState {
                        nf_f32: bad32(*x) || !self.flm_floor(*x, st).is_some_and(|f| f >= 0.0),
                        nf_f16: true,
                    },
                    (23 | 25, [x]) => FiniteState {
                        nf_f32: bad32(*x)
                            || !self
                                .flm_floor(*x, st)
                                .is_some_and(|f| f >= f32::MIN_POSITIVE),
                        nf_f16: true,
                    },
                    // LegacyF32ToF16: a finite half only for |x| <= 2^15 (< 65504).
                    (130, [x]) => FiniteState {
                        nf_f32: true,
                        nf_f16: bad32(*x) || get_e(*x) > 15,
                    },
                    // LegacyF16ToF32: finite exactly when the half is.
                    (131, [x]) => FiniteState {
                        nf_f32: bad16(*x),
                        nf_f16: true,
                    },
                    // Inputs, buffers, textures, constant buffers, system values,
                    // wave sums and scans: anything at all.
                    _ => FiniteState::BOTH_BAD,
                }
            }
            // Extracted reads, LDS loads, atomics: anything at all.
            _ => FiniteState::BOTH_BAD,
        }
    }

    /// The finiteness fixpoint together with the exponent bounds it rests on,
    /// over the reached blocks. Every value is non-finite and unbounded if the
    /// two did not settle together.
    fn compute_nonfinite_and_exp_hi(&self) -> (Vec<FiniteState>, Vec<i16>) {
        let n = self.insts.len();
        let all_bad = || (vec![FiniteState::BOTH_BAD; n], vec![EXP_UNBOUNDED; n]);
        if self.blocks.is_empty() {
            return all_bad();
        }
        let order = self.dominator_tree().order;
        let mut reached_inst = vec![false; n];
        for &b in &order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                reached_inst[i as usize] = true;
            }
        }
        // Values outside the reached blocks are never proven anything.
        let mut st: Vec<FiniteState> = reached_inst
            .iter()
            .map(|&r| {
                if r {
                    FiniteState::BOTH_FINITE
                } else {
                    FiniteState::BOTH_BAD
                }
            })
            .collect();
        let Some(mut exp_hi) = self.compute_exp_hi(&st, &order) else {
            return all_bad();
        };
        for _ in 0..16 {
            let mut st_changed = false;
            for _ in 0..(n + 8) {
                let mut inner = false;
                for &b in &order {
                    for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                        let i = i as usize;
                        let next = self.flm_eval_nonfinite(i, &st, &exp_hi);
                        if (!st[i].nf_f32 && next.nf_f32) || (!st[i].nf_f16 && next.nf_f16) {
                            st[i].nf_f32 |= next.nf_f32;
                            st[i].nf_f16 |= next.nf_f16;
                            inner = true;
                            st_changed = true;
                        }
                    }
                }
                if !inner {
                    break;
                }
            }
            let Some(next_exp) = self.compute_exp_hi(&st, &order) else {
                return all_bad();
            };
            let mut exp_grew = false;
            for (e, &x) in exp_hi.iter_mut().zip(&next_exp) {
                if x > *e {
                    *e = x;
                    exp_grew = true;
                }
            }
            if !exp_grew && !st_changed {
                return (st, exp_hi);
            }
        }
        all_bad()
    }

    /// Forward fixpoint of `(no_neg_zero, nonneg)` under SM 6.x FTZ:
    /// `no_nz[i]` means `ftz(v) != -0.0`, `nonneg[i]` means `ftz(v) >= +0.0`
    /// and not `-0.0` or NaN.
    fn compute_sign_facts(&self, st: &[FiniteState]) -> (Vec<bool>, Vec<bool>) {
        let n = self.insts.len();
        let mut no_nz = vec![false; n];
        let mut nonneg = vec![false; n];
        let reached = self.reached();
        let const_facts = |v: V| -> Option<(bool, bool)> {
            let bits = self.flm_float_bits_k(v)?;
            let x = f32::from_bits(bits);
            if x.is_nan() {
                return Some((true, false));
            }
            let nz = bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE);
            Some((nz, nz && x >= 0.0))
        };
        let get_no_nz = |v: V, no_nz: &[bool]| -> bool {
            match v {
                V::Inst(i) => no_nz[i as usize],
                V::Const(_) => const_facts(v).is_some_and(|(nz, _)| nz),
                _ => false,
            }
        };
        let get_nonneg = |v: V, nonneg: &[bool]| -> bool {
            match v {
                V::Inst(i) => nonneg[i as usize],
                V::Const(_) => const_facts(v).is_some_and(|(_, nn)| nn),
                _ => false,
            }
        };
        let pos_norm = |v: V| {
            self.flm_float_k(v)
                .is_some_and(|k| k.is_finite() && k >= f32::MIN_POSITIVE)
                || self
                    .flm_floor(v, st)
                    .is_some_and(|f| f >= f32::MIN_POSITIVE)
        };
        for _ in 0..(n + 8) {
            let mut changed = false;
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    let i = i as usize;
                    let inst = &self.insts[i];
                    let is_float = self.flm_is_f32(inst.ty);
                    let (nz, nn) = match &inst.op {
                        Op::Cast(Cast::UiToFp, _) => (true, true),
                        Op::Cast(Cast::SiToFp, _) => (true, false),
                        Op::Cast(Cast::Bitcast, x) => {
                            (get_no_nz(*x, &no_nz), get_nonneg(*x, &nonneg))
                        }
                        Op::Bin(Bin::Add | Bin::ExactAdd, a, b) if is_float => {
                            // Opposite-sign tiny normals can cancel to a flushed -0.0.
                            let nn = get_nonneg(*a, &nonneg) && get_nonneg(*b, &nonneg);
                            (nn, nn)
                        }
                        Op::Bin(Bin::Mul | Bin::ExactMul, a, b) if is_float => {
                            if self.flm_strip(*a) == self.flm_strip(*b)
                                && self.flm_finite_f32(*a, st)
                            {
                                (true, true)
                            } else {
                                let nn = get_nonneg(*a, &nonneg)
                                    && get_nonneg(*b, &nonneg)
                                    && self.flm_finite_f32(*a, st)
                                    && self.flm_finite_f32(*b, st);
                                (nn, nn)
                            }
                        }
                        Op::Select(_, a, b) => (
                            get_no_nz(*a, &no_nz) && get_no_nz(*b, &no_nz),
                            get_nonneg(*a, &nonneg) && get_nonneg(*b, &nonneg),
                        ),
                        Op::Phi(inc) if !inc.is_empty() => (
                            inc.iter().all(|&(x, _)| get_no_nz(x, &no_nz)),
                            inc.iter().all(|&(x, _)| get_nonneg(x, &nonneg)),
                        ),
                        Op::Call(..) => match self.flm_dx(i as u32) {
                            // FAbs clears the sign bit.
                            Some((6, [x])) => (true, self.flm_finite_f32(*x, st)),
                            Some((21, [x])) => {
                                let f = self.flm_finite_f32(*x, st);
                                (f, f)
                            }
                            // FMax: not assuming max(-0.0, +0.0) is +0.0.
                            Some((35, [a, b])) => {
                                let a_nn = get_nonneg(*a, &nonneg);
                                let b_nn = get_nonneg(*b, &nonneg);
                                let a_nz = get_no_nz(*a, &no_nz);
                                let b_nz = get_no_nz(*b, &no_nz);
                                let pos = pos_norm(*a) || pos_norm(*b);
                                let nz = pos || (a_nz && b_nz);
                                let nn = pos || (a_nn && b_nn) || (a_nn && b_nz) || (b_nn && a_nz);
                                (nz, nn)
                            }
                            // FMin gives one of its operands (the other one for a NaN).
                            Some((36, [a, b])) => (
                                get_no_nz(*a, &no_nz) && get_no_nz(*b, &no_nz),
                                get_nonneg(*a, &nonneg) && get_nonneg(*b, &nonneg),
                            ),
                            _ => (false, false),
                        },
                        _ => (false, false),
                    };
                    if (nz && !no_nz[i]) || (nn && !nonneg[i]) {
                        no_nz[i] |= nz;
                        nonneg[i] |= nn;
                        changed = true;
                    }
                }
            }
            if !changed {
                return (no_nz, nonneg);
            }
        }
        (vec![false; n], vec![false; n])
    }

    /// Backward fixpoint: `nz_insens[s]` means flipping `s` between `-0.0`
    /// and `+0.0` leaves every output of the program bit-identical.
    fn compute_neg_zero_insensitive(&self, no_nz: &[bool], st: &[FiniteState]) -> Vec<bool> {
        let n = self.insts.len();
        let reached = self.reached();
        let mut has_use = vec![false; n];
        let mut nz_insens = vec![true; n];
        let val_no_nz = |v: V| -> bool {
            match v {
                V::Inst(i) => no_nz[i as usize],
                V::Const(_) => self.flm_float_bits_k(v).is_some_and(|bits| {
                    let x = f32::from_bits(bits);
                    bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE)
                }),
                _ => false,
            }
        };
        let is_nonzero_normal_const = |v: V| -> bool {
            self.flm_float_k(v)
                .is_some_and(|k| k.is_finite() && k.abs() >= f32::MIN_POSITIVE)
        };
        let fin = |v: V| self.flm_finite_f32(v, st);

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &j in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[j as usize].op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = blk.term {
                has_use[s as usize] = true;
                nz_insens[s as usize] = false;
            }
        }
        for i in 0..n {
            if !has_use[i] {
                nz_insens[i] = false;
            }
        }

        for _ in 0..(n + 8) {
            let mut changed = false;
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    if !nz_insens[p as usize] {
                        for_each_operand(&self.insts[p as usize].op, |v| {
                            if let V::Inst(s) = v
                                && nz_insens[s as usize]
                            {
                                nz_insens[s as usize] = false;
                                changed = true;
                            }
                        });
                    }
                }
                for &j in &blk.body {
                    let op = &self.insts[j as usize].op;
                    let j_insens = nz_insens[j as usize];
                    let is_float = self.flm_is_f32(self.insts[j as usize].ty);
                    let dx = self.flm_dx(j);
                    let use_insensitive = |target: u32| -> bool {
                        let t = V::Inst(target);
                        // The operand that is not `t` (if `t` is exactly one of the two).
                        let other_of = |x: V, y: V| -> Option<V> {
                            if x == t && y != t {
                                Some(y)
                            } else if y == t && x != t {
                                Some(x)
                            } else {
                                None
                            }
                        };
                        match op {
                            // Float compares see -0.0 == +0.0.
                            Op::Cmp(p, _, _) if *p <= pred::TRUE => true,
                            Op::Cast(Cast::FpToSi | Cast::FpToUi, _) => true,
                            Op::Bin(Bin::Add | Bin::ExactAdd, x, y) if is_float => {
                                j_insens || other_of(*x, *y).is_some_and(val_no_nz)
                            }
                            Op::Bin(Bin::Sub, x, y) if is_float => {
                                if j_insens {
                                    return true;
                                }
                                if *x == t && *y != t {
                                    is_nonzero_normal_const(*y)
                                } else if *y == t && *x != t {
                                    val_no_nz(*x)
                                } else {
                                    false
                                }
                            }
                            // ±0 * finite is ±0: only the sign of a zero changes.
                            Op::Bin(Bin::Mul | Bin::ExactMul, x, y) if is_float => {
                                j_insens && other_of(*x, *y).is_some_and(fin)
                            }
                            Op::Select(cond, a, b2) => {
                                *cond != t && (*a == t || *b2 == t) && j_insens
                            }
                            Op::Call(..) => match dx {
                                // FAbs, Cos, Exp: the same for -0.0 and +0.0.
                                Some((6 | 12 | 21, [x])) => *x == t,
                                // Saturate, Sin, Sqrt, Round_*: ±0.0 to a zero only.
                                Some((7 | 13 | 24 | 26..=29, [x])) => *x == t && j_insens,
                                Some((35, [a, b2])) => {
                                    j_insens
                                        || other_of(*a, *b2).is_some_and(|o| {
                                            self.flm_float_k(o).is_some_and(|k| {
                                                k.is_finite() && k >= f32::MIN_POSITIVE
                                            })
                                        })
                                }
                                Some((36, [a, b2])) => {
                                    j_insens
                                        || other_of(*a, *b2).is_some_and(|o| {
                                            self.flm_float_k(o).is_some_and(|k| {
                                                k.is_finite() && k <= -f32::MIN_POSITIVE
                                            })
                                        })
                                }
                                // FMad: ±0 * finite + c, with c not -0.0 (or the result insensitive).
                                Some((46, [a, b2, c])) => {
                                    *c != t
                                        && other_of(*a, *b2).is_some_and(fin)
                                        && (j_insens || val_no_nz(*c))
                                }
                                _ => false,
                            },
                            _ => false,
                        }
                    };
                    for_each_operand(op, |v| {
                        if let V::Inst(s) = v
                            && nz_insens[s as usize]
                            && !use_insensitive(s)
                        {
                            nz_insens[s as usize] = false;
                            changed = true;
                        }
                    });
                }
            }
            if !changed {
                return nz_insens;
            }
        }
        vec![false; n]
    }

    fn flm_facts(&self) -> Facts {
        let (st, exp_hi) = self.compute_nonfinite_and_exp_hi();
        let (no_nz, nonneg) = self.compute_sign_facts(&st);
        let nz_insens = self.compute_neg_zero_insensitive(&no_nz, &st);
        Facts {
            st,
            exp_hi,
            no_nz,
            nonneg,
            nz_insens,
        }
    }

    /// The factor `x == ±0.0` tests (`None` for any other condition).
    fn flm_oeq_zero_of(&self, v: V) -> Option<V> {
        let V::Inst(ci) = v else { return None };
        let Op::Cmp(pred::OEQ, x, y) = self.insts[ci as usize].op else {
            return None;
        };
        let is_zero = |u: V| self.flm_float_k(u) == Some(0.0);
        if is_zero(y) {
            Some(x)
        } else if is_zero(x) {
            Some(y)
        } else {
            None
        }
    }

    /// A legacy product `select(guard, +0.0, a * b)`: its condition, the
    /// product, its factors and which factors the guard tests.
    fn flm_legacy_site(&self, i: u32) -> Option<(V, u32, V, V, GuardKind)> {
        let Op::Select(cond, t_v, V::Inst(mi)) = self.insts[i as usize].op else {
            return None;
        };
        if self.flm_float_bits_k(t_v) != Some(0) || !self.flm_is_f32(self.insts[i as usize].ty) {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = self.insts[mi as usize].op else {
            return None;
        };
        let kind = if let Some(x) = self.flm_oeq_zero_of(cond) {
            if x == a {
                GuardKind::SingleA
            } else if x == b {
                GuardKind::SingleB
            } else {
                return None;
            }
        } else if let V::Inst(oi) = cond
            && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
            && let (Some(x1), Some(x2)) = (self.flm_oeq_zero_of(c1), self.flm_oeq_zero_of(c2))
        {
            if x1 == a && x2 == b {
                GuardKind::Both(c1, c2)
            } else if x1 == b && x2 == a {
                GuardKind::Both(c2, c1)
            } else {
                return None;
            }
        } else {
            return None;
        };
        Some((t_v, mi, a, b, kind))
    }

    /// Replaces each instruction with a `repl` entry by it everywhere and takes
    /// the replaced ones out of their blocks.
    pub(super) fn flm_apply_repl(&mut self, repl: &[Option<V>]) {
        for b in 0..self.blocks.len() {
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for &j in blocks[b].phis.iter().chain(&blocks[b].body) {
                super::map_operands(&mut insts[j as usize].op, |v| resolve(repl, v));
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&j| repl[j as usize].is_none());
            blk.phis.retain(|&j| repl[j as usize].is_none());
        }
    }

    /// Drops the zero guard of every legacy product whose plain product gives
    /// bit-identical outputs, or narrows a two-compare guard to the one
    /// compare still needed. Returns whether a guard was dropped or narrowed.
    pub(super) fn simplify_finite_legacy_mul(&mut self) -> bool {
        self.simplify_finite_legacy_mul_sites().0
    }

    /// [`Self::simplify_finite_legacy_mul`], also returning the products
    /// (`Bin::Mul` instruction ids) whose guard went away.
    pub(super) fn simplify_finite_legacy_mul_sites(&mut self) -> (bool, Vec<bool>) {
        if self.blocks.is_empty() {
            return (false, Vec::new());
        }
        let n = self.insts.len();
        let reached = self.reached();
        let mut sites: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if reached[b] {
                sites.extend(
                    blk.body
                        .iter()
                        .copied()
                        .filter(|&i| self.flm_legacy_site(i).is_some()),
                );
            }
        }
        if sites.is_empty() {
            return (false, Vec::new());
        }
        let facts = self.flm_facts();
        let is_nonzero_normal = |m: &Self, v: V| {
            m.flm_float_k(v)
                .is_some_and(|k| k.is_finite() && k.abs() >= f32::MIN_POSITIVE)
        };
        let val_no_nz = |m: &Self, v: V| -> bool {
            match v {
                V::Inst(i) => facts.no_nz[i as usize],
                V::Const(_) => m.flm_float_bits_k(v).is_some_and(|bits| {
                    let x = f32::from_bits(bits);
                    bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE)
                }),
                _ => false,
            }
        };
        let val_nonneg = |m: &Self, v: V| -> bool {
            match v {
                V::Inst(i) => facts.nonneg[i as usize],
                V::Const(_) => m.flm_float_bits_k(v).is_some_and(|bits| {
                    let x = f32::from_bits(bits);
                    bits != 0x8000_0000 && x >= 0.0 && !x.is_nan()
                }),
                _ => false,
            }
        };

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut dropped = vec![false; n];
        let mut changed = false;
        for i in sites {
            let Some((t_v, mi, a, b_op, guard)) = self.flm_legacy_site(i) else {
                continue;
            };
            let finite = |x: V| {
                self.exp_hi_of_val(x, &facts.exp_hi) <= EXP_MAX_FINITE
                    && self.flm_finite_f32(x, &facts.st)
            };
            let (fa, fb) = (finite(a), finite(b_op));
            let nz_ok = facts.nz_insens[i as usize];
            // With `a == 0` and `b` finite, `a * b` is a zero: dropping the test of
            // `a` is exact when that zero cannot be an observable -0.0.
            let a_zero_nz_safe = nz_ok
                || is_nonzero_normal(self, a)
                || (val_no_nz(self, a) && val_nonneg(self, b_op));
            let b_zero_nz_safe = nz_ok
                || is_nonzero_normal(self, b_op)
                || (val_no_nz(self, b_op) && val_nonneg(self, a));
            let mut drop_all = || {
                repl[i as usize] = Some(V::Inst(mi));
                dropped[mi as usize] = true;
            };
            match guard {
                GuardKind::Both(cmp_a, cmp_b) => {
                    let drop_a = fb && a_zero_nz_safe;
                    let drop_b = fa && b_zero_nz_safe;
                    if drop_a && drop_b {
                        drop_all();
                    } else if drop_b {
                        self.insts[i as usize].op = Op::Select(cmp_a, t_v, V::Inst(mi));
                    } else if drop_a {
                        self.insts[i as usize].op = Op::Select(cmp_b, t_v, V::Inst(mi));
                    } else {
                        continue;
                    }
                    changed = true;
                }
                GuardKind::SingleA if fb && a_zero_nz_safe => {
                    drop_all();
                    changed = true;
                }
                GuardKind::SingleB if fa && b_zero_nz_safe => {
                    drop_all();
                    changed = true;
                }
                _ => {}
            }
        }
        if repl.iter().any(Option::is_some) {
            self.flm_apply_repl(&repl);
        }
        (changed, dropped)
    }

    /// Plans `Add(Mul(a, b), c)` -> `FMad(a, b, c)` for the adds `candidate`
    /// accepts, where it cannot change an output beyond the rounding of the
    /// product: Tequila's switches for `FMad` are on, neither instruction is in
    /// the strict cone, the product has one use in the add's block, both factors
    /// are finite and the product cannot overflow, the sign of a zero result is
    /// unobservable, and no sqrt/rsqrt/log reads the sum unclamped.
    pub(super) fn plan_gated_fmads(
        &self,
        candidate: &dyn Fn(u32, u32) -> bool,
    ) -> Vec<(u32, V, V, V)> {
        if !self.fast_fp || !self.allow_fmad_contract || self.blocks.is_empty() {
            return Vec::new();
        }
        let n = self.insts.len();
        let reached = self.reached();
        let mut uses = vec![0u32; n];
        let mut def_block = vec![usize::MAX; n];
        let mut feeds_domain = vec![false; n];
        let mut work: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                def_block[i as usize] = b;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
                // sqrt(1 - dot(n, n)) must not go from sqrt(0) to sqrt(-eps).
                if let Some((23..=25, [V::Inst(src)])) = self.flm_dx(i)
                    && !feeds_domain[*src as usize]
                {
                    feeds_domain[*src as usize] = true;
                    work.push(*src);
                }
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] = uses[u as usize].saturating_add(1);
            }
        }
        // Through joins, selects and unclamped arithmetic (not FAbs, Saturate, FMax).
        while let Some(cur) = work.pop() {
            let propagates = match &self.insts[cur as usize].op {
                Op::Phi(_) | Op::Select(..) => true,
                Op::Bin(
                    Bin::Add | Bin::ExactAdd | Bin::Sub | Bin::Mul | Bin::ExactMul | Bin::SDiv,
                    ..,
                ) => true,
                Op::Call(..) => !matches!(self.flm_dx(cur), Some((6 | 7 | 35, _)) | None),
                _ => false,
            };
            if !propagates {
                continue;
            }
            let mut push = |v: V| {
                if let V::Inst(u) = v
                    && !feeds_domain[u as usize]
                {
                    feeds_domain[u as usize] = true;
                    work.push(u);
                }
            };
            match &self.insts[cur as usize].op {
                Op::Select(_, a, b) => {
                    push(*a);
                    push(*b);
                }
                op => for_each_operand(op, &mut push),
            }
        }
        let strict = self.strict_fp_insts();
        let facts = self.flm_facts();
        let mut plan = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &add_i in &blk.body {
                let idx = add_i as usize;
                if strict[idx] || feeds_domain[idx] || !self.flm_is_f32(self.insts[idx].ty) {
                    continue;
                }
                let Op::Bin(Bin::Add, lhs, rhs) = self.insts[idx].op else {
                    continue;
                };
                let pick = |cand: V, acc: V| -> Option<(u32, V, V, V)> {
                    let V::Inst(mi) = cand else { return None };
                    let m = mi as usize;
                    if mi == add_i
                        || uses[m] != 1
                        || def_block[m] != b
                        || strict[m]
                        || !candidate(add_i, mi)
                    {
                        return None;
                    }
                    let Op::Bin(Bin::Mul, x, y) = self.insts[m].op else {
                        return None;
                    };
                    if !facts.nz_insens[idx] && !facts.nz_insens[m] {
                        return None;
                    }
                    let ex = self.exp_hi_of_val(x, &facts.exp_hi);
                    let ey = self.exp_hi_of_val(y, &facts.exp_hi);
                    let fx = self.flm_finite_f32(x, &facts.st) && ex <= EXP_MAX_FINITE;
                    let fy = self.flm_finite_f32(y, &facts.st) && ey <= EXP_MAX_FINITE;
                    let no_overflow =
                        fx && fy && i32::from(ex) + i32::from(ey) < i32::from(EXP_MAX_FINITE);
                    let unit_scaled = fx && fy && (ex <= 0 || ey <= 0);
                    (no_overflow || unit_scaled).then_some((add_i, x, y, acc))
                };
                if let Some(p) = pick(lhs, rhs).or_else(|| pick(rhs, lhs)) {
                    plan.push(p);
                }
            }
        }
        plan
    }

    /// Rewrites each planned add into `dx.op.tertiary.f32(46, a, b, c)` in place.
    pub(super) fn apply_fmads(&mut self, plan: Vec<(u32, V, V, V)>) -> bool {
        if plan.is_empty() {
            return false;
        }
        let f32t = self.float();
        let i32t = self.int(32);
        let fty = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        self.ptr(fty);
        let V::Func(fmad_fn) = self.function(
            "dx.op.tertiary.f32",
            fty,
            Some(super::Attr::ReadNone),
            false,
        ) else {
            return false;
        };
        let op46 = self.i32(46);
        for (add_i, a, b, acc) in plan {
            self.insts[add_i as usize].op = Op::Call(fmad_fn, vec![op46, a, b, acc]);
        }
        true
    }

    /// Contracts every `Add(Mul(a, b), c)` that passes [`Self::plan_gated_fmads`]
    /// (with no legacy sites recorded, a stricter subset of the adds Tequila's
    /// own `FMad` contraction takes). Returns whether any add was contracted.
    pub(super) fn contract_legacy_mads(&mut self) -> bool {
        let plan = self.plan_gated_fmads(&|_, _| true);
        self.apply_fmads(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::super::flm_bounds::testkit::{Kit, assert_same, fmads, guards, run};
    use super::*;

    /// `legacy(a, b) + 1.0`: a consumer that cannot see the sign of a zero.
    fn plus_one(s: &mut Kit, p: V) -> V {
        let one = s.k(1.0);
        s.bin(Bin::Add, p, one)
    }

    fn finite_operands(consumer_insensitive: bool) -> Module {
        let mut s = Kit::new();
        let (x, y) = (s.input(0), s.input(1));
        let a = s.saturate(x);
        let b = s.clamp(y, -8.0, 8.0);
        let p = s.legacy(a, b);
        let r = if consumer_insensitive {
            plus_one(&mut s, p)
        } else {
            p
        };
        s.output(0, r);
        s.finish()
    }

    #[test]
    fn finite_operands_drop_the_guard_for_a_sign_blind_consumer() {
        let reference = finite_operands(true);
        let mut m = finite_operands(true);
        assert!(m.simplify_finite_legacy_mul());
        assert_eq!(guards(&m), 0);
        assert_same(&m, &reference);
    }

    #[test]
    fn finite_operands_keep_the_guard_where_the_sign_of_zero_is_stored() {
        // saturate(x) * -8 with x = 0 is -0.0 as a plain product, +0.0 as a legacy one.
        let reference = finite_operands(false);
        let mut m = finite_operands(false);
        m.simplify_finite_legacy_mul();
        assert_eq!(guards(&m), 1);
        assert_same(&m, &reference);
        assert_eq!(run(&reference, &[0.0, -8.0, 0.0]), vec![0]);
    }

    /// `legacy(data, saturate(y)) + 1.0` for each kind of value the program reads.
    fn read_operand(kind: u32) -> Module {
        let mut s = Kit::new();
        let data = match kind {
            0 => s.input(0),
            1 => s.buffer(0),
            _ => s.texel(0),
        };
        let y = s.input(1);
        let w = s.saturate(y);
        let p = s.legacy(data, w);
        let r = plus_one(&mut s, p);
        s.output(0, r);
        s.finish()
    }

    #[test]
    fn values_the_program_reads_keep_their_zero_test() {
        for kind in 0..3 {
            let reference = read_operand(kind);
            // inf * 0 is NaN; the console's legacy product gives 0, so the output is 1.
            assert_eq!(
                run(&reference, &[f32::INFINITY, 0.0, 0.0]),
                vec![1.0f32.to_bits()]
            );
            let mut m = read_operand(kind);
            // The test of the finite weight stays; only the read's own test may go.
            m.simplify_finite_legacy_mul();
            assert_eq!(guards(&m), 1, "kind {kind}");
            assert_same(&m, &reference);
            let Some((_, _, _, _, kind_now)) = m
                .blocks
                .iter()
                .flat_map(|b| &b.body)
                .find_map(|&i| m.flm_legacy_site(i))
            else {
                panic!("the guard is still a legacy product")
            };
            assert!(
                matches!(kind_now, GuardKind::SingleB),
                "narrowed to the weight's test"
            );
        }
    }

    /// `select(x == 0, +0.0, x * 2.0) + 1.0` (the one-compare form of a
    /// legacy product with a normal constant), `x` read.
    fn scaled_read(consumer_insensitive: bool) -> Module {
        let mut s = Kit::new();
        let x = s.buffer(0);
        let two = s.k(-2.0);
        let p = s.legacy_one(x, two, x);
        let r = if consumer_insensitive {
            plus_one(&mut s, p)
        } else {
            p
        };
        s.output(0, r);
        s.finish()
    }

    #[test]
    fn a_zero_test_of_a_read_against_a_finite_constant_goes_only_where_unobservable() {
        // x == 0 against a finite -2: the product is a zero anyway, so only
        // its sign can differ, and `+ 1.0` cannot see it. An infinite x
        // fails the test and is multiplied either way.
        let reference = scaled_read(true);
        let mut m = scaled_read(true);
        assert!(m.simplify_finite_legacy_mul());
        assert_eq!(guards(&m), 0);
        assert_same(&m, &reference);
        // Stored as it is, 0 * -2 = -0.0 would show.
        let reference = scaled_read(false);
        let mut m = scaled_read(false);
        assert!(!m.simplify_finite_legacy_mul());
        assert_eq!(guards(&m), 1);
        assert_eq!(run(&reference, &[0.0, 0.0, 0.0]), vec![0]);
    }

    fn overflowing() -> Module {
        let mut s = Kit::new();
        let (x, y) = (s.input(0), s.input(1));
        let sat = s.saturate(x);
        let big = s.k(1e30);
        let a1 = s.bin(Bin::Mul, sat, big);
        let a = s.bin(Bin::Mul, a1, big);
        let w = s.saturate(y);
        let p = s.legacy(a, w);
        let r = plus_one(&mut s, p);
        s.output(0, r);
        s.finish()
    }

    #[test]
    fn a_finite_looking_product_that_overflows_keeps_its_guard() {
        let reference = overflowing();
        assert_eq!(run(&reference, &[1.0, 0.0, 0.0]), vec![1.0f32.to_bits()]);
        let mut m = overflowing();
        m.simplify_finite_legacy_mul();
        assert_eq!(guards(&m), 1);
        assert_same(&m, &reference);
    }

    fn mad(fast: bool, strict: bool) -> Module {
        let mut s = Kit::new();
        let (x, y, z) = (s.input(0), s.input(1), s.input(2));
        let a = s.saturate(x);
        let b = s.clamp(y, -4.0, 4.0);
        let c = s.clamp(z, 0.5, 2.0);
        let p = s.legacy(a, b);
        let r = s.bin(Bin::Add, p, c);
        s.output(0, r);
        if strict {
            s.m.set_strict_outputs(vec![0]);
        }
        s.m.set_fast_fp(fast);
        s.m.set_allow_fmad_contract(fast);
        s.finish()
    }

    #[test]
    fn a_finite_legacy_mad_becomes_one_fmad() {
        let reference = mad(true, false);
        let mut m = mad(true, false);
        assert!(m.simplify_finite_legacy_mul());
        assert!(m.contract_legacy_mads());
        assert_eq!((guards(&m), fmads(&m)), (0, 1));
        assert_same(&m, &reference);
    }

    #[test]
    fn fmad_contraction_keeps_cocaines_switches_and_strict_outputs() {
        for (fast, strict) in [(false, false), (true, true)] {
            let reference = mad(fast, strict);
            let mut m = mad(fast, strict);
            m.simplify_finite_legacy_mul();
            assert!(!m.contract_legacy_mads(), "fast={fast} strict={strict}");
            assert_eq!(fmads(&m), 0);
            assert_same(&m, &reference);
        }
    }

    #[test]
    fn a_sum_read_by_a_square_root_is_not_contracted() {
        let mut s = Kit::new();
        let (x, y) = (s.input(0), s.input(1));
        let a = s.clamp(x, -1.0, 1.0);
        let b = s.clamp(y, -1.0, 1.0);
        let p = s.bin(Bin::Mul, a, b);
        let one = s.k(1.0);
        let r = s.bin(Bin::Add, p, one);
        let root = s.sqrt(r);
        s.output(0, root);
        let mut m = s.finish();
        assert!(!m.contract_legacy_mads());
    }

    #[test]
    fn neg_zero_insensitivity_follows_consumers() {
        let mut s = Kit::new();
        let x = s.input(0);
        let a = s.saturate(x);
        let abs = s.fabs(a);
        let stored = s.saturate(x);
        s.output(0, abs);
        s.output(1, stored);
        let m = s.finish();
        let facts = m.flm_facts();
        let V::Inst(ai) = a else { unreachable!() };
        let V::Inst(si) = stored else { unreachable!() };
        assert!(
            facts.nz_insens[ai as usize],
            "FAbs cannot see the sign of a zero"
        );
        assert!(!facts.nz_insens[si as usize], "a stored value can");
    }

    #[test]
    fn exponent_masks_and_half_conversions_are_finite_only_when_proven() {
        let mut s = Kit::new();
        let i32t = s.i32t;
        let f32t = s.f32t;
        let x = s.input(0);
        let bits = s.m.cast(s.b, Cast::Bitcast, x, i32t);
        // `deccb2f`: clearing an exponent bit.
        let mask = s.m.i32(0xbfff_ffff);
        let masked = s.bin(Bin::And, bits, mask);
        let ok = s.m.cast(s.b, Cast::Bitcast, masked, f32t);
        // Clearing only the sign bit keeps an infinity.
        let abs_mask = s.m.i32(0x7fff_ffff);
        let abs_bits = s.bin(Bin::And, bits, abs_mask);
        let bad = s.m.cast(s.b, Cast::Bitcast, abs_bits, f32t);
        let sat = s.saturate(x);
        let small = s.k(1000.0);
        let scaled = s.bin(Bin::Mul, sat, small);
        let half = s.m.emit_dx_op(
            s.b,
            "legacyF32ToF16",
            super::super::Attr::ReadNone,
            i32t,
            130,
            &[scaled],
        );
        let back = s.m.emit_dx_op(
            s.b,
            "legacyF16ToF32",
            super::super::Attr::ReadNone,
            f32t,
            131,
            &[half],
        );
        let huge = s.k(1e6);
        let over = s.bin(Bin::Mul, sat, huge);
        let half2 = s.m.emit_dx_op(
            s.b,
            "legacyF32ToF16",
            super::super::Attr::ReadNone,
            i32t,
            130,
            &[over],
        );
        let inf = s.m.emit_dx_op(
            s.b,
            "legacyF16ToF32",
            super::super::Attr::ReadNone,
            f32t,
            131,
            &[half2],
        );
        for v in [ok, bad, back, inf] {
            s.output(0, v);
        }
        let m = s.finish();
        let (st, _) = m.compute_nonfinite_and_exp_hi();
        let fin = |v: V| m.flm_finite_f32(v, &st);
        assert!(fin(ok));
        assert!(!fin(bad));
        assert!(fin(back), "1000 fits a half");
        assert!(!fin(inf), "1e6 overflows a half to infinity");
        assert!(!fin(x));
    }
}
