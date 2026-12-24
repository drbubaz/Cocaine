//! Power-of-two exponent bounds for f32 values (the `sound` proof of FLM3).
//!
//! GPL-3.0-or-later adaptation of `larp-more-better` v0.6.1
//! (`crates/larp-shader/src/emit/bitcode/opt/flm_bounds.rs`), ported onto
//! Tequila's `bitcode::Module` IR (three-operand `Op::Bin`, `Bin::ExactAdd` /
//! `Bin::ExactMul`, no native `half`).
//!
//! Each f32 value (and each i32 holding f32 bits) gets an [`ExpBound`]: an
//! exponent `pos` with `v <= 2^pos` for its positive values, an exponent `neg`
//! with `-v <= 2^neg` for its negative values, and whether it may be NaN. Every
//! value the program reads (shader inputs, buffers, textures, constant
//! buffers, LDS) is unbounded: a bound only comes from constants and from
//! operations whose result is bounded whatever their inputs are (`saturate`,
//! `min`/`max` against a constant, integer conversions, `sin`/`cos`/`frac`).
//! The forward fixpoint widens a join that keeps growing to unbounded, so a
//! loop that doubles a value never passes for finite.
//!
//! Hardening against the reference: dx.op opcodes are recognised only on
//! `dx.op.*` callees, and the cross-lane wave reads that sum or scan
//! (`WaveActiveOp`, `WavePrefixOp`) stay unbounded.

use super::{Bin, Cast, Module, Op, Ty, TypeDef, V};

/// The side holds no value (every value is `<= 0` resp. `>= 0`).
const ZERO: i16 = -256;
/// The least exponent a side is clamped to (below the least f32 denormal).
const LEAST: i16 = -150;
/// The side may reach infinity.
const UNBOUNDED: i16 = 128;
/// A join growing more than this many times is widened to unbounded.
const WIDEN_AFTER: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExpBound {
    pos: i16,
    neg: i16,
    nan: bool,
}

impl ExpBound {
    pub(super) const TOP: Self = Self {
        pos: UNBOUNDED,
        neg: UNBOUNDED,
        nan: true,
    };

    fn of(k: f32) -> Self {
        if k.is_nan() {
            return Self {
                pos: ZERO,
                neg: ZERO,
                nan: true,
            };
        }
        let e = ceil_exp(k.abs());
        if k.is_sign_negative() {
            Self {
                pos: ZERO,
                neg: e,
                nan: false,
            }
        } else {
            Self {
                pos: e,
                neg: ZERO,
                nan: false,
            }
        }
    }

    /// Neither NaN nor an infinity, whatever the program reads.
    pub(super) fn finite(self) -> bool {
        !self.nan && self.pos < UNBOUNDED && self.neg < UNBOUNDED
    }

    /// `|v| <= 2^e` for a finite value (`None` when not [`Self::finite`]).
    pub(super) fn magnitude_exp(self) -> Option<i16> {
        self.finite().then(|| self.magnitude().max(LEAST))
    }

    fn infinite(self) -> bool {
        self.pos == UNBOUNDED || self.neg == UNBOUNDED
    }

    fn magnitude(self) -> i16 {
        self.pos.max(self.neg)
    }

    fn join(self, o: Self) -> Self {
        Self {
            pos: self.pos.max(o.pos),
            neg: self.neg.max(o.neg),
            nan: self.nan || o.nan,
        }
    }

    fn negated(self) -> Self {
        Self {
            pos: self.neg,
            neg: self.pos,
            nan: self.nan,
        }
    }

    fn abs(self) -> Self {
        Self {
            pos: self.magnitude(),
            neg: ZERO,
            nan: self.nan,
        }
    }

    fn sides(self, f: impl Fn(i16) -> i16) -> Self {
        Self {
            pos: f(self.pos),
            neg: f(self.neg),
            nan: self.nan,
        }
    }

    fn add(self, o: Self) -> Self {
        let nan = self.nan
            || o.nan
            || (self.pos == UNBOUNDED && o.neg == UNBOUNDED)
            || (self.neg == UNBOUNDED && o.pos == UNBOUNDED);
        Self {
            pos: side_add(self.pos, o.pos),
            neg: side_add(self.neg, o.neg),
            nan,
        }
    }

    fn mul(self, o: Self) -> Self {
        Self {
            pos: side_mul(self.pos, o.pos).max(side_mul(self.neg, o.neg)),
            neg: side_mul(self.pos, o.neg).max(side_mul(self.neg, o.pos)),
            nan: self.nan || o.nan || self.infinite() || o.infinite(),
        }
    }

    /// DXIL `FMin` (IEEE `minNum`: a NaN operand gives the other one).
    fn min(self, o: Self) -> Self {
        let pos = match (self.nan, o.nan) {
            (false, false) => self.pos.min(o.pos),
            (true, false) => o.pos,
            (false, true) => self.pos,
            (true, true) => self.pos.max(o.pos),
        };
        Self {
            pos,
            neg: self.neg.max(o.neg),
            nan: self.nan && o.nan,
        }
    }

    /// DXIL `FMax` (IEEE `maxNum`).
    fn max(self, o: Self) -> Self {
        self.negated().min(o.negated()).negated()
    }

    /// DXIL `Saturate`: `[0, 1]`, NaN gives 0.
    fn saturated(self) -> Self {
        let pos = if self.pos == ZERO {
            ZERO
        } else {
            self.pos.min(0)
        };
        Self {
            pos,
            neg: ZERO,
            nan: false,
        }
    }

    fn widened(self, old: Self) -> Self {
        Self {
            pos: if self.pos > old.pos {
                UNBOUNDED
            } else {
                self.pos
            },
            neg: if self.neg > old.neg {
                UNBOUNDED
            } else {
                self.neg
            },
            nan: self.nan,
        }
    }
}

fn clamp_exp(e: i32) -> i16 {
    if e >= i32::from(UNBOUNDED) {
        UNBOUNDED
    } else {
        e.max(i32::from(LEAST)) as i16
    }
}

fn side_add(a: i16, b: i16) -> i16 {
    if a == ZERO {
        return b;
    }
    if b == ZERO {
        return a;
    }
    if a == UNBOUNDED || b == UNBOUNDED {
        return UNBOUNDED;
    }
    clamp_exp(i32::from(a.max(b)) + 1)
}

fn side_mul(a: i16, b: i16) -> i16 {
    if a == ZERO || b == ZERO {
        return ZERO;
    }
    if a == UNBOUNDED || b == UNBOUNDED {
        return UNBOUNDED;
    }
    clamp_exp(i32::from(a) + i32::from(b))
}

fn side_shift(a: i16, by: i32) -> i16 {
    match a {
        ZERO | UNBOUNDED => a,
        _ => clamp_exp(i32::from(a) + by),
    }
}

/// The least `e` with `m <= 2^e` (`m >= 0`).
fn ceil_exp(m: f32) -> i16 {
    if m == 0.0 {
        return ZERO;
    }
    if !m.is_finite() {
        return UNBOUNDED;
    }
    let bits = m.to_bits();
    let field = (bits >> 23) as i32;
    if field == 0 {
        return -126;
    }
    clamp_exp(field - 127 + i32::from(bits & 0x007f_ffff != 0))
}

/// The greatest `e` with `|m| >= 2^e`, for a normal `m`.
fn floor_exp(m: f32) -> Option<i32> {
    m.is_normal()
        .then(|| ((m.abs().to_bits() >> 23) as i32) - 127)
}

/// The least `l` with `e <= 2^l` (`e >= 1`).
fn ceil_log2(e: i16) -> i16 {
    let e = i32::from(e.max(1));
    (32 - (e - 1).leading_zeros()) as i16
}

impl Module {
    /// The dx.op opcode of a call instruction and its operands after the opcode
    /// (`None` for anything else, including calls of non-`dx.op` functions).
    pub(super) fn flm_dx(&self, i: u32) -> Option<(u64, &[V])> {
        let Op::Call(f, args) = &self.insts.get(i as usize)?.op else {
            return None;
        };
        if !self.funcs.get(*f as usize)?.name.starts_with("dx.op.") {
            return None;
        }
        let (_, code) = self.int_k(*args.first()?)?;
        Some((code, &args[1..]))
    }

    pub(super) fn flm_is_f32(&self, ty: Ty) -> bool {
        matches!(self.types.get(ty.0 as usize), Some(TypeDef::Float))
    }

    fn const_bound(&self, v: V) -> ExpBound {
        if let Some(k) = self.float_k(v) {
            return ExpBound::of(k);
        }
        match self.int_k(v) {
            Some((32, x)) => ExpBound::of(f32::from_bits(x as u32)),
            _ => ExpBound::TOP,
        }
    }

    fn bound_of(&self, v: V, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        match v {
            V::Inst(i) => st.get(i as usize).copied().unwrap_or(Some(ExpBound::TOP)),
            V::Const(_) => Some(self.const_bound(v)),
            _ => Some(ExpBound::TOP),
        }
    }

    /// The settled bound of `v` (unbounded when nothing is known).
    pub(super) fn exp_bound(&self, v: V, st: &[Option<ExpBound>]) -> ExpBound {
        self.bound_of(v, st).unwrap_or(ExpBound::TOP)
    }

    /// `v` is a finite f32 whatever the program reads.
    pub(super) fn bounded_finite(&self, v: V, st: &[Option<ExpBound>]) -> bool {
        match v {
            V::Inst(i) => st
                .get(i as usize)
                .copied()
                .flatten()
                .is_some_and(ExpBound::finite),
            V::Const(_) => self.const_bound(v).finite(),
            _ => false,
        }
    }

    /// The bound of an i32 holding f32 bits.
    fn bits_bound(&self, i: usize, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        let get = |v: V| self.bound_of(v, st);
        let k = |v: V| self.int_k(v).map(|(_, x)| x);
        Some(match &self.insts[i].op {
            Op::Cast(Cast::Bitcast, x) if self.flm_is_f32(self.type_of(*x)) => get(*x)?,
            Op::Bin(Bin::And, a, b) if k(*b) == Some(0x7fff_ffff) => get(*a)?.abs(),
            Op::Bin(Bin::And, a, b) if k(*a) == Some(0x7fff_ffff) => get(*b)?.abs(),
            Op::Bin(Bin::Xor, a, b) if k(*b) == Some(0x8000_0000) => get(*a)?.negated(),
            Op::Bin(Bin::Xor, a, b) if k(*a) == Some(0x8000_0000) => get(*b)?.negated(),
            Op::Bin(Bin::Or, a, b) if k(*b) == Some(0x8000_0000) => get(*a)?.abs().negated(),
            Op::Bin(Bin::Or, a, b) if k(*a) == Some(0x8000_0000) => get(*b)?.abs().negated(),
            Op::Bin(Bin::Xor | Bin::Or, a, b) if k(*b) == Some(0) => get(*a)?,
            Op::Bin(Bin::Xor | Bin::Or, a, b) if k(*a) == Some(0) => get(*b)?,
            Op::Call(..) => match self.flm_dx(i as u32) {
                // A lane's value read by another lane: bounded as every lane's is.
                Some((117 | 118 | 122 | 123, [x, ..]))
                    if self.int_bits(self.type_of(*x)) == Some(32) =>
                {
                    get(*x)?
                }
                _ => ExpBound::TOP,
            },
            _ => ExpBound::TOP,
        })
    }

    fn float_bound(&self, i: usize, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        let get = |v: V| self.bound_of(v, st);
        Some(match &self.insts[i].op {
            Op::Bin(Bin::Add | Bin::ExactAdd, a, b) => get(*a)?.add(get(*b)?),
            Op::Bin(Bin::Sub, a, b) => get(*a)?.add(get(*b)?.negated()),
            Op::Bin(Bin::Mul | Bin::ExactMul, a, b) => get(*a)?.mul(get(*b)?),
            Op::Bin(Bin::SDiv, a, b) => match self.float_k(*b).and_then(floor_exp) {
                Some(f) => {
                    let q = get(*a)?.sides(|s| side_shift(s, -f));
                    if self.float_k(*b).is_some_and(|k| k < 0.0) {
                        q.negated()
                    } else {
                        q
                    }
                }
                None => ExpBound::TOP,
            },
            Op::Cast(Cast::Bitcast, x) if self.int_bits(self.type_of(*x)) == Some(32) => get(*x)?,
            Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                Some(w) => ExpBound {
                    pos: clamp_exp(w as i32),
                    neg: ZERO,
                    nan: false,
                },
                None => ExpBound::TOP,
            },
            Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                Some(w) => {
                    let e = clamp_exp(w as i32 - 1);
                    ExpBound {
                        pos: e,
                        neg: e,
                        nan: false,
                    }
                }
                None => ExpBound::TOP,
            },
            Op::Call(..) => {
                let Some((code, args)) = self.flm_dx(i as u32) else {
                    return Some(ExpBound::TOP);
                };
                match (code, args) {
                    // FAbs
                    (6, [x]) => get(*x)?.abs(),
                    // Saturate
                    (7, [x]) => get(*x)?.saturated(),
                    // Cos, Sin
                    (12 | 13, [x]) => {
                        let x = get(*x)?;
                        ExpBound {
                            pos: 1,
                            neg: 1,
                            nan: x.nan || x.infinite(),
                        }
                    }
                    // Frc
                    (22, [x]) => {
                        let x = get(*x)?;
                        ExpBound {
                            pos: 1,
                            neg: ZERO,
                            nan: x.nan || x.infinite(),
                        }
                    }
                    // Round_ne / _ni / _pi / _z
                    (26..=29, [x]) => get(*x)?.sides(|s| if s == ZERO { ZERO } else { s.max(0) }),
                    // Exp (base 2)
                    (21, [x]) => {
                        let x = get(*x)?;
                        let pos = match x.pos {
                            ZERO => 1,
                            p if p < 0 => 2,
                            p if p <= 6 => (1 << p) + 1,
                            _ => UNBOUNDED,
                        };
                        ExpBound {
                            pos,
                            neg: ZERO,
                            nan: x.nan,
                        }
                    }
                    // Log (base 2): log2(0) is -inf, a negative operand NaN.
                    (23, [x]) => {
                        let x = get(*x)?;
                        let pos = if x.pos == UNBOUNDED {
                            UNBOUNDED
                        } else {
                            ceil_log2(x.pos) + 1
                        };
                        ExpBound {
                            pos,
                            neg: UNBOUNDED,
                            nan: x.nan || x.neg != ZERO,
                        }
                    }
                    // Sqrt
                    (24, [x]) => {
                        let x = get(*x)?;
                        let pos = match x.pos {
                            ZERO | UNBOUNDED => x.pos,
                            p => clamp_exp(i32::from(p).div_euclid(2) + 2),
                        };
                        ExpBound {
                            pos,
                            neg: ZERO,
                            nan: x.nan || x.neg != ZERO,
                        }
                    }
                    // Rsqrt: rsqrt(0) is +inf.
                    (25, [x]) => {
                        let x = get(*x)?;
                        ExpBound {
                            pos: UNBOUNDED,
                            neg: ZERO,
                            nan: x.nan || x.neg != ZERO,
                        }
                    }
                    (35, [a, b]) => get(*a)?.max(get(*b)?),
                    (36, [a, b]) => get(*a)?.min(get(*b)?),
                    // FMad (fused or not: the bound holds for both roundings)
                    (46, [a, b, c]) => get(*a)?.mul(get(*b)?).add(get(*c)?),
                    // Derivatives: a difference of two lanes' values.
                    (83..=86, [x, ..]) => {
                        let x = get(*x)?;
                        x.add(x.negated())
                    }
                    // WaveReadLaneAt, WaveReadLaneFirst, QuadReadLaneAt, QuadOp
                    (117 | 118 | 122 | 123, [x, ..]) => get(*x)?,
                    _ => ExpBound::TOP,
                }
            }
            _ => ExpBound::TOP,
        })
    }

    fn inst_bound(&self, i: usize, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        let ty = self.insts[i].ty;
        let float = self.flm_is_f32(ty);
        if !float && self.int_bits(ty) != Some(32) {
            return Some(ExpBound::TOP);
        }
        match &self.insts[i].op {
            Op::Phi(inc) => inc
                .iter()
                .filter_map(|&(x, _)| self.bound_of(x, st))
                .reduce(ExpBound::join),
            Op::Select(_, a, b) => Some(self.bound_of(*a, st)?.join(self.bound_of(*b, st)?)),
            _ if float => self.float_bound(i, st),
            _ => self.bits_bound(i, st),
        }
    }

    /// The forward fixpoint of [`ExpBound`]s over the reached blocks, in
    /// reverse postorder. An instruction left `None` was never reached; one
    /// that did not settle within the iteration budget makes every bound
    /// unbounded.
    pub(super) fn exp_bounds(&self) -> Vec<Option<ExpBound>> {
        let n = self.insts.len();
        let mut st: Vec<Option<ExpBound>> = vec![None; n];
        if self.blocks.is_empty() {
            return st;
        }
        let order = self.dominator_tree().order;
        let phis: usize = order.iter().map(|&b| self.blocks[b].phis.len()).sum();
        let mut bumps = vec![0u8; n];
        for _ in 0..(64 + 8 * phis) {
            let mut changed = false;
            for &b in &order {
                let blk = &self.blocks[b];
                for &i in blk.phis.iter().chain(&blk.body) {
                    let idx = i as usize;
                    let Some(new) = self.inst_bound(idx, &st) else {
                        continue;
                    };
                    let next = match st[idx] {
                        None => new,
                        Some(old) => {
                            let grown = old.join(new);
                            if grown != old && matches!(self.insts[idx].op, Op::Phi(_)) {
                                bumps[idx] = bumps[idx].saturating_add(1);
                                if bumps[idx] > WIDEN_AFTER {
                                    grown.widened(old)
                                } else {
                                    grown
                                }
                            } else {
                                grown
                            }
                        }
                    };
                    if st[idx] == Some(next) {
                        continue;
                    }
                    st[idx] = Some(next);
                    changed = true;
                }
            }
            if !changed {
                return st;
            }
        }
        vec![Some(ExpBound::TOP); n]
    }
}

/// Builders and a small float interpreter shared by the FLM3 tests.
#[cfg(test)]
pub(super) mod testkit {
    use super::super::{Attr, Bin, Cast, Const, Module, Op, Term, Ty, TypeDef, V, pred};

    pub(crate) struct Kit {
        pub(crate) m: Module,
        pub(crate) b: usize,
        pub(crate) f32t: Ty,
        pub(crate) i32t: Ty,
        void: Ty,
        texel: Ty,
    }

    impl Kit {
        pub(crate) fn new() -> Self {
            let mut m = Module::default();
            let i32t = m.int(32);
            let f32t = m.float();
            let void = m.void();
            let texel = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            m.set_fast_fp(true);
            m.set_allow_fmad_contract(true);
            let b = m.new_block();
            Self {
                m,
                b,
                f32t,
                i32t,
                void,
                texel,
            }
        }

        pub(crate) fn k(&mut self, x: f32) -> V {
            self.m.f32(x.to_bits())
        }

        pub(crate) fn dx(&mut self, suffix: &str, code: u32, args: &[V]) -> V {
            let f32t = self.f32t;
            self.m
                .emit_dx_op(self.b, suffix, Attr::ReadNone, f32t, code, args)
        }

        /// `dx.op.loadInput.f32`: an interpolated input, any f32 at all.
        pub(crate) fn input(&mut self, slot: u32) -> V {
            let (row, col) = (self.m.i32(0), self.m.i8(0));
            let id = self.m.i32(slot);
            let f32t = self.f32t;
            self.m.emit_dx_op(
                self.b,
                "loadInput.f32",
                Attr::ReadNone,
                f32t,
                4,
                &[id, row, col],
            )
        }

        /// The first channel of a `dx.op.bufferLoad.f32`: any f32 at all.
        pub(crate) fn buffer(&mut self, slot: u32) -> V {
            let id = self.m.i32(slot);
            let ret = self.texel;
            let r = self
                .m
                .emit_dx_op(self.b, "bufferLoad.f32", Attr::ReadOnly, ret, 68, &[id]);
            self.m.extract(self.b, r, 0)
        }

        /// The first channel of a `dx.op.sampleLevel.f32`: any f32 at all.
        pub(crate) fn texel(&mut self, slot: u32) -> V {
            let id = self.m.i32(slot);
            let ret = self.texel;
            let r = self
                .m
                .emit_dx_op(self.b, "sampleLevel.f32", Attr::ReadOnly, ret, 62, &[id]);
            self.m.extract(self.b, r, 0)
        }

        pub(crate) fn saturate(&mut self, x: V) -> V {
            self.dx("unary.f32", 7, &[x])
        }

        pub(crate) fn fabs(&mut self, x: V) -> V {
            self.dx("unary.f32", 6, &[x])
        }

        pub(crate) fn sqrt(&mut self, x: V) -> V {
            self.dx("unary.f32", 24, &[x])
        }

        pub(crate) fn rsqrt(&mut self, x: V) -> V {
            self.dx("unary.f32", 25, &[x])
        }

        pub(crate) fn fmax(&mut self, a: V, b: V) -> V {
            self.dx("binary.f32", 35, &[a, b])
        }

        pub(crate) fn fmin(&mut self, a: V, b: V) -> V {
            self.dx("binary.f32", 36, &[a, b])
        }

        /// `min(max(x, lo), hi)`.
        pub(crate) fn clamp(&mut self, x: V, lo: f32, hi: f32) -> V {
            let (lo, hi) = (self.k(lo), self.k(hi));
            let floor = self.fmax(x, lo);
            self.fmin(floor, hi)
        }

        pub(crate) fn bin(&mut self, op: Bin, a: V, b: V) -> V {
            self.m.bin(self.b, op, a, b)
        }

        /// The legacy product as `Lower::legacy_product` makes it:
        /// `select(a == 0 | b == 0, +0.0, a * b)`.
        pub(crate) fn legacy(&mut self, a: V, b: V) -> V {
            let product = self.bin(Bin::Mul, a, b);
            let zero = self.k(0.0);
            let az = self.m.cmp(self.b, pred::OEQ, a, zero);
            let bz = self.m.cmp(self.b, pred::OEQ, b, zero);
            let either = self.bin(Bin::Or, az, bz);
            self.m.select(self.b, either, zero, product)
        }

        /// The one-compare legacy product: `select(tested == 0, +0.0, a * b)`.
        pub(crate) fn legacy_one(&mut self, a: V, b: V, tested: V) -> V {
            let product = self.bin(Bin::Mul, a, b);
            let zero = self.k(0.0);
            let z = self.m.cmp(self.b, pred::OEQ, tested, zero);
            self.m.select(self.b, z, zero, product)
        }

        /// `dx.op.storeOutput.f32(5, slot, 0, 0, v)`.
        pub(crate) fn output(&mut self, slot: u32, v: V) {
            let (id, row, col) = (self.m.i32(slot), self.m.i32(0), self.m.i8(0));
            let void = self.void;
            self.m.emit_dx_op(
                self.b,
                "storeOutput.f32",
                Attr::NoUnwind,
                void,
                5,
                &[id, row, col, v],
            );
        }

        pub(crate) fn finish(mut self) -> Module {
            self.m.terminate(self.b, Term::Ret);
            self.m
        }
    }

    /// The `select(_, +0.0, x * y)` instructions in reached blocks.
    pub(crate) fn guards(m: &Module) -> usize {
        let reached = m.reached();
        m.blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| reached[*b])
            .flat_map(|(_, blk)| &blk.body)
            .filter(|&&i| match m.insts[i as usize].op {
                Op::Select(_, z, V::Inst(p)) => {
                    m.float_k(z).map(f32::to_bits) == Some(0)
                        && matches!(m.insts[p as usize].op, Op::Bin(Bin::Mul, ..))
                }
                _ => false,
            })
            .count()
    }

    /// The `dx.op.tertiary.f32(46)` calls in reached blocks.
    pub(crate) fn fmads(m: &Module) -> usize {
        let reached = m.reached();
        m.blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| reached[*b])
            .flat_map(|(_, blk)| &blk.body)
            .filter(|&&i| m.flm_dx(i).is_some_and(|(code, _)| code == 46))
            .count()
    }

    fn cmp_f32(p: u8, x: f32, y: f32) -> bool {
        if x.is_nan() || y.is_nan() {
            return p & 8 != 0;
        }
        (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
    }

    /// Runs `m` (single function, no memory) on `inputs` (the bits read by
    /// input / buffer / texture slot) and returns the bits each
    /// `storeOutput` wrote, in order.
    pub(crate) fn run(m: &Module, inputs: &[f32]) -> Vec<u32> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut out = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => match &m.consts[c as usize].1 {
                    Const::Int(x) => *x as u64 & 0xffff_ffff,
                    Const::Float(bits) => u64::from(*bits),
                    _ => 0,
                },
                _ => panic!("a global or function as a value"),
            }
        };
        let f = |x: u64| f32::from_bits(x as u32);
        let w = |x: f32| u64::from(x.to_bits());
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..10_000 {
            let blk = &m.blocks[b];
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(inc) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = inc
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let float = matches!(m.types[inst.ty.0 as usize], TypeDef::Float);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        if float {
                            let (x, y) = (f(x), f(y));
                            w(match op {
                                Bin::Add | Bin::ExactAdd => x + y,
                                Bin::Sub => x - y,
                                Bin::Mul | Bin::ExactMul => x * y,
                                Bin::SDiv => x / y,
                                _ => panic!("float {op:?}"),
                            })
                        } else {
                            match op {
                                Bin::And => x & y,
                                Bin::Or => x | y,
                                Bin::Xor => x ^ y,
                                Bin::Add => (x + y) & 0xffff_ffff,
                                _ => panic!("integer {op:?}"),
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = if *p >= 32 {
                            match *p {
                                pred::EQ => x == y,
                                pred::NE => x != y,
                                pred::SLT => (x as i32) < (y as i32),
                                _ => panic!("integer predicate {p}"),
                            }
                        } else {
                            cmp_f32(*p, f(x), f(y))
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, e) => {
                        if eval(&vals, *c) & 1 != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *e)
                        }
                    }
                    Op::Cast(op, x) => {
                        let x = eval(&vals, *x);
                        match op {
                            Cast::Bitcast => x,
                            Cast::UiToFp => w(x as u32 as f32),
                            Cast::SiToFp => w(x as u32 as i32 as f32),
                            _ => panic!("cast {op:?}"),
                        }
                    }
                    Op::Extract(agg, _) => eval(&vals, *agg),
                    Op::Call(fi, args) => {
                        let name = m.funcs[*fi as usize].name.as_str();
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let slot = |s: u64| w(inputs[s as usize % inputs.len()]);
                        match (name, a[0]) {
                            ("dx.op.loadInput.f32", _) => slot(a[1]),
                            ("dx.op.bufferLoad.f32" | "dx.op.sampleLevel.f32", _) => slot(a[1]),
                            ("dx.op.storeOutput.f32", _) => {
                                out.push(a[4] as u32);
                                0
                            }
                            ("dx.op.unary.f32", 6) => w(f(a[1]).abs()),
                            ("dx.op.unary.f32", 7) => {
                                let x = f(a[1]);
                                w(if x.is_nan() {
                                    0.0
                                } else if x <= 0.0 {
                                    0.0
                                } else {
                                    x.min(1.0)
                                })
                            }
                            ("dx.op.unary.f32", 21) => w(f(a[1]).exp2()),
                            ("dx.op.unary.f32", 23) => w(f(a[1]).log2()),
                            ("dx.op.unary.f32", 24) => w(f(a[1]).sqrt()),
                            ("dx.op.unary.f32", 25) => w(1.0 / f(a[1]).sqrt()),
                            ("dx.op.binary.f32", 35) => w(f(a[1]).max(f(a[2]))),
                            ("dx.op.binary.f32", 36) => w(f(a[1]).min(f(a[2]))),
                            // Unfused, as the console computes the separate instructions.
                            ("dx.op.tertiary.f32", 46) => w(f(a[1]) * f(a[2]) + f(a[3])),
                            _ => panic!("call {name}({})", a[0]),
                        }
                    }
                    op => panic!("instruction {op:?}"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => return out,
                Term::Br(t) => t,
                Term::CondBr(c, t, e) => {
                    if eval(&vals, c) & 1 != 0 {
                        t
                    } else {
                        e
                    }
                }
            };
        }
        panic!("the program did not end");
    }

    /// Inputs that break any proof resting on what the program reads.
    pub(crate) const HOSTILE: [f32; 10] = [
        0.0,
        -0.0,
        1.0,
        -3.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1e-40,
        3.0e38,
        -3.0e38,
    ];

    /// Every ordered pair (and a third slot) of [`HOSTILE`] values.
    pub(crate) fn hostile_cases() -> Vec<[f32; 3]> {
        let mut cases = Vec::new();
        for &x in &HOSTILE {
            for &y in &HOSTILE {
                cases.push([x, y, 0.75]);
                cases.push([x, y, -0.0]);
            }
        }
        cases
    }

    /// The outputs of `m` equal those of `reference` bit for bit on every case.
    pub(crate) fn assert_same(m: &Module, reference: &Module) {
        for case in hostile_cases() {
            assert_eq!(run(m, &case), run(reference, &case), "inputs {case:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::Kit;
    use super::*;
    use crate::emit::bitcode::Term;

    fn bound(m: &Module, v: V) -> ExpBound {
        m.exp_bound(v, &m.exp_bounds())
    }

    #[test]
    fn lattice_tracks_sides_overflow_and_nan() {
        let one = ExpBound::of(1.0);
        assert!(one.finite());
        assert_eq!(one.magnitude_exp(), Some(0));
        let neg = ExpBound::of(-3.0);
        assert_eq!((neg.pos, neg.neg), (ZERO, 2));
        assert!(!ExpBound::of(f32::INFINITY).finite());
        assert!(!ExpBound::of(f32::NAN).finite());
        // -0.0 holds no negative value.
        assert_eq!(
            ExpBound::of(-0.0),
            ExpBound {
                pos: ZERO,
                neg: ZERO,
                nan: false
            }
        );
        let big = ExpBound::of(f32::from_bits(0x7f00_0000));
        assert!(!big.add(big).finite(), "2^127 + 2^127 overflows");
        assert!(!big.mul(ExpBound::of(2.0)).finite());
        assert!(big.mul(ExpBound::of(0.5)).finite());
        // An infinity times anything may be NaN (inf * 0).
        assert!(ExpBound::TOP.mul(one).nan);
        // saturate(NaN) = 0 and min against a number drops the NaN.
        assert!(ExpBound::TOP.saturated().finite());
        assert!(!ExpBound::TOP.min(one).nan);
        assert!(
            ExpBound::TOP.min(one).neg == UNBOUNDED,
            "min bounds only the top"
        );
        assert!(
            ExpBound::TOP
                .max(ExpBound::of(-8.0))
                .min(ExpBound::of(8.0))
                .finite()
        );
    }

    #[test]
    fn exponent_helpers_are_exact_at_powers_of_two() {
        assert_eq!(ceil_exp(1.0), 0);
        assert_eq!(ceil_exp(1.5), 1);
        assert_eq!(ceil_exp(0.5), -1);
        assert_eq!(ceil_exp(f32::from_bits(1)), -126);
        assert_eq!(ceil_exp(f32::MAX), UNBOUNDED);
        assert_eq!(floor_exp(3.0), Some(1));
        assert_eq!(floor_exp(f32::from_bits(1)), None);
        assert_eq!(ceil_log2(1), 0);
        assert_eq!(ceil_log2(5), 3);
        assert_eq!(ceil_log2(8), 3);
    }

    #[test]
    fn values_the_program_reads_are_unbounded() {
        let mut s = Kit::new();
        let (i, t, b) = (s.input(0), s.texel(1), s.buffer(2));
        let sum = s.bin(Bin::Add, i, t);
        s.output(0, sum);
        s.output(1, b);
        let m = s.finish();
        for v in [i, t, b, sum] {
            assert!(!m.bounded_finite(v, &m.exp_bounds()), "{v:?}");
        }
    }

    #[test]
    fn clamps_and_saturates_are_finite_but_products_may_overflow() {
        let mut s = Kit::new();
        let x = s.input(0);
        let sat = s.saturate(x);
        let c = s.clamp(x, -8.0, 8.0);
        let scale = s.k(1e15);
        let big = s.bin(Bin::Mul, sat, scale);
        let sq = s.bin(Bin::Mul, big, big);
        let cube = s.bin(Bin::Mul, sq, big);
        let quotient_k = s.k(0.25);
        let q = s.bin(Bin::SDiv, c, quotient_k);
        s.output(0, cube);
        s.output(1, q);
        let m = s.finish();
        let st = m.exp_bounds();
        assert!(m.bounded_finite(sat, &st));
        assert!(m.bounded_finite(c, &st));
        assert!(m.bounded_finite(big, &st));
        assert!(m.bounded_finite(sq, &st), "1e30 still fits");
        assert!(!m.bounded_finite(cube, &st), "1e45 overflows");
        assert!(m.bounded_finite(q, &st));
        assert_eq!(
            m.exp_bound(q, &st).magnitude_exp(),
            Some(5),
            "|c / 0.25| <= 32"
        );
    }

    #[test]
    fn square_root_of_a_signed_value_may_be_nan() {
        let mut s = Kit::new();
        let x = s.input(0);
        let c = s.clamp(x, -1.0, 4.0);
        let r = s.sqrt(c);
        let sat = s.saturate(x);
        let ok = s.sqrt(sat);
        s.output(0, r);
        s.output(1, ok);
        let m = s.finish();
        assert!(bound(&m, r).nan);
        assert!(bound(&m, ok).finite());
    }

    #[test]
    fn a_join_that_keeps_growing_is_widened_and_one_that_settles_is_not() {
        for (scale, finite) in [(2.0f32, false), (0.5, true)] {
            let mut s = Kit::new();
            let x = s.input(0);
            let start = s.saturate(x);
            let (entry, body, exit) = (s.b, s.m.new_block(), s.m.new_block());
            s.m.terminate(entry, Term::Br(body));
            s.b = body;
            let acc = s.m.phi(body, s.f32t);
            let n = s.m.phi(body, s.i32t);
            let k = s.k(scale);
            let next = s.bin(Bin::Mul, acc, k);
            let one = s.m.i32(1);
            let n1 = s.bin(Bin::Add, n, one);
            let limit = s.m.i32(500);
            let more = s.m.cmp(body, crate::emit::bitcode::pred::SLT, n1, limit);
            s.m.terminate(body, Term::CondBr(more, body, exit));
            let zero = s.m.i32(0);
            s.m.set_phi(acc, vec![(start, entry), (next, body)]);
            s.m.set_phi(n, vec![(zero, entry), (n1, body)]);
            s.b = exit;
            s.output(0, next);
            let m = s.finish();
            assert_eq!(
                m.bounded_finite(next, &m.exp_bounds()),
                finite,
                "scale {scale}"
            );
        }
    }

    #[test]
    fn sign_masks_on_float_bits_keep_the_bound() {
        let mut s = Kit::new();
        let x = s.input(0);
        let c = s.clamp(x, -2.0, 2.0);
        let i32t = s.i32t;
        let bits = s.m.cast(s.b, Cast::Bitcast, c, i32t);
        let mask = s.m.i32(0x7fff_ffff);
        let abs = s.bin(Bin::And, bits, mask);
        let f32t = s.f32t;
        let back = s.m.cast(s.b, Cast::Bitcast, abs, f32t);
        let raw = s.m.i32(0x7f80_0000);
        let inf = s.m.cast(s.b, Cast::Bitcast, raw, f32t);
        s.output(0, back);
        s.output(1, inf);
        let m = s.finish();
        let b = bound(&m, back);
        assert!(b.finite());
        assert_eq!(b.neg, ZERO, "the sign bit is clear");
        assert!(!bound(&m, inf).finite());
    }
}
