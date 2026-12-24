//! FLM3 (`LARP_FLM3`, on unless `0` / `off` / `false`): legacy multiply
//! guards the program cannot need, and the `FMad`s they leave.
//!
//! The console's `v_mul_legacy_f32` gives `+0.0` when either factor is zero,
//! even against an infinity or a NaN; `Lower::legacy_mul` spells that as
//! `select(a == 0 | b == 0, +0.0, a * b)`. Where both factors provably never
//! compare equal to zero the select always takes the plain product, and where
//! [`Module::simplify_finite_legacy_mul`] proves the factors finite and the
//! sign of the zero unobservable it does too: the guard goes, bit-exact, and
//! a `legacy product + c` it leaves becomes one `FMad` under Tequila's own
//! `FMad` switches and the overflow / `-0.0` / sqrt-domain gates of
//! [`Module::plan_gated_fmads`].
//!
//! GPL-3.0-or-later adaptation of `larp-more-better` v0.6.1
//! (`crates/larp-shader/src/emit/bitcode/opt/flm3.rs`, itself from
//! Native-Runtime-AMD), ported onto Tequila's `bitcode::Module` IR.
//!
//! Differences from the reference, all toward keeping more guards:
//! - Tequila records no guard sites: a guard is recognised by its shape, and
//!   only when its condition can hold only for a zero factor.
//! - The non-finiteness taint ([`Module::may_produce_nonfinite`]) treats every
//!   value the program reads (inputs, buffers, textures, constant buffers,
//!   LDS, unknown calls) as a possible NaN / infinity, and arithmetic that may
//!   overflow as tainted unless [`super::flm_bounds`] bounds it. The `sound`
//!   mode the entry point runs uses those exponent bounds alone.
//! - A NaN-swallowing `FMax` / `FMin` only carries a bound from an operand
//!   that cannot be NaN, and constant limits in the bound proofs keep an ulp
//!   of margin against rounding.
//! - Denormal constants never count as non-zero (an FTZ compare sees them as
//!   zero).
//! - The octahedron-normal, normalize and `pow` pattern proofs are left out.

use super::flm_bounds::ExpBound;
use super::{Bin, Cast, Module, Op, Term, Ty, V, pred};

/// Condition and polarity known to hold on the lanes a value is read by
/// (`want` on the true side of a branch or select). Cleared across every
/// `Phi` and cross-lane read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Guard {
    cond: V,
    want: bool,
}

/// Per-query visited set and work budget for [`Module::may_produce_nonfinite`]:
/// a fixed 512-slot open-addressed table with a LIFO undo log, so a
/// speculative check can be rolled back exactly.
///
/// Key: bits `61..63` domain (`0` float, `1` f32 bits in an i32, `2` f16 bits),
/// bits `29..61` guard tag, bits `0..29` instruction.
struct NonfiniteVisit {
    slots: [u64; 512],
    undo: [u16; 256],
    len: usize,
    refines: u8,
}

enum VisitEnter {
    /// Seen in this query: a taint found there already decides the query.
    AlreadySeen,
    Proceed,
    /// Out of budget: tainted.
    Exhausted,
}

impl NonfiniteVisit {
    const MAX_INST: u32 = 1 << 29;
    const MAX_REFINES: u8 = 8;
    const EMPTY: u64 = u64::MAX;
    const MASK: usize = 511;

    fn new() -> Self {
        Self {
            slots: [Self::EMPTY; 512],
            undo: [0; 256],
            len: 0,
            refines: 0,
        }
    }

    fn mark(&self) -> usize {
        self.len
    }

    fn rollback(&mut self, mark: usize) {
        while self.len > mark {
            self.len -= 1;
            let slot = self.undo[self.len] as usize;
            self.slots[slot] = Self::EMPTY;
        }
    }

    fn hash_slot(key: u64) -> usize {
        let mut x = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 32;
        (x as usize) & Self::MASK
    }

    fn enter(&mut self, kind: u32, guard: Option<Guard>, inst: u32) -> VisitEnter {
        if inst >= Self::MAX_INST {
            return VisitEnter::Exhausted;
        }
        let guard_tag: u64 = match guard {
            None => 0,
            Some(Guard {
                cond: V::Inst(gi),
                want,
            }) => {
                if gi >= Self::MAX_INST {
                    return VisitEnter::Exhausted;
                }
                ((u64::from(gi) + 1) << 1) | u64::from(want)
            }
            // Never made: guards are only taken on instructions.
            Some(_) => return VisitEnter::Exhausted,
        };
        let key = (u64::from(kind) << 61) | (guard_tag << 29) | u64::from(inst);
        let mut idx = Self::hash_slot(key);
        loop {
            let cur = self.slots[idx];
            if cur == key {
                return VisitEnter::AlreadySeen;
            }
            if cur == Self::EMPTY {
                break;
            }
            idx = (idx + 1) & Self::MASK;
        }
        if self.len >= self.undo.len() {
            return VisitEnter::Exhausted;
        }
        self.slots[idx] = key;
        self.undo[self.len] = idx as u16;
        self.len += 1;
        VisitEnter::Proceed
    }
}

/// A float fact asked of a [`Guard`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum GuardReq {
    /// `x >= 0.0` and not NaN.
    NonNeg,
    /// `x` does not compare equal to `0.0` (a NaN qualifies).
    NonZero,
}

/// The least f32 at least one ulp above `x` (`None` if out of range).
fn up(x: f64) -> Option<f32> {
    if !x.is_finite() {
        return None;
    }
    let mut f = x as f32;
    if !f.is_finite() {
        return None;
    }
    if f64::from(f) < x {
        f = f.next_up();
    }
    let f = f.next_up();
    f.is_finite().then_some(f)
}

/// The greatest f32 at least one ulp below `x` (`None` if out of range).
fn down(x: f64) -> Option<f32> {
    if !x.is_finite() {
        return None;
    }
    let mut f = x as f32;
    if !f.is_finite() {
        return None;
    }
    if f64::from(f) > x {
        f = f.next_down();
    }
    let f = f.next_down();
    f.is_finite().then_some(f)
}

/// The `LARP_FLM3` switch of a variable's value (`None`: not set).
pub(crate) fn flm3_switch(value: Option<&str>) -> bool {
    crate::emit::lower::env_switch_value(value)
}

fn flm3_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flm3_switch(std::env::var("LARP_FLM3").ok().as_deref()))
}

impl Module {
    /// Runs FLM3 when `LARP_FLM3` is on: [`Self::simplify_finite_legacy_mul`],
    /// [`Self::simplify_legacy_mul_guards`] in its sound, sign-exact mode with
    /// [`Self::fuse_fmad_candidates`] on what it frees, then
    /// [`Self::contract_legacy_mads`], and the dead compares after. Returns
    /// whether the module changed.
    #[allow(dead_code)]
    pub(crate) fn run_flm3_passes(&mut self) -> bool {
        self.run_flm3_passes_with(flm3_enabled())
    }

    /// [`Self::run_flm3_passes`] with the switch given.
    pub(super) fn run_flm3_passes_with(&mut self, on: bool) -> bool {
        if !on || self.blocks.is_empty() {
            return false;
        }
        let finite = self.simplify_finite_legacy_mul();
        let (guards, freed) = self.simplify_legacy_mul_guards(true, true);
        let fused = self.fuse_fmad_candidates(&freed);
        let contracted = self.contract_legacy_mads();
        let changed = finite || guards || fused || contracted;
        if changed {
            self.drop_dead();
        }
        changed
    }

    /// Drops legacy-product guards whose select can only take the product.
    ///
    /// `sound`: finiteness comes from [`Self::exp_bounds`] alone; otherwise
    /// also from the guard-aware taint [`Self::may_produce_nonfinite`] (which
    /// in this port is sound too, only less tested). `zero_sign`: keep the
    /// console's `+0.0` bit-exact, so both factors must never be zero;
    /// without it, a finite factor's zero may give the plain product's `-0.0`.
    ///
    /// Returns whether a guard went and, per instruction, whether it is a
    /// `Bin::Mul` freed of its guard.
    pub(super) fn simplify_legacy_mul_guards(
        &mut self,
        sound: bool,
        zero_sign: bool,
    ) -> (bool, Vec<bool>) {
        if self.blocks.is_empty() {
            return (false, Vec::new());
        }
        let tree = self.dominator_tree();
        let n = self.insts.len();
        let mut freed = vec![false; n];
        let mut any = false;
        for _ in 0..3 {
            let bounds = self.exp_bounds();
            let mut repl: Vec<Option<V>> = vec![None; n];
            let mut changed = false;
            let mut stack: Vec<(usize, Option<Guard>)> = vec![(0, None)];
            while let Some((b, inherited)) = stack.pop() {
                let mut guard = inherited;
                if let [p] = tree.preds[b][..]
                    && let Some(Term::CondBr(cond, t, f)) = self.blocks[p].term
                    && t != f
                    && matches!(cond, V::Inst(_))
                {
                    guard = Some(Guard { cond, want: b == t });
                }
                for &i in &self.blocks[b].body {
                    let Some((mi, a, b_op)) = self.flm3_guard_site(i) else {
                        continue;
                    };
                    if self.flm3_guard_redundant(a, b_op, guard, sound, zero_sign, &bounds) {
                        repl[i as usize] = Some(V::Inst(mi));
                        freed[mi as usize] = true;
                        changed = true;
                    }
                }
                for &child in tree.children[b].iter().rev() {
                    stack.push((child, guard));
                }
            }
            if !changed {
                break;
            }
            any = true;
            self.flm_apply_repl(&repl);
        }
        (any, freed)
    }

    /// Contracts `Add(Mul(a, b), c)` into `FMad(a, b, c)` where the product is
    /// one [`Self::simplify_legacy_mul_guards`] freed (`simplified_muls`) and
    /// [`Self::plan_gated_fmads`] lets it.
    pub(super) fn fuse_fmad_candidates(&mut self, simplified_muls: &[bool]) -> bool {
        if !simplified_muls.iter().any(|&x| x) {
            return false;
        }
        let plan = self
            .plan_gated_fmads(&|_, mi| simplified_muls.get(mi as usize).copied().unwrap_or(false));
        self.apply_fmads(plan)
    }

    /// A legacy product `select(c, +0.0, a * b)` whose condition can only hold
    /// when `a` or `b` compares equal to zero: its product and factors.
    fn flm3_guard_site(&self, i: u32) -> Option<(u32, V, V)> {
        let Op::Select(cond, zero, V::Inst(mi)) = self.insts[i as usize].op else {
            return None;
        };
        if !self.flm_is_f32(self.insts[i as usize].ty)
            || self.float_k(zero).map(f32::to_bits) != Some(0)
        {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = self.insts[mi as usize].op else {
            return None;
        };
        self.flm3_tests_a_zero_factor(cond, a, b, 4)
            .then_some((mi, a, b))
    }

    /// `cond` holds only where `a` or `b` compares equal to zero.
    fn flm3_tests_a_zero_factor(&self, cond: V, a: V, b: V, depth: u32) -> bool {
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(ci) = cond else { return false };
        match self.insts[ci as usize].op {
            Op::Cmp(pred::OEQ, x, y) => {
                let tested = if self.float_k(y) == Some(0.0) {
                    x
                } else if self.float_k(x) == Some(0.0) {
                    y
                } else {
                    return false;
                };
                self.flm3_zero_only_with_a_factor(tested, a, b, 3)
            }
            Op::Bin(Bin::Or, c1, c2) => {
                self.flm3_tests_a_zero_factor(c1, a, b, next)
                    && self.flm3_tests_a_zero_factor(c2, a, b, next)
            }
            _ => false,
        }
    }

    /// `x == 0` holds only where `a == 0` or `b == 0` does: `x` is a factor,
    /// its magnitude, or the `FMin` of such.
    fn flm3_zero_only_with_a_factor(&self, x: V, a: V, b: V, depth: u32) -> bool {
        if self.same_float_val_g(x, a, None) || self.same_float_val_g(x, b, None) {
            return true;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(xi) = x else { return false };
        match self.flm_dx(xi) {
            Some((6, [y])) => self.flm3_zero_only_with_a_factor(*y, a, b, next),
            Some((36, [p, q])) => {
                self.flm3_zero_only_with_a_factor(*p, a, b, next)
                    && self.flm3_zero_only_with_a_factor(*q, a, b, next)
            }
            _ => false,
        }
    }

    fn flm3_guard_redundant(
        &self,
        a: V,
        b: V,
        guard: Option<Guard>,
        sound: bool,
        zero_sign: bool,
        bounds: &[Option<ExpBound>],
    ) -> bool {
        // A normal constant: never zero, also for an FTZ compare.
        let not_zero_k = |x: V| self.float_k(x).is_some_and(f32::is_normal);
        let finite = |x: V| {
            self.bounded_finite(x, bounds) || (!sound && !self.flm3_taint_with(x, guard, bounds))
        };
        let nonzero = |x: V| self.is_nonzero_float_g(x, 6, guard);
        let never_zero = |x: V| not_zero_k(x) || (finite(x) && nonzero(x));
        // `x * x` is +0.0 wherever `x == 0` holds (a denormal's square too).
        if self.same_float_val_g(a, b, guard) {
            return true;
        }
        if zero_sign {
            return never_zero(a) && never_zero(b);
        }
        if not_zero_k(a) || not_zero_k(b) {
            return true;
        }
        let (fa, fb) = (finite(a), finite(b));
        (fa && fb) || (fa && nonzero(a)) || (fb && nonzero(b))
    }

    /// Unwraps same-guard i32 `Select`s.
    fn peel_guarded_bits(&self, mut v: V, guard: Option<Guard>) -> V {
        let Some(g) = guard else { return v };
        for _ in 0..4 {
            let V::Inst(i) = v else { break };
            if let Op::Select(c, a, b) = self.insts[i as usize].op
                && c == g.cond
            {
                v = if g.want { a } else { b };
                continue;
            }
            break;
        }
        v
    }

    /// Unwraps `Bitcast(Bitcast(f))` round trips and same-guard selects.
    fn peel_guarded_float(&self, mut v: V, guard: Option<Guard>) -> V {
        for _ in 0..8 {
            let V::Inst(i) = v else { break };
            match self.insts[i as usize].op {
                Op::Select(c, a, b) if guard.is_some_and(|g| g.cond == c) => {
                    v = if guard.is_some_and(|g| g.want) { a } else { b };
                }
                Op::Cast(Cast::Bitcast, x) => {
                    let bx = self.peel_guarded_bits(x, guard);
                    if let V::Inst(bi) = bx
                        && let Op::Cast(Cast::Bitcast, inner) = self.insts[bi as usize].op
                        && self.type_of(inner) == self.type_of(v)
                    {
                        v = inner;
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
        v
    }

    /// `a` and `b` are the same float on the lanes `guard` holds for.
    fn same_float_val_g(&self, a: V, b: V, guard: Option<Guard>) -> bool {
        let a = self.peel_guarded_float(a, guard);
        let b = self.peel_guarded_float(b, guard);
        if a == b {
            return true;
        }
        let unwrap_bc = |v: V| match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => Some((self.type_of(v), x)),
                _ => None,
            },
            _ => None,
        };
        unwrap_bc(a).is_some() && unwrap_bc(a) == unwrap_bc(b)
    }

    /// Through `xor true`, `and`, `or` and boolean selects: `g` implies some
    /// compare satisfying `check(pred, lhs, rhs, holds)`.
    fn guard_implies_cmp(
        &self,
        g: Guard,
        depth: u32,
        check: &impl Fn(u8, V, V, bool) -> bool,
    ) -> bool {
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = g.cond else { return false };
        let sub = |cond: V, want: bool| self.guard_implies_cmp(Guard { cond, want }, next, check);
        match self.insts[i as usize].op {
            Op::Cmp(p, lhs, rhs) => check(p, lhs, rhs, g.want),
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return false,
                };
                sub(x, g.want != (k != 0))
            }
            Op::Bin(Bin::And, a, b) => {
                if g.want {
                    sub(a, true) || sub(b, true)
                } else {
                    sub(a, false) && sub(b, false)
                }
            }
            Op::Bin(Bin::Or, a, b) => {
                if g.want {
                    sub(a, true) && sub(b, true)
                } else {
                    sub(a, false) || sub(b, false)
                }
            }
            Op::Select(c, t, f) => {
                let k = |v: V| self.int_k(v).filter(|&(w, _)| w == 1).map(|(_, x)| x != 0);
                match (g.want, k(t), k(f)) {
                    // select(c, false, f): !c && f
                    (true, Some(false), _) => sub(c, false) || sub(f, true),
                    // select(c, t, false): c && t
                    (true, _, Some(false)) => sub(c, true) || sub(t, true),
                    // select(c, true, f) false: !c && !f
                    (false, Some(true), _) => sub(c, false) || sub(f, false),
                    // select(c, t, true) false: c && !t
                    (false, _, Some(true)) => sub(c, true) || sub(t, false),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// `guard` implies `req` of `x`.
    fn guard_implies_rel(&self, guard: Option<Guard>, x: V, req: GuardReq) -> bool {
        let Some(g) = guard else { return false };
        let px = self.peel_guarded_float(x, guard);
        let check_target = |target: V| -> bool {
            self.guard_implies_cmp(g, 8, &|p, lhs, rhs, want| {
                let (mut lt, mut eq, mut gt) = match p {
                    pred::OEQ | pred::UEQ => (false, true, false),
                    pred::ONE | pred::UNE => (true, false, true),
                    pred::OGT | pred::UGT => (false, false, true),
                    pred::OGE | pred::UGE => (false, true, true),
                    pred::OLT | pred::ULT => (true, false, false),
                    pred::OLE | pred::ULE => (true, true, false),
                    _ => return false,
                };
                // An ordered compare that held, or an unordered one that did
                // not, rules a NaN out.
                let ordered = p <= pred::ONE;
                let not_nan = ordered == want;
                let unwrap_abs = |u: V| -> (V, bool) {
                    let pu = self.peel_guarded_float(u, guard);
                    if let V::Inst(ui) = pu
                        && let Some((6, [y])) = self.flm_dx(ui)
                    {
                        (*y, true)
                    } else {
                        (u, false)
                    }
                };
                let (val, is_abs, k) = if let Some(k) = self.float_k(rhs).filter(|k| k.is_finite())
                {
                    let (v, is_abs) = unwrap_abs(lhs);
                    (v, is_abs, k)
                } else if let Some(k) = self.float_k(lhs).filter(|k| k.is_finite()) {
                    std::mem::swap(&mut lt, &mut gt);
                    let (v, is_abs) = unwrap_abs(rhs);
                    (v, is_abs, k)
                } else {
                    return false;
                };
                if !self.same_float_val_g(val, target, guard) {
                    return false;
                }
                if !want {
                    lt = !lt;
                    eq = !eq;
                    gt = !gt;
                }
                match req {
                    GuardReq::NonNeg => not_nan && !is_abs && k >= 0.0 && !lt,
                    GuardReq::NonZero => {
                        if is_abs {
                            (k == 0.0 && !eq) || (k > 0.0 && !lt)
                        } else {
                            (k == 0.0 && !eq) || (k > 0.0 && !lt) || (k < 0.0 && !gt)
                        }
                    }
                }
            })
        };
        if check_target(px) {
            return true;
        }
        // Multiples that cannot underflow: `y + y`, `k * y` with `|k| >= 1`, `-y`.
        let V::Inst(xi) = px else { return false };
        match self.insts[xi as usize].op {
            Op::Bin(Bin::Add, a, b) if self.same_float_val_g(a, b, guard) => check_target(a),
            Op::Bin(Bin::Sub, z, y) if req == GuardReq::NonZero && self.float_k(z) == Some(0.0) => {
                check_target(y)
            }
            Op::Bin(Bin::Mul, a, b) => {
                let check_scale = |k: f32, y: V| {
                    k.is_finite()
                        && match req {
                            GuardReq::NonNeg => k >= 1.0 && check_target(y),
                            GuardReq::NonZero => k.abs() >= 1.0 && check_target(y),
                        }
                };
                self.float_k(a).is_some_and(|k| check_scale(k, b))
                    || self.float_k(b).is_some_and(|k| check_scale(k, a))
            }
            _ => false,
        }
    }

    /// `v` cannot be NaN, by its shape alone.
    fn flm3_not_nan(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_nan();
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => true,
            Op::Select(_, a, b) => self.flm3_not_nan(a, next) && self.flm3_not_nan(b, next),
            Op::Bin(Bin::Sub, z, y) if self.float_k(z) == Some(0.0) => self.flm3_not_nan(y, next),
            Op::Call(..) => match self.flm_dx(i) {
                Some((7, [_])) => true,
                Some((6, [x])) => self.flm3_not_nan(*x, next),
                Some((35 | 36, [a, b])) => {
                    self.flm3_not_nan(*a, next) || self.flm3_not_nan(*b, next)
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Recognises `copysign(k, x)` as `select(x >= 0, k, -k)` (float, or the
    /// bits of one) with `|k| >= min_abs`, giving `x`.
    fn extract_sign_select(&self, v: V, min_abs: f32, guard: Option<Guard>) -> Option<V> {
        let pv = self.peel_guarded_float(v, guard);
        let V::Inst(vi) = pv else { return None };
        let (cond, kt, kf) = match self.insts[vi as usize].op {
            Op::Select(c, t, f) => (c, self.float_k(t)?, self.float_k(f)?),
            Op::Cast(Cast::Bitcast, bi) => {
                let V::Inst(bi_i) = self.peel_guarded_bits(bi, guard) else {
                    return None;
                };
                let Op::Select(c, ti, fi) = self.insts[bi_i as usize].op else {
                    return None;
                };
                let (wt, tbits) = self.int_k(ti)?;
                let (wf, fbits) = self.int_k(fi)?;
                if wt != 32 || wf != 32 {
                    return None;
                }
                (
                    c,
                    f32::from_bits(tbits as u32),
                    f32::from_bits(fbits as u32),
                )
            }
            _ => return None,
        };
        if !kt.is_finite() || !kf.is_finite() {
            return None;
        }
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(p, lhs, rhs) = self.insts[ci as usize].op else {
            return None;
        };
        let (x, true_nonneg) = if self.float_k(rhs) == Some(0.0) {
            match p {
                pred::OGE | pred::OGT | pred::UGE | pred::UGT => (lhs, true),
                pred::OLE | pred::OLT | pred::ULE | pred::ULT => (lhs, false),
                _ => return None,
            }
        } else if self.float_k(lhs) == Some(0.0) {
            match p {
                pred::OLE | pred::OLT | pred::ULE | pred::ULT => (rhs, true),
                pred::OGE | pred::OGT | pred::UGE | pred::UGT => (rhs, false),
                _ => return None,
            }
        } else {
            return None;
        };
        let ok = if true_nonneg {
            kt >= min_abs && kf <= -min_abs
        } else {
            kt <= -min_abs && kf >= min_abs
        };
        ok.then_some(x)
    }

    /// `|v| >= min_abs` (or `v` is NaN): strictly positive, strictly
    /// negative, or a sign-aligned `copysign(k, x) + x`.
    fn is_abs_lower_bounded_ge(&self, v: V, min_abs: f32, guard: Option<Guard>) -> bool {
        if self.is_lower_bounded_ge_g(v, min_abs, 6, guard)
            || self.is_upper_bounded_le_g(v, -min_abs, 6, guard)
        {
            return true;
        }
        let pv = self.peel_guarded_float(v, guard);
        let V::Inst(vi) = pv else { return false };
        if let Op::Bin(Bin::Add, a, b) = self.insts[vi as usize].op {
            for (s, x) in [(a, b), (b, a)] {
                if let Some(t) = self.extract_sign_select(s, min_abs, guard)
                    && self.same_float_val_g(x, t, guard)
                {
                    return true;
                }
            }
        }
        false
    }

    /// `v` never compares equal to zero (`|v| >= 1e-18`, or a NaN), so not under FTZ either.
    fn is_nonzero_float_g(&self, v: V, depth: u32, guard: Option<Guard>) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k.abs() >= 1e-18;
        }
        if self.is_abs_lower_bounded_ge(v, 1e-18, guard)
            || self.guard_implies_rel(guard, v, GuardReq::NonZero)
        {
            return true;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Select(c, a, b) => {
                let ga = Some(Guard {
                    cond: c,
                    want: true,
                });
                let gb = Some(Guard {
                    cond: c,
                    want: false,
                });
                (self.is_nonzero_float_g(a, next, guard) || self.is_nonzero_float_g(a, next, ga))
                    && (self.is_nonzero_float_g(b, next, guard)
                        || self.is_nonzero_float_g(b, next, gb))
            }
            Op::Cast(Cast::Bitcast, x) => {
                self.is_nonzero_float_bits(x, self.type_of(v), next, guard)
            }
            Op::Bin(Bin::Sub, z, y) if self.float_k(z) == Some(0.0) => {
                self.is_nonzero_float_g(y, next, guard)
            }
            Op::Call(..) => match self.flm_dx(i) {
                Some((6, [x])) => self.is_nonzero_float_g(*x, next, guard),
                _ => false,
            },
            _ => false,
        }
    }

    fn is_nonzero_float_bits(
        &self,
        bits: V,
        float_ty: Ty,
        depth: u32,
        guard: Option<Guard>,
    ) -> bool {
        if let Some((w, k)) = self.int_k(bits) {
            let f = f32::from_bits(k as u32);
            return w == 32 && f.is_finite() && f.abs() >= 1e-18;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(j) = bits else { return false };
        match self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y) if self.type_of(y) == float_ty => {
                self.is_nonzero_float_g(y, next, guard)
            }
            Op::Select(c, a, b) => {
                let ga = Some(Guard {
                    cond: c,
                    want: true,
                });
                let gb = Some(Guard {
                    cond: c,
                    want: false,
                });
                (self.is_nonzero_float_bits(a, float_ty, next, guard)
                    || self.is_nonzero_float_bits(a, float_ty, next, ga))
                    && (self.is_nonzero_float_bits(b, float_ty, next, guard)
                        || self.is_nonzero_float_bits(b, float_ty, next, gb))
            }
            Op::Bin(Bin::Xor | Bin::Or, a, b) => {
                // Only the sign bit (or nothing) changes.
                let sign_only = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| k == 0 || k == 0x8000_0000)
                };
                if sign_only(a) {
                    self.is_nonzero_float_bits(b, float_ty, next, guard)
                } else if sign_only(b) {
                    self.is_nonzero_float_bits(a, float_ty, next, guard)
                } else {
                    false
                }
            }
            Op::Bin(Bin::And, a, b) => {
                let abs_mask = |u: V| self.int_k(u).is_some_and(|(_, k)| k == 0x7fff_ffff);
                if abs_mask(a) {
                    self.is_nonzero_float_bits(b, float_ty, next, guard)
                } else if abs_mask(b) {
                    self.is_nonzero_float_bits(a, float_ty, next, guard)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// `neg` is `-mag` (`Sub(±0.0, mag)`).
    fn is_negation_of(&self, neg: V, mag: V, guard: Option<Guard>) -> bool {
        let pn = self.peel_guarded_float(neg, guard);
        let V::Inst(ni) = pn else { return false };
        matches!(
            self.insts[ni as usize].op,
            Op::Bin(Bin::Sub, z, y) if self.float_k(z) == Some(0.0) && self.same_float_val_g(y, mag, guard)
        )
    }

    /// A radius `r` with `kc - x * x >= min_val` (as f32 computes it) for every
    /// `|x| <= r`, two ulps inside the exact one.
    fn safe_neg_sq_radius(kc: f32, min_val: f32) -> Option<f32> {
        let diff = f64::from(kc) - f64::from(min_val);
        if !diff.is_finite() || diff < 0.0 {
            return None;
        }
        let mut r = diff.sqrt() as f32;
        if !r.is_finite() {
            return None;
        }
        while r > 0.0 && f64::from(r) * f64::from(r) > diff {
            r = r.next_down();
        }
        let r = r.next_down().next_down();
        (r > 0.0).then_some(r)
    }

    /// `v >= 0.0` (or `v` is NaN).
    fn is_nonneg_float_g(&self, v: V, depth: u32, guard: Option<Guard>) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k >= 0.0;
        }
        if self.guard_implies_rel(guard, v, GuardReq::NonNeg) {
            return true;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = v else { return false };
        let nonneg = |x: V| self.is_nonneg_float_g(x, next, guard);
        let nonpos = |x: V| self.is_upper_bounded_le_g(x, 0.0, next, guard);
        match self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, _) => true,
            // The bits of `x & k` with the sign bit of `k` clear.
            Op::Cast(Cast::Bitcast, x) => {
                let V::Inst(xi) = x else { return false };
                match self.insts[xi as usize].op {
                    Op::Bin(Bin::And, a, b) => {
                        self.int_k(a).is_some_and(|(_, k)| k & 0x8000_0000 == 0)
                            || self.int_k(b).is_some_and(|(_, k)| k & 0x8000_0000 == 0)
                    }
                    _ => false,
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                self.same_float_val_g(a, b, guard)
                    || (nonneg(a) && nonneg(b))
                    || (nonpos(a) && nonpos(b))
            }
            Op::Bin(Bin::Add, a, b) => nonneg(a) && nonneg(b),
            Op::Bin(Bin::Sub, a, b) => {
                if let Some(k) = self.float_k(a).filter(|k| k.is_finite()) {
                    if self.is_upper_bounded_le_g(b, k, next, guard) {
                        return true;
                    }
                    if let V::Inst(bi) = self.peel_guarded_float(b, guard)
                        && let Op::Bin(Bin::Mul, x, y) = self.insts[bi as usize].op
                        && self.same_float_val_g(x, y, guard)
                        && let Some(r) = Self::safe_neg_sq_radius(k, 0.0)
                    {
                        return self.is_lower_bounded_ge_g(x, -r, next, guard)
                            && self.is_upper_bounded_le_g(x, r, next, guard);
                    }
                    false
                } else {
                    nonneg(a) && nonpos(b)
                }
            }
            Op::Bin(Bin::SDiv, a, b) => {
                nonneg(a) && self.is_lower_bounded_ge_g(b, 1e-30, next, guard)
            }
            Op::Select(c, a, b) => match guard {
                Some(g) if g.cond == c => nonneg(if g.want { a } else { b }),
                _ => nonneg(a) && nonneg(b),
            },
            Op::Call(..) => match self.flm_dx(i) {
                // FAbs, Saturate, Exp, Frc, Sqrt, Rsqrt.
                Some((6 | 7 | 21 | 22 | 24 | 25, [_])) => true,
                // FMax(a, b) >= a when `a` is not NaN.
                Some((35, [a, b])) => {
                    (nonneg(*a) && self.flm3_not_nan(*a, 4))
                        || (nonneg(*b) && self.flm3_not_nan(*b, 4))
                }
                Some((36, [a, b])) => nonneg(*a) && nonneg(*b),
                Some((46, [a, b, c])) => {
                    let prod_nonneg = self.same_float_val_g(*a, *b, guard)
                        || (nonneg(*a) && nonneg(*b))
                        || (nonpos(*a) && nonpos(*b));
                    if prod_nonneg && nonneg(*c) {
                        return true;
                    }
                    if let Some(kc) = self.float_k(*c).filter(|k| k.is_finite() && *k >= 0.0)
                        && let Some(r) = Self::safe_neg_sq_radius(kc, 0.0)
                    {
                        let mag = if self.is_negation_of(*a, *b, guard) {
                            Some(*b)
                        } else if self.is_negation_of(*b, *a, guard) {
                            Some(*a)
                        } else {
                            None
                        };
                        if let Some(m) = mag {
                            return self.is_lower_bounded_ge_g(m, -r, next, guard)
                                && self.is_upper_bounded_le_g(m, r, next, guard);
                        }
                    }
                    false
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// `v <= max_val` (or `v` is NaN).
    fn is_upper_bounded_le_g(&self, v: V, max_val: f32, depth: u32, guard: Option<Guard>) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k <= max_val;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = v else { return false };
        let max = f64::from(max_val);
        let le = |x: V, lim: Option<f32>| {
            lim.is_some_and(|l| self.is_upper_bounded_le_g(x, l, next, guard))
        };
        let ge = |x: V, lim: Option<f32>| {
            lim.is_some_and(|l| self.is_lower_bounded_ge_g(x, l, next, guard))
        };
        let k = |x: V| self.float_k(x).filter(|k| k.is_finite());
        let nonneg = |x: V| self.is_nonneg_float_g(x, next, guard);
        let nonpos = |x: V| self.is_upper_bounded_le_g(x, 0.0, next, guard);
        match self.insts[i as usize].op {
            Op::Bin(Bin::Sub, a, b) => {
                if let Some(kb) = k(b)
                    && le(a, down(max + f64::from(kb)))
                {
                    return true;
                }
                if let Some(ka) = k(a)
                    && ge(b, up(f64::from(ka) - max))
                {
                    return true;
                }
                self.is_upper_bounded_le_g(a, max_val, next, guard) && nonneg(b)
            }
            Op::Bin(Bin::Add, a, b) => {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(ky) = k(y)
                        && le(x, down(max - f64::from(ky)))
                    {
                        return true;
                    }
                }
                (self.is_upper_bounded_le_g(a, max_val, next, guard) && nonpos(b))
                    || (self.is_upper_bounded_le_g(b, max_val, next, guard) && nonpos(a))
            }
            Op::Bin(Bin::Mul, a, b) => {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(kx) = k(x).filter(|k| *k != 0.0) {
                        let q = max / f64::from(kx);
                        return if kx > 0.0 {
                            le(y, down(q))
                        } else {
                            ge(y, up(q))
                        };
                    }
                }
                max_val >= 0.0 && ((nonpos(a) && nonneg(b)) || (nonpos(b) && nonneg(a)))
            }
            Op::Select(c, a, b) => match guard {
                Some(g) if g.cond == c => {
                    self.is_upper_bounded_le_g(if g.want { a } else { b }, max_val, next, guard)
                }
                _ => {
                    self.is_upper_bounded_le_g(a, max_val, next, guard)
                        && self.is_upper_bounded_le_g(b, max_val, next, guard)
                }
            },
            Op::Call(..) => match self.flm_dx(i) {
                // Saturate, Cos, Sin, Frc: at most 1.
                Some((7 | 12 | 13 | 22, [_])) => max_val >= 1.0,
                // FMin(a, b) <= a when `a` is not NaN.
                Some((36, [a, b])) => {
                    (self.is_upper_bounded_le_g(*a, max_val, next, guard)
                        && self.flm3_not_nan(*a, 4))
                        || (self.is_upper_bounded_le_g(*b, max_val, next, guard)
                            && self.flm3_not_nan(*b, 4))
                }
                Some((35, [a, b])) => {
                    self.is_upper_bounded_le_g(*a, max_val, next, guard)
                        && self.is_upper_bounded_le_g(*b, max_val, next, guard)
                }
                Some((46, [a, b, c])) => {
                    let prod_nonpos = (nonpos(*a) && nonneg(*b)) || (nonpos(*b) && nonneg(*a));
                    prod_nonpos && self.is_upper_bounded_le_g(*c, max_val, next, guard)
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// `v >= min_val` (or `v` is NaN).
    fn is_lower_bounded_ge_g(&self, v: V, min_val: f32, depth: u32, guard: Option<Guard>) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k >= min_val;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        if min_val <= 0.0 && self.is_nonneg_float_g(v, next, guard) {
            return true;
        }
        let V::Inst(i) = v else { return false };
        let min = f64::from(min_val);
        let le = |x: V, lim: Option<f32>| {
            lim.is_some_and(|l| self.is_upper_bounded_le_g(x, l, next, guard))
        };
        let ge = |x: V, lim: Option<f32>| {
            lim.is_some_and(|l| self.is_lower_bounded_ge_g(x, l, next, guard))
        };
        let k = |x: V| self.float_k(x).filter(|k| k.is_finite());
        let nonneg = |x: V| self.is_nonneg_float_g(x, next, guard);
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(ky) = k(y)
                        && ge(x, up(min - f64::from(ky)))
                    {
                        return true;
                    }
                }
                (self.is_lower_bounded_ge_g(a, min_val, next, guard) && nonneg(b))
                    || (self.is_lower_bounded_ge_g(b, min_val, next, guard) && nonneg(a))
            }
            Op::Bin(Bin::Sub, a, b) => {
                if let Some(kb) = k(b)
                    && ge(a, up(min + f64::from(kb)))
                {
                    return true;
                }
                if let Some(ka) = k(a) {
                    if le(b, down(f64::from(ka) - min)) {
                        return true;
                    }
                    if let Some(r) = Self::safe_neg_sq_radius(ka, min_val)
                        && let V::Inst(bi) = self.peel_guarded_float(b, guard)
                        && let Op::Bin(Bin::Mul, x, y) = self.insts[bi as usize].op
                        && self.same_float_val_g(x, y, guard)
                        && self.is_lower_bounded_ge_g(x, -r, next, guard)
                        && self.is_upper_bounded_le_g(x, r, next, guard)
                    {
                        return true;
                    }
                }
                self.is_lower_bounded_ge_g(a, min_val, next, guard)
                    && self.is_upper_bounded_le_g(b, 0.0, next, guard)
            }
            Op::Bin(Bin::Mul, a, b) => {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(kx) = k(x).filter(|k| *k != 0.0) {
                        let q = min / f64::from(kx);
                        return if kx > 0.0 {
                            ge(y, up(q))
                        } else {
                            le(y, down(q))
                        };
                    }
                }
                if min_val > 0.0 {
                    let root = up(min.sqrt());
                    ge(a, root) && ge(b, root)
                } else {
                    false
                }
            }
            Op::Bin(Bin::SDiv, a, b) if min_val > 0.0 => {
                if let Some(ka) = k(a).filter(|k| *k > 0.0)
                    && let Some(max_b) = down(f64::from(ka) / min).filter(|m| *m > 0.0)
                {
                    return self.is_lower_bounded_ge_g(b, 1e-30, next, guard)
                        && self.is_upper_bounded_le_g(b, max_b, next, guard);
                }
                false
            }
            Op::Select(c, a, b) => match guard {
                Some(g) if g.cond == c => {
                    self.is_lower_bounded_ge_g(if g.want { a } else { b }, min_val, next, guard)
                }
                _ => {
                    self.is_lower_bounded_ge_g(a, min_val, next, guard)
                        && self.is_lower_bounded_ge_g(b, min_val, next, guard)
                }
            },
            Op::Call(..) => match self.flm_dx(i) {
                // Cos, Sin: at least -1.
                Some((12 | 13, [_])) => min_val <= -1.0,
                // FMax(a, b) >= a when `a` is not NaN.
                Some((35, [a, b])) => {
                    (self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                        && self.flm3_not_nan(*a, 4))
                        || (self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                            && self.flm3_not_nan(*b, 4))
                }
                Some((36, [a, b])) => {
                    self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                        && self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                }
                Some((24, [x])) if min_val > 0.0 => ge(*x, up(min * min)),
                Some((46, [a, b, c])) => {
                    let nonpos = |x: V| self.is_upper_bounded_le_g(x, 0.0, next, guard);
                    let prod_nonneg = self.same_float_val_g(*a, *b, guard)
                        || (nonneg(*a) && nonneg(*b))
                        || (nonpos(*a) && nonpos(*b));
                    if prod_nonneg && self.is_lower_bounded_ge_g(*c, min_val, next, guard) {
                        return true;
                    }
                    if let Some(kc) = k(*c)
                        && let Some(r) = Self::safe_neg_sq_radius(kc, min_val)
                    {
                        let mag = if self.is_negation_of(*a, *b, guard) {
                            Some(*b)
                        } else if self.is_negation_of(*b, *a, guard) {
                            Some(*a)
                        } else {
                            None
                        };
                        if let Some(m) = mag {
                            return self.is_lower_bounded_ge_g(m, -r, next, guard)
                                && self.is_upper_bounded_le_g(m, r, next, guard);
                        }
                    }
                    false
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Checks both arms of `Select(c, a, b)` (when `guard` does not pick one):
    /// each under `guard`, and an arm that looks tainted once more under the
    /// select's own condition, rolling the speculative visit back.
    #[allow(clippy::too_many_arguments)]
    fn select_arms_tainted(
        c: V,
        a: V,
        b: V,
        next: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
        mut check_arm: impl FnMut(V, u32, Option<Guard>, &mut NonfiniteVisit) -> bool,
    ) -> bool {
        let mut arm_ok = |arm: V, want: bool| -> bool {
            let mark = visit.mark();
            if !check_arm(arm, next, guard, visit) {
                return true;
            }
            visit.rollback(mark);
            if !matches!(c, V::Inst(_)) || visit.refines >= NonfiniteVisit::MAX_REFINES {
                return false;
            }
            let refined = Some(Guard { cond: c, want });
            if refined == guard {
                return false;
            }
            visit.refines += 1;
            let mark2 = visit.mark();
            if !check_arm(arm, next, refined, visit) {
                return true;
            }
            visit.rollback(mark2);
            false
        };
        !(arm_ok(a, true) && arm_ok(b, false))
    }

    /// Whether float `v` may be NaN or an infinity on the lanes `guard` holds
    /// for. Sources: every value the program reads, non-finite constants,
    /// arithmetic not bounded by [`Self::exp_bounds`] (beyond negation, a
    /// product with a factor of magnitude at most 1, and a quotient by a
    /// divisor of magnitude at least 1), and sqrt / rsqrt / log / exp outside
    /// a proven domain.
    #[allow(dead_code)]
    pub(crate) fn may_produce_nonfinite(&self, v: V, depth: u32, guard: Option<V>) -> bool {
        let bounds = self.exp_bounds();
        let mut visit = NonfiniteVisit::new();
        let guard = guard.map(|cond| Guard { cond, want: true });
        self.flm3_tainted(v, depth, guard, &bounds, &mut visit)
    }

    fn flm3_taint_with(&self, v: V, guard: Option<Guard>, bounds: &[Option<ExpBound>]) -> bool {
        let mut visit = NonfiniteVisit::new();
        self.flm3_tainted(v, 64, guard, bounds, &mut visit)
    }

    fn flm3_tainted(
        &self,
        v: V,
        depth: u32,
        guard: Option<Guard>,
        st: &[Option<ExpBound>],
        visit: &mut NonfiniteVisit,
    ) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_finite();
        }
        let V::Inst(i) = v else { return true };
        if self.bounded_finite(v, st) {
            return false;
        }
        match visit.enter(0, guard, i) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        let float = self.flm_is_f32(self.insts[i as usize].ty);
        let t = |x: V, g: Option<Guard>, visit: &mut NonfiniteVisit| {
            self.flm3_tainted(x, next, g, st, visit)
        };
        let unit = |x: V| {
            self.is_upper_bounded_le_g(x, 1.0, 6, guard)
                && self.is_lower_bounded_ge_g(x, -1.0, 6, guard)
        };
        match self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => false,
            Op::Cast(Cast::Bitcast, x) if self.int_bits(self.type_of(x)) == Some(32) => {
                self.flm3_tainted_bits(x, self.type_of(v), next, guard, st, visit)
            }
            Op::Bin(Bin::Sub, z, y) if float && self.float_k(z) == Some(0.0) => t(y, guard, visit),
            Op::Bin(Bin::Mul | Bin::ExactMul, a, b) if float => {
                !(unit(a) || unit(b)) || t(a, guard, visit) || t(b, guard, visit)
            }
            Op::Bin(Bin::SDiv, a, b) if float => {
                !self.is_abs_lower_bounded_ge(b, 1.0, guard)
                    || t(a, guard, visit)
                    || t(b, guard, visit)
            }
            Op::Select(c, a, b) => match guard {
                Some(g) if g.cond == c => t(if g.want { a } else { b }, guard, visit),
                _ => Self::select_arms_tainted(c, a, b, next, guard, visit, |arm, d, g, vis| {
                    self.flm3_tainted(arm, d, g, st, vis)
                }),
            },
            // A join may carry another iteration's value, where `guard` need not hold.
            Op::Phi(ref inc) => inc.iter().any(|&(x, _)| x != v && t(x, None, visit)),
            Op::Call(..) => match self.flm_dx(i) {
                Some((7, [_])) => false,
                Some((24, [x])) => !self.is_nonneg_float_g(*x, 6, guard) || t(*x, guard, visit),
                Some((23 | 25, [x])) => {
                    !self.is_lower_bounded_ge_g(*x, f32::MIN_POSITIVE, 6, guard)
                        || t(*x, guard, visit)
                }
                Some((21, [x])) => {
                    !self.is_upper_bounded_le_g(*x, 127.0, 6, guard) || t(*x, guard, visit)
                }
                Some((6 | 12 | 13 | 22 | 26..=29, [x])) => t(*x, guard, visit),
                Some((35 | 36, [a, b])) => t(*a, guard, visit) || t(*b, guard, visit),
                // Another lane's value: `guard` says nothing of that lane.
                Some((117 | 118 | 122 | 123, [x, ..])) => t(*x, None, visit),
                Some((131, [x])) => self.flm3_tainted_f16(*x, next, guard, st, visit),
                _ => true,
            },
            _ => true,
        }
    }

    /// [`Self::flm3_tainted`] for the f32 bits held in an i32.
    fn flm3_tainted_bits(
        &self,
        bits: V,
        float_ty: Ty,
        depth: u32,
        guard: Option<Guard>,
        st: &[Option<ExpBound>],
        visit: &mut NonfiniteVisit,
    ) -> bool {
        let finite_k = |k: u64| (k & 0x7f80_0000) != 0x7f80_0000;
        if let Some((w, k)) = self.int_k(bits) {
            return w != 32 || !finite_k(k);
        }
        let V::Inst(j) = bits else { return true };
        match visit.enter(1, guard, j) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        let tb = |x: V, g: Option<Guard>, visit: &mut NonfiniteVisit| {
            self.flm3_tainted_bits(x, float_ty, next, g, st, visit)
        };
        match self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y) if self.type_of(y) == float_ty => {
                self.flm3_tainted(y, next, guard, st, visit)
            }
            Op::Select(c, a, b) => match guard {
                Some(g) if g.cond == c => tb(if g.want { a } else { b }, guard, visit),
                _ => Self::select_arms_tainted(c, a, b, next, guard, visit, |arm, d, g, vis| {
                    self.flm3_tainted_bits(arm, float_ty, d, g, st, vis)
                }),
            },
            Op::Phi(ref inc) => inc.iter().any(|&(u, _)| u != bits && tb(u, None, visit)),
            Op::Bin(Bin::And, a, b) => match (self.int_k(a), self.int_k(b)) {
                (Some((_, x)), Some((_, y))) => !finite_k(x & y),
                // `deccb2f`: a mask clearing an exponent bit.
                (_, Some((_, k))) | (Some((_, k)), _) if finite_k(k) => false,
                // Clearing bits cannot make an exponent all ones.
                (_, Some(_)) => tb(a, guard, visit),
                (Some(_), _) => tb(b, guard, visit),
                (None, None) => tb(a, guard, visit) && tb(b, guard, visit),
            },
            Op::Bin(Bin::Xor | Bin::Or, a, b) => {
                let sign_only = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| k == 0 || k == 0x8000_0000)
                };
                if sign_only(a) {
                    tb(b, guard, visit)
                } else if sign_only(b) {
                    tb(a, guard, visit)
                } else {
                    true
                }
            }
            Op::Call(..) => match self.flm_dx(j) {
                Some((117 | 118 | 122 | 123, [x, ..])) => tb(*x, None, visit),
                _ => true,
            },
            _ => true,
        }
    }

    /// [`Self::flm3_tainted`] for f16 bits in the low half of an i32.
    fn flm3_tainted_f16(
        &self,
        bits: V,
        depth: u32,
        guard: Option<Guard>,
        st: &[Option<ExpBound>],
        visit: &mut NonfiniteVisit,
    ) -> bool {
        let finite_k = |k: u64| (k & 0x7c00) != 0x7c00;
        if let Some((_, k)) = self.int_k(bits) {
            return !finite_k(k);
        }
        let V::Inst(j) = bits else { return true };
        match visit.enter(2, guard, j) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        let th = |x: V, g: Option<Guard>, visit: &mut NonfiniteVisit| {
            self.flm3_tainted_f16(x, next, g, st, visit)
        };
        match self.insts[j as usize].op {
            Op::Select(c, a, b) => match guard {
                Some(g) if g.cond == c => th(if g.want { a } else { b }, guard, visit),
                _ => Self::select_arms_tainted(c, a, b, next, guard, visit, |arm, d, g, vis| {
                    self.flm3_tainted_f16(arm, d, g, st, vis)
                }),
            },
            Op::Phi(ref inc) => inc.iter().any(|&(u, _)| u != bits && th(u, None, visit)),
            Op::Bin(Bin::And, a, b) => match (self.int_k(a), self.int_k(b)) {
                (Some((_, x)), Some((_, y))) => !finite_k(x & y),
                (_, Some((_, k))) | (Some((_, k)), _) if finite_k(k) => false,
                (_, Some(_)) => th(a, guard, visit),
                (Some(_), _) => th(b, guard, visit),
                (None, None) => th(a, guard, visit) && th(b, guard, visit),
            },
            Op::Call(..) => match self.flm_dx(j) {
                // LegacyF32ToF16 of |x| <= 2^15: a finite half.
                Some((130, [x])) => !self
                    .exp_bound(*x, st)
                    .magnitude_exp()
                    .is_some_and(|e| e <= 15),
                Some((117 | 118 | 122 | 123, [x, ..])) => th(*x, None, visit),
                _ => true,
            },
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::flm_bounds::testkit::{Kit, assert_same, fmads, guards, run};
    use super::*;

    /// Runs the guard pass alone in the mode the entry point runs it.
    fn sound(m: &mut Module) -> bool {
        m.simplify_legacy_mul_guards(true, true).0
    }

    /// `legacy(a, b)` stored as it is (the sign of its zero is visible).
    fn stored_product(make: impl FnOnce(&mut Kit) -> (V, V)) -> Module {
        let mut s = Kit::new();
        let (a, b) = make(&mut s);
        let p = s.legacy(a, b);
        s.output(0, p);
        s.finish()
    }

    /// `[1, 2]` and `[0.5, 4]`: finite and never zero, whatever is read.
    fn never_zero_factors(s: &mut Kit) -> (V, V) {
        let (x, y) = (s.input(0), s.input(1));
        let sat = s.saturate(x);
        let one = s.k(1.0);
        let a = s.bin(Bin::Add, sat, one);
        let b = s.clamp(y, 0.5, 4.0);
        (a, b)
    }

    #[test]
    fn finite_nonzero_factors_lose_the_guard_bit_exactly() {
        let reference = stored_product(never_zero_factors);
        let mut m = stored_product(never_zero_factors);
        assert!(sound(&mut m));
        assert_eq!(guards(&m), 0);
        assert_same(&m, &reference);
    }

    #[test]
    fn a_factor_the_program_reads_keeps_the_guard() {
        type Make = fn(&mut Kit) -> V;
        let reads: [Make; 3] = [|s| s.input(0), |s| s.buffer(0), |s| s.texel(0)];
        for (n, read) in reads.into_iter().enumerate() {
            let make = |s: &mut Kit| {
                let a = read(s);
                let y = s.input(1);
                let b = s.clamp(y, 0.5, 4.0);
                (a, b)
            };
            let reference = stored_product(make);
            // inf * 0.5 is inf; the console gives +0 only for a zero factor.
            assert_eq!(run(&reference, &[0.0, 1.0, 0.0]), vec![0], "read {n}");
            for (sound_mode, zero_sign) in
                [(true, true), (true, false), (false, true), (false, false)]
            {
                let mut m = stored_product(make);
                m.simplify_legacy_mul_guards(sound_mode, zero_sign);
                if zero_sign {
                    assert_eq!(guards(&m), 1, "read {n} sound={sound_mode}");
                    assert_same(&m, &reference);
                }
            }
            // Without the sign of zero, a read infinity still keeps the guard:
            // inf * 0 must stay 0, never NaN.
            let make_zero = |s: &mut Kit| {
                let a = read(s);
                let y = s.input(1);
                let b = s.saturate(y);
                (a, b)
            };
            let mut m = stored_product(make_zero);
            m.simplify_legacy_mul_guards(false, false);
            assert_eq!(guards(&m), 1, "read {n}");
        }
    }

    #[test]
    fn a_factor_that_may_be_zero_keeps_the_guard_in_sign_exact_mode() {
        let make = |s: &mut Kit| {
            let (x, y) = (s.input(0), s.input(1));
            let neg = s.k(-3.0);
            let sat = s.saturate(x);
            let a = s.bin(Bin::Mul, sat, neg);
            let b = s.saturate(y);
            (a, b)
        };
        let reference = stored_product(make);
        // -3 * 0 is -0.0 as a plain product, +0.0 as the console's.
        assert_eq!(run(&reference, &[1.0, 0.0, 0.0]), vec![0]);
        let mut m = stored_product(make);
        assert!(!sound(&mut m));
        assert_eq!(guards(&m), 1);
        // Without the sign of zero both finite factors give the plain product.
        let mut lax = stored_product(make);
        assert!(lax.simplify_legacy_mul_guards(true, false).0);
        assert_eq!(guards(&lax), 0);
        assert_eq!(run(&lax, &[1.0, 0.0, 0.0]), vec![0x8000_0000]);
    }

    #[test]
    fn a_square_never_needs_the_guard() {
        let make = |s: &mut Kit| {
            let x = s.input(0);
            (x, x)
        };
        let reference = stored_product(make);
        let mut m = stored_product(make);
        assert!(sound(&mut m));
        assert_eq!(guards(&m), 0);
        assert_same(&m, &reference);
    }

    #[test]
    fn a_select_on_another_condition_is_not_a_guard() {
        let mut s = Kit::new();
        let (x, y, z) = (s.input(0), s.input(1), s.input(2));
        let (a, b) = (s.saturate(x), s.saturate(y));
        let one = s.k(1.0);
        let (a, b) = (s.bin(Bin::Add, a, one), s.bin(Bin::Add, b, one));
        let product = s.bin(Bin::Mul, a, b);
        let zero = s.k(0.0);
        let other = s.m.cmp(s.b, pred::OEQ, z, zero);
        let r = s.m.select(s.b, other, zero, product);
        s.output(0, r);
        let mut m = s.finish();
        assert!(!sound(&mut m));
        assert_eq!(guards(&m), 1);
    }

    #[test]
    fn overflowing_or_growing_factors_are_not_finite() {
        // saturate(x) * 1e15 cubed may overflow.
        let cube = |s: &mut Kit| {
            let (x, y) = (s.input(0), s.input(1));
            let sat = s.saturate(x);
            let scale = s.k(1e15);
            let one = s.k(1.0);
            let lifted = s.bin(Bin::Add, sat, one);
            let big = s.bin(Bin::Mul, lifted, scale);
            let sq = s.bin(Bin::Mul, big, big);
            let a = s.bin(Bin::Mul, sq, big);
            let b = s.clamp(y, 0.5, 4.0);
            (a, b)
        };
        let reference = stored_product(cube);
        let mut m = stored_product(cube);
        sound(&mut m);
        assert_eq!(guards(&m), 1);
        assert_same(&m, &reference);
    }

    #[test]
    fn a_dominating_branch_proves_a_factor_nonzero() {
        let build = |threshold: f32| {
            let mut s = Kit::new();
            let (x, y) = (s.input(0), s.input(1));
            let a = s.clamp(x, -4.0, 4.0);
            let b = s.clamp(y, 0.5, 4.0);
            let k = s.k(threshold);
            let big = s.m.cmp(s.b, pred::OGT, a, k);
            let (entry, then, done) = (s.b, s.m.new_block(), s.m.new_block());
            s.m.terminate(entry, Term::CondBr(big, then, done));
            s.b = then;
            let p = s.legacy(a, b);
            s.output(0, p);
            s.m.terminate(then, Term::Br(done));
            s.b = done;
            s.finish()
        };
        // a > 0.25 on that side: never zero.
        let reference = build(0.25);
        let mut m = build(0.25);
        assert!(sound(&mut m));
        assert_eq!(guards(&m), 0);
        assert_same(&m, &reference);
        // a > -1 admits a zero.
        let mut m = build(-1.0);
        assert!(!sound(&mut m));
        assert_eq!(guards(&m), 1);
    }

    #[test]
    fn freed_products_fuse_into_fmad_under_cocaines_switches() {
        let build = |fast: bool| {
            let mut s = Kit::new();
            let (a, b) = never_zero_factors(&mut s);
            let z = s.input(2);
            let c = s.clamp(z, 0.5, 2.0);
            let p = s.legacy(a, b);
            let r = s.bin(Bin::Add, p, c);
            s.output(0, r);
            s.m.set_fast_fp(fast);
            s.m.set_allow_fmad_contract(fast);
            s.finish()
        };
        for fast in [true, false] {
            let reference = build(fast);
            let mut m = build(fast);
            let (changed, freed) = m.simplify_legacy_mul_guards(true, true);
            assert!(changed);
            assert_eq!(m.fuse_fmad_candidates(&freed), fast);
            assert_eq!((guards(&m), fmads(&m)), (0, usize::from(fast)));
            assert_same(&m, &reference);
        }
    }

    #[test]
    fn the_entry_point_runs_everything_and_the_switch_turns_it_off() {
        let build = || {
            let mut s = Kit::new();
            let (a, b) = never_zero_factors(&mut s);
            let z = s.input(2);
            let c = s.clamp(z, 0.5, 2.0);
            let p = s.legacy(a, b);
            let r = s.bin(Bin::Add, p, c);
            s.output(0, r);
            // A read factor: its guard stays.
            let w = s.buffer(1);
            let q = s.legacy(w, b);
            s.output(1, q);
            s.finish()
        };
        let reference = build();
        let mut off = build();
        assert!(!off.run_flm3_passes_with(false));
        assert_eq!((guards(&off), fmads(&off)), (2, 0));
        assert_eq!(off.inst_count(), reference.inst_count());
        let mut on = build();
        assert!(on.run_flm3_passes_with(true));
        assert_eq!((guards(&on), fmads(&on)), (1, 1));
        assert_same(&on, &reference);
    }

    #[test]
    fn the_switch_is_on_unless_set_off() {
        assert!(flm3_switch(None));
        assert!(flm3_switch(Some("1")));
        for off in ["0", "off", "OFF", "false", " False "] {
            assert!(!flm3_switch(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn taint_follows_reads_domains_and_guards() {
        let mut s = Kit::new();
        let (x, y) = (s.input(0), s.input(1));
        let sat = s.saturate(x);
        let floor = s.k(1e-4);
        let positive = s.fmax(sat, floor);
        let r = s.rsqrt(positive);
        let scaled = s.bin(Bin::Mul, sat, r);
        let raw = s.rsqrt(sat);
        let c = s.clamp(y, -2.0, 2.0);
        let root = s.sqrt(c);
        let zero = s.k(0.0);
        let pos = s.m.cmp(s.b, pred::OGE, c, zero);
        let guarded_root = s.m.select(s.b, pos, root, zero);
        for v in [scaled, raw, guarded_root, x] {
            s.output(0, v);
        }
        let m = s.finish();
        assert!(m.may_produce_nonfinite(x, 64, None), "an input");
        assert!(
            !m.may_produce_nonfinite(r, 64, None),
            "rsqrt(max(saturate(x), 1e-4))"
        );
        assert!(
            !m.may_produce_nonfinite(scaled, 64, None),
            "a unit factor times a finite one"
        );
        assert!(
            m.may_produce_nonfinite(raw, 64, None),
            "rsqrt(0) is infinite"
        );
        assert!(
            m.may_produce_nonfinite(root, 64, None),
            "sqrt of a negative"
        );
        assert!(
            !m.may_produce_nonfinite(guarded_root, 64, None),
            "the select takes it only for c >= 0"
        );
    }

    #[test]
    fn rounding_margins_keep_bound_proofs_honest() {
        // max(x, 1) - 1 is 0 for x <= 1, though 1e-18 + 1 rounds to 1.
        let mut s = Kit::new();
        let (x, y) = (s.input(0), s.input(1));
        let one = s.k(1.0);
        let floor = s.fmax(x, one);
        let a = s.bin(Bin::Sub, floor, one);
        let b = s.clamp(y, 0.5, 4.0);
        let p = s.legacy(a, b);
        s.output(0, p);
        let m = s.finish();
        assert!(!m.is_nonzero_float_g(a, 6, None));
        assert!(!m.is_lower_bounded_ge_g(a, 1e-18, 6, None));
        // max(NaN-able, 1) is not a bound: max(sqrt(-1), 0.5) is 0.5.
        let mut s = Kit::new();
        let x = s.input(0);
        let c = s.clamp(x, -1.0, 4.0);
        let root = s.sqrt(c);
        let half = s.k(0.5);
        let one = s.k(1.0);
        let lifted = s.bin(Bin::Add, root, one);
        let mx = s.fmax(lifted, half);
        s.output(0, mx);
        let m = s.finish();
        assert!(!m.is_lower_bounded_ge_g(mx, 1.0, 6, None));
        assert!(m.is_lower_bounded_ge_g(mx, 0.5, 6, None));
    }
}
