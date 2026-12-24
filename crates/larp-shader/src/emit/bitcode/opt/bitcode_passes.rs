//! Exact DXIL integer, guarded-select and register-join passes. Ported from
//! larp-more-better v0.6.3 `opt/bitcode_passes.rs` (GPL-3.0-or-later) onto
//! Tequila's in-tree versions, which already track several guards per use,
//! acyclic joins, heap-view offsets and aligned phis:
//!
//! - [`Module::simplify_integer`]: unsigned address range analysis
//!   ([`Module::unsigned_max`], [`Module::add_cannot_wrap`],
//!   [`Module::low_bits_zero`]) removes redundant `UMin`/`UMax`, wrap
//!   compares, bit masks and cast chains. v0.6.3 keeps an inner clamp that is
//!   tighter than the outer one.
//! - [`Module::remove_guarded_selects`]: backward demand propagation across
//!   pure lane-local ALU drops per-lane register selects whose other side no
//!   demanded lane reads. Nothing is moved or speculated: the kept side was
//!   already computed for every lane. A value that metadata names is
//!   demanded everywhere.
//! - [`Module::retype_float_joins`]: connected `i32` phis and selects that
//!   carry float bits, and whose outside uses bitcast back to `f32`, become
//!   `f32` (no `i32` register copies across joins). The replaced casts leave
//!   the body at once.
//! - [`Module::strip_redundant_u32_clamps`] (v0.6.3 lever 10 `u32_range`): a
//!   monotone, whole-function unsigned upper-bound lattice (loop-carried
//!   values included) removes `UMin(x, K)` clamps that can never act.
//!
//! - Wave 11C known bits ([`Module::known_bits`], ported from
//!   tequila-smooth v0.4.0 `LARP_W11C_DXIL_OPT`, GPL-3.0-or-later): integer
//!   operations and compares whose known-zero/known-one bits decide them, and
//!   `UMin` clamps whose known-zero high bits prove them inactive, inside
//!   [`Module::simplify_integer`] and [`Module::strip_redundant_u32_clamps`].
//!   The lattice also follows arithmetic shifts, sign extension, the low bits
//!   of products and of `IMad`/`UMad`, and `Ubfe` fields at a constant
//!   offset, and decides signed compares whose operands' sign bits are known
//!   (each rule exact, as LLVM's `computeKnownBits` has it).
//!
//! `LARP_BITCODE_PASSES` (default on; `0`, `off`, `false` or `no` turns all
//! four off, the known-bits folds included). `LARP_W11C_DXIL_OPT` (default
//! on) turns the known-bits folds alone off.

use std::cell::Cell;

use super::*;

thread_local! {
    static PASSES_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// A switch that is on unless `0`, `off`, `false` or `no`.
pub(super) fn switch_default_on(value: Option<&str>) -> bool {
    value.is_none_or(|v| {
        !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// A switch that is off unless `1`, `on`, `true` or `yes`.
pub(super) fn switch_opt_in(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `LARP_BITCODE_PASSES` (default on).
pub(crate) fn bitcode_passes_enabled() -> bool {
    if let Some(on) = PASSES_OVERRIDE.with(Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_default_on(std::env::var("LARP_BITCODE_PASSES").ok().as_deref()))
}

/// Runs `f` with [`bitcode_passes_enabled`] forced on this thread.
#[cfg(test)]
pub(super) fn with_bitcode_passes<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            PASSES_OVERRIDE.with(|o| o.set(self.0));
        }
    }
    let _reset = Reset(PASSES_OVERRIDE.with(|o| o.replace(Some(on))));
    f()
}

/// Upper bound of a value of at most 32 bits in the [`Module::u32_upper_bounds`] lattice.
fn bound_of(m: &Module, v: V, hi: &[u32]) -> u32 {
    if let Some((_, k)) = m.int_k(v) {
        return (k & 0xFFFF_FFFF) as u32;
    }
    match v {
        V::Inst(i) => hi.get(i as usize).copied().unwrap_or(u32::MAX),
        _ => u32::MAX,
    }
}

/// The largest lane count D3D12 allows a wave (`WaveGetLaneIndex < 128`).
const MAX_WAVE_LANES: u32 = 128;

#[derive(Clone, Copy, PartialEq, Eq)]
struct GuardSet {
    entries: [(V, bool); 4],
    len: u8,
}

impl GuardSet {
    const DUMMY: (V, bool) = (V::Inst(0), false);

    fn empty() -> Self {
        Self { entries: [Self::DUMMY; 4], len: 0 }
    }

    fn single(v: V, holds: bool) -> Self {
        Self {
            entries: [(v, holds), Self::DUMMY, Self::DUMMY, Self::DUMMY],
            len: 1,
        }
    }

    fn slice(&self) -> &[(V, bool)] {
        &self.entries[..self.len as usize]
    }

    fn push(&mut self, v: V, holds: bool) {
        if self.slice().contains(&(v, holds)) {
            return;
        }
        if (self.len as usize) < self.entries.len() {
            self.entries[self.len as usize] = (v, holds);
            self.len += 1;
        } else {
            self.entries[3] = (v, holds);
        }
    }

    fn with(mut self, v: V, holds: bool) -> Self {
        self.push(v, holds);
        self
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Demand {
    #[default]
    Unused,
    When(GuardSet),
    Always,
}

impl Demand {
    fn record(self, demands: &mut [Self], operand: V) {
        if let V::Inst(i) = operand {
            let previous = &mut demands[i as usize];
            if *previous == Self::Unused {
                *previous = self;
            } else if *previous != self && self != Self::Unused {
                *previous = Self::Always;
            }
        }
    }
}

impl Module {
    /// Mesh hash sequences repeatedly truncate both the inputs and output
    /// of an unsigned multiply-add to 24 bits. Reduction modulo 2^24
    /// commutes with both operations, including a wrapping 32-bit UMad.
    /// Only bypass a mask when the next reduction is its sole observer.
    pub(super) fn late_umad_masks(&self, blocked: &[u8], repl: &mut [Option<V>]) {
        const LOW: u32 = 0x00ff_ffff;
        let mut uses = None;
        for block in &self.blocks {
            for &id in &block.body {
                let Some(result @ V::Inst(mad)) = self.and_mask(V::Inst(id), LOW) else {
                    continue;
                };
                let Some(&[op, x, y, z]) = self.call_args(result, "dx.op.tertiary.i32") else {
                    continue;
                };
                if self.int_k(op) != Some((32, 49)) {
                    continue;
                }
                let counts = uses.get_or_insert_with(|| {
                    let mut counts = self.instruction_uses();
                    for md in &self.mds {
                        if let MdDef::Value(_, V::Inst(i)) = *md {
                            counts[i as usize] += 1;
                        }
                    }
                    counts
                });
                if counts[mad as usize] != 1 {
                    continue;
                }
                for arg in [x, y, z] {
                    if let V::Inst(i) = arg
                        && counts[i as usize] == 1
                        && blocked[i as usize] == 0
                        && let Some(src @ V::Inst(j)) = self.and_mask(arg, LOW)
                        && blocked[j as usize] == 0
                    {
                        repl[i as usize] = Some(src);
                    }
                }
            }
        }
    }

    /// Operations whose output depends only on the operands of this lane.
    /// Memory, handles and operations that observe other lanes end the walk.
    pub(super) fn propagates_demand(&self, op: &Op) -> bool {
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let Some(name) = self.funcs[*f as usize].name.strip_prefix("dx.op.") else {
                    return false;
                };
                match name.split('.').next().unwrap() {
                    "unary" => args
                        .first()
                        .and_then(|&v| self.int_value(v))
                        .is_some_and(|code| matches!(code, 6..=29)),
                    "binary"
                    | "tertiary"
                    | "unaryBits"
                    | "dot2"
                    | "dot3"
                    | "dot4"
                    | "isSpecialFloat"
                    | "legacyF16ToF32"
                    | "legacyF32ToF16" => true,
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn guards_imply(&self, gs: &GuardSet, target: V, depth: u32) -> Option<bool> {
        for &(g, h) in gs.slice() {
            if let Some(r) = self.guard_implies(g, h, target, depth) {
                return Some(r);
            }
        }
        if depth > 0
            && let Some(op) = self.op_of(target)
        {
            match *op {
                Op::Bin(Bin::And, a, b) => {
                    let ra = self.guards_imply(gs, a, depth - 1);
                    if ra == Some(false) {
                        return Some(false);
                    }
                    let rb = self.guards_imply(gs, b, depth - 1);
                    if rb == Some(false) {
                        return Some(false);
                    }
                    if ra == Some(true) && rb == Some(true) {
                        return Some(true);
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    let ra = self.guards_imply(gs, a, depth - 1);
                    if ra == Some(true) {
                        return Some(true);
                    }
                    let rb = self.guards_imply(gs, b, depth - 1);
                    if rb == Some(true) {
                        return Some(true);
                    }
                    if ra == Some(false) && rb == Some(false) {
                        return Some(false);
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn collect_conjuncts(&self, g: V, h: bool, out: &mut [(V, bool); 16], len: &mut usize, depth: u32) {
        if *len >= out.len() {
            return;
        }
        if !out[..*len].contains(&(g, h)) {
            out[*len] = (g, h);
            *len += 1;
        }
        if depth == 0 || *len >= out.len() {
            return;
        }
        let Some(op) = self.op_of(g) else { return };
        match *op {
            Op::Bin(Bin::And, a, b) if h => {
                self.collect_conjuncts(a, true, out, len, depth - 1);
                self.collect_conjuncts(b, true, out, len, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !h => {
                self.collect_conjuncts(a, false, out, len, depth - 1);
                self.collect_conjuncts(b, false, out, len, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => match (self.int_k(a), self.int_k(b)) {
                (None, Some((1, 1))) => self.collect_conjuncts(a, !h, out, len, depth - 1),
                (Some((1, 1)), None) => self.collect_conjuncts(b, !h, out, len, depth - 1),
                _ => {}
            },
            Op::Select(c, t, f) if self.int_bits(self.type_of(g)) == Some(1) => {
                let kt = self.int_k(t).map(|k| k.1);
                let kf = self.int_k(f).map(|k| k.1);
                if h {
                    if kt == Some(0) {
                        self.collect_conjuncts(c, false, out, len, depth - 1);
                        self.collect_conjuncts(f, true, out, len, depth - 1);
                    } else if kf == Some(0) {
                        self.collect_conjuncts(c, true, out, len, depth - 1);
                        self.collect_conjuncts(t, true, out, len, depth - 1);
                    }
                } else if kt == Some(1) {
                    self.collect_conjuncts(c, false, out, len, depth - 1);
                    self.collect_conjuncts(f, false, out, len, depth - 1);
                } else if kf == Some(1) {
                    self.collect_conjuncts(c, true, out, len, depth - 1);
                    self.collect_conjuncts(t, false, out, len, depth - 1);
                }
            }
            _ => {}
        }
    }

    fn record_demand(&self, demands: &mut [Demand], demand: Demand, operand: V) {
        let V::Inst(i) = operand else { return };
        let previous = &mut demands[i as usize];
        if *previous == Demand::Unused {
            *previous = demand;
        } else if *previous != demand && demand != Demand::Unused {
            match (*previous, demand) {
                (Demand::When(g1), Demand::When(g2)) => {
                    let mut merged = GuardSet::empty();
                    for &(a, ha) in g1.slice() {
                        if self.guards_imply(&g2, a, 4) == Some(ha) {
                            merged.push(a, ha);
                        }
                    }
                    for &(b, hb) in g2.slice() {
                        if self.guards_imply(&g1, b, 4) == Some(hb) {
                            merged.push(b, hb);
                        }
                    }
                    if merged.len == 0 {
                        let mut c1 = [GuardSet::DUMMY; 16];
                        let mut n1 = 0usize;
                        for &(a, ha) in g1.slice() {
                            self.collect_conjuncts(a, ha, &mut c1, &mut n1, 5);
                        }
                        for &(a, ha) in &c1[..n1] {
                            if self.guards_imply(&g2, a, 5) == Some(ha) {
                                merged.push(a, ha);
                            }
                        }
                    }
                    *previous = if merged.len > 0 {
                        Demand::When(merged)
                    } else {
                        Demand::Always
                    };
                }
                _ => *previous = Demand::Always,
            }
        }
    }

    /// Trace use conditions back from register selects, including through nested
    /// selects, shared ALU expressions, and acyclic `Op::Phi` joins whenever
    /// every use needs the same or implied lanes.
    pub(super) fn remove_guarded_selects(&mut self) -> bool {
        if self.blocks.is_empty() || !bitcode_passes_enabled() {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let k_false = self.bool(false);
        let k_true = self.bool(true);
        let nb = self.blocks.len();
        let mut rpo_pos = vec![usize::MAX; nb];
        for (pos, &b) in tree.order.iter().enumerate() {
            rpo_pos[b] = pos;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut phi_always = vec![false; nb];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                def_block[p as usize] = b;
            }
            for &id in &self.blocks[b].body {
                def_block[id as usize] = b;
            }
            if tree.preds[b]
                .iter()
                .any(|&pred| rpo_pos[pred] == usize::MAX || rpo_pos[pred] >= rpo_pos[b])
            {
                phi_always[b] = true;
            }
        }
        let mut demands = vec![Demand::Unused; self.insts.len()];
        let mut repl = vec![None; self.insts.len()];
        for &b in &tree.order {
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                Demand::Always.record(&mut demands, c);
            }
            if phi_always[b] {
                for &p in &self.blocks[b].phis {
                    for_each_operand(&self.insts[p as usize].op, |v| {
                        Demand::Always.record(&mut demands, v);
                    });
                }
            }
        }
        // LMB v0.6.3: a value metadata names is read whatever the lane.
        for md in &self.mds {
            if let MdDef::Value(_, v) = *md {
                Demand::Always.record(&mut demands, v);
            }
        }
        let mut changed = false;
        for &b in tree.order.iter().rev() {
            for &i in self.blocks[b].body.iter().rev() {
                let op = &self.insts[i as usize].op;
                let demand = demands[i as usize];
                if demand == Demand::Unused && !self.has_effect(&effects, i) {
                    continue;
                }
                match *op {
                    Op::Select(c, t, f) => {
                        let chosen = self.exact_select(c, t, f).or_else(|| {
                            let Demand::When(gs) = demand else {
                                return None;
                            };
                            self.guards_imply(&gs, c, 5)
                                .map(|holds| if holds { t } else { f })
                        });
                        if let Some(chosen) = chosen {
                            self.record_demand(&mut demands, demand, chosen);
                            repl[i as usize] = Some(chosen);
                            changed = true;
                        } else {
                            self.record_demand(&mut demands, demand, c);
                            let dt = match demand {
                                Demand::When(gs) => Demand::When(gs.with(c, true)),
                                _ => Demand::When(GuardSet::single(c, true)),
                            };
                            let df = match demand {
                                Demand::When(gs) => Demand::When(gs.with(c, false)),
                                _ => Demand::When(GuardSet::single(c, false)),
                            };
                            self.record_demand(&mut demands, dt, t);
                            self.record_demand(&mut demands, df, f);
                        }
                    }
                    Op::Bin(Bin::And, a, b_op)
                        if self.int_bits(self.insts[i as usize].ty) == Some(1) =>
                    {
                        if let Demand::When(gs) = demand {
                            if let Some(av) = self.guards_imply(&gs, a, 4) {
                                let chosen = if av { b_op } else { k_false };
                                self.record_demand(&mut demands, demand, chosen);
                                repl[i as usize] = Some(chosen);
                                changed = true;
                                continue;
                            }
                            if let Some(bv) = self.guards_imply(&gs, b_op, 4) {
                                let chosen = if bv { a } else { k_false };
                                self.record_demand(&mut demands, demand, chosen);
                                repl[i as usize] = Some(chosen);
                                changed = true;
                                continue;
                            }
                        }
                        self.record_demand(&mut demands, demand, a);
                        self.record_demand(&mut demands, demand, b_op);
                    }
                    Op::Bin(Bin::Or, a, b_op)
                        if self.int_bits(self.insts[i as usize].ty) == Some(1) =>
                    {
                        if let Demand::When(gs) = demand {
                            if let Some(av) = self.guards_imply(&gs, a, 4) {
                                let chosen = if av { k_true } else { b_op };
                                self.record_demand(&mut demands, demand, chosen);
                                repl[i as usize] = Some(chosen);
                                changed = true;
                                continue;
                            }
                            if let Some(bv) = self.guards_imply(&gs, b_op, 4) {
                                let chosen = if bv { k_true } else { a };
                                self.record_demand(&mut demands, demand, chosen);
                                repl[i as usize] = Some(chosen);
                                changed = true;
                                continue;
                            }
                        }
                        self.record_demand(&mut demands, demand, a);
                        self.record_demand(&mut demands, demand, b_op);
                    }
                    _ => {
                        let operands = if self.propagates_demand(op) {
                            demand
                        } else {
                            Demand::Always
                        };
                        for_each_operand(op, |v| self.record_demand(&mut demands, operands, v));
                    }
                }
            }
            if !phi_always[b] {
                for &p in &self.blocks[b].phis {
                    let d = demands[p as usize];
                    if d == Demand::Unused {
                        continue;
                    }
                    let phi_d = match d {
                        Demand::When(gs) => {
                            let mut kept = GuardSet::empty();
                            for &(g, h) in gs.slice() {
                                let dom_ok = match g {
                                    V::Inst(gi) => {
                                        let gb = def_block[gi as usize];
                                        gb != usize::MAX
                                            && gb != b
                                            && Self::dominates(&tree.idom, gb, b)
                                    }
                                    _ => true,
                                };
                                if dom_ok {
                                    kept.push(g, h);
                                }
                            }
                            if kept.len > 0 {
                                Demand::When(kept)
                            } else {
                                Demand::Always
                            }
                        }
                        other => other,
                    };
                    for_each_operand(&self.insts[p as usize].op, |v| {
                        self.record_demand(&mut demands, phi_d, v);
                    });
                }
            }
        }
        if changed {
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
            }
            self.rewrite_values(&repl);
            self.resolve_md_values(&repl);
        }
        changed
    }

    /// Run after rematerialization and CSE. In particular, do not let a later
    /// CSE extend the lifetime of an absolute value across other instructions.
    pub(super) fn fold_late_idioms(&mut self) -> bool {
        if !bitcode_passes_enabled() || self.blocks.is_empty() {
            return false;
        }
        let mut uses = self.instruction_uses();
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(i)) = *md {
                uses[i as usize] += 1;
            }
        }
        let mut selects = Vec::new();
        let mut copies = Vec::new();
        let mut signs = Vec::new();
        for (b_idx, block) in self.blocks.iter().enumerate() {
            for (pos, &id) in block.body.iter().enumerate() {
                let inst = &self.insts[id as usize];
                match inst.op {
                    Op::Cast(Cast::FpToUi, root @ V::Inst(_))
                        if self.int_bits(inst.ty) == Some(32) =>
                    {
                        let start = selects.len();
                        if self.uint_select_tree(root, &uses, &mut selects, 4) {
                            copies.push((id, root));
                        } else {
                            selects.truncate(start);
                        }
                    }
                    Op::Select(c, t, f) if self.repeats_case_default(c, t, f) => {
                        copies.push((id, f));
                    }
                    Op::Bin(Bin::Or, V::Inst(a), V::Inst(b))
                        if pos >= 2 && uses[a as usize] == 1 && uses[b as usize] == 1 =>
                    {
                        let (first, last) = (block.body[pos - 2], block.body[pos - 1]);
                        if ((a, b) == (first, last) || (b, a) == (first, last))
                            && let Some(x) = self.ordered_nonzero(first, last)
                        {
                            signs.push((b_idx, last, id, x));
                        }
                    }
                    _ => {}
                }
            }
        }
        // A sign test may read a case result. Install its new operand before
        // the common substitution walk so it follows the same replacement.
        let mut changed = !signs.is_empty() && self.fold_ordered_nonzero(&signs);
        if !copies.is_empty() {
            let ty = self.int(32);
            for id in selects {
                let Op::Select(c, t, f) = self.insts[id as usize].op else {
                    unreachable!()
                };
                let mut convert = |v| match self.f32_value(v) {
                    Some(k) => self.i32(k as u32),
                    None => v,
                };
                let op = Op::Select(c, convert(t), convert(f));
                self.insts[id as usize] = Inst { ty, op };
            }
            let mut repl = vec![None; self.insts.len()];
            for (id, root) in copies {
                repl[id as usize] = Some(root);
            }
            for block in &mut self.blocks {
                block.body.retain(|&id| repl[id as usize].is_none());
            }
            self.rewrite_values(&repl);
            self.resolve_md_values(&repl);
            changed = true;
        }
        changed
    }

    /// A chain of case tests sometimes selects its default again for a
    /// different pair of indices. If neither index matches any intervening
    /// case, that arm already has the requested bits (even for NaNs and -0).
    /// Forward the immediate operand, never pull a distant leaf up the chain.
    fn repeats_case_default(&self, guard: V, default: V, mut rest: V) -> bool {
        let Some(&Op::Bin(Bin::Or, a, b)) = self.op_of(guard) else {
            return false;
        };
        let case = |v| {
            let &Op::Cmp(pred::EQ, a, b) = self.op_of(v)? else {
                return None;
            };
            match (a, b) {
                (x @ V::Inst(_), k) | (k, x @ V::Inst(_)) => Some((x, self.int_k(k)?)),
                _ => None,
            }
        };
        let (Some((x, lo)), Some((y, hi))) = (case(a), case(b)) else {
            return false;
        };
        if x != y {
            return false;
        }
        for _ in 0..4 {
            let Some(&Op::Select(c, _, next)) = self.op_of(rest) else {
                return false;
            };
            let Some((z, k)) = case(c) else { return false };
            if z != x || k == lo || k == hi {
                return false;
            }
            if next == default {
                return true;
            }
            rest = next;
        }
        false
    }

    /// Cube face indices are often selected as 0.0 .. 5.0, then converted
    /// back to u32. Retype the original, private tree in place only if *all*
    /// leaves round-trip exactly. Compare in f64 so 2^32 cannot round-trip
    /// via Rust's saturating float-to-uint cast. Each live f32 becomes one
    /// i32 in the same slot, and the root takes over its sole user's lifetime.
    fn uint_select_tree(&self, v: V, uses: &[u32], ids: &mut Vec<u32>, depth: u8) -> bool {
        if let Some(k) = self.f32_value(v) {
            return f64::from(k) == f64::from(k as u32);
        }
        let V::Inst(i) = v else { return false };
        if depth == 0 || uses[i as usize] != 1 {
            return false;
        }
        let Op::Select(_, t, f) = self.insts[i as usize].op else {
            return false;
        };
        ids.push(i);
        self.uint_select_tree(t, uses, ids, depth - 1)
            && self.uint_select_tree(f, uses, ids, depth - 1)
    }

    fn ordered_nonzero(&self, first: u32, last: u32) -> Option<V> {
        let test = |id: u32| {
            let Op::Cmp(p @ (pred::OLT | pred::OGT), a, b) = self.insts[id as usize].op else {
                return None;
            };
            if self.f32_value(b) == Some(0.0) {
                Some((a, p == pred::OLT))
            } else if self.f32_value(a) == Some(0.0) {
                Some((b, p == pred::OGT))
            } else {
                None
            }
        };
        let (x, neg) = test(first)?;
        let (y, other) = test(last)?;
        (x == y && neg != other && matches!(x, V::Inst(_))).then_some(x)
    }

    /// (x < 0) | (x > 0) = abs(x) > 0, including infinities, both zeros
    /// and unordered inputs. Use the existing f32 absolute-value intrinsic,
    /// a source modifier on Ada. The adjacent single-use predicates disappear.
    /// The scalar count cannot rise, but a separately materialized abs would
    /// cost a dword where predicates are free. Check both load weightings.
    fn fold_ordered_nonzero(&mut self, signs: &[(usize, u32, u32, V)]) -> bool {
        let x = signs[0].3;
        let ty = self.type_of(x);
        let i32t = self.int(32);
        let Some(V::Func(f)) = self.existing_dx_op("unary.f32", ty, i32t, &[x]) else {
            return false;
        };
        let peaks = |m: &Module| {
            Some((
                pressure::block_register_peaks(m)?,
                pressure::widening_peaks(m)?,
            ))
        };
        let Some((before, wide)) = peaks(self) else {
            return false;
        };
        // Only the single-use second comparison changes type. The first
        // becomes dead and the OR keeps its original i1 result and users.
        // No live-in or live-out changes, so each block can be tried alone.
        let abs = self.i32(6);
        let zero = self.f32(0);
        let mut undo = Vec::with_capacity(signs.len());
        for &(_, last, id, x) in signs {
            let call = Inst {
                ty,
                op: Op::Call(f, vec![abs, x]),
            };
            let cmp = Op::Cmp(pred::OGT, V::Inst(last), zero);
            undo.push((
                std::mem::replace(&mut self.insts[last as usize], call),
                std::mem::replace(&mut self.insts[id as usize].op, cmp),
            ));
        }
        let trial = peaks(self);
        let mut kept = false;
        for (&(b, last, id, _), (old_cmp, old_or)) in signs.iter().zip(undo) {
            if trial
                .as_ref()
                .is_some_and(|(after, widened)| after[b] <= before[b] && widened[b] <= wide[b])
            {
                kept = true;
            } else {
                self.insts[last as usize] = old_cmp;
                self.insts[id as usize].op = old_or;
            }
        }
        kept
    }

    fn exact_select(&self, c: V, t: V, f: V) -> Option<V> {
        if t == f {
            return Some(t);
        }
        match self.int_k(c) {
            Some((1, 1)) => Some(t),
            Some((1, 0)) => Some(f),
            _ => None,
        }
    }

    /// A terminal xor with true can swap successors without changing any
    /// predecessor identities. Only fold single-use inversions so the two
    /// polarities never become live together at the terminator.
    fn fold_branch_inversions(&mut self) -> bool {
        let mut candidates = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if let Some(Term::CondBr(v @ V::Inst(i), t, f)) = block.term
                && block.body.last() == Some(&i)
                && let Some(c) = self.bool_not(v)
            {
                candidates.push((b, i, Term::CondBr(c, f, t)));
            }
        }
        if candidates.is_empty() {
            return false;
        }
        let mut uses = self.instruction_uses();
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(id)) = *md {
                uses[id as usize] += 1;
            }
        }
        let mut changed = false;
        for (b, id, term) in candidates {
            if uses[id as usize] == 1 {
                self.blocks[b].term = Some(term);
                changed = true;
            }
        }
        changed
    }

    /// Late retyping and widening expose copies after the main CSE walk.
    /// Only reuse earlier expressions in the same block. A trivial phi
    /// must name a single non-self value on every edge.
    pub(super) fn fold_exact_copies(&mut self) -> bool {
        if self.blocks.is_empty() || !bitcode_passes_enabled() {
            return false;
        }
        let mut repl = vec![None; self.insts.len()];
        let kinds = self.heap_index_kinds();
        let mut local = FxHashMap::default();
        let flipped = self.fold_branch_inversions();
        for b in self.dominator_tree().order {
            local.clear();
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let i = id as usize;
                if kinds[i] != 0 {
                    continue;
                }
                let inst = &self.insts[i];
                let get = |v| resolve(&repl, v);
                let key = match &inst.op {
                    Op::Phi(edges) => {
                        if let Some(&(v, _)) = edges.first() {
                            let v = get(v);
                            if v != V::Inst(id) && edges.iter().all(|&(x, _)| get(x) == v) {
                                repl[i] = Some(v);
                            }
                        }
                        continue;
                    }
                    &Op::Select(c, t, f) => {
                        repl[i] = self.exact_select(get(c), get(t), get(f));
                        continue;
                    }
                    &Op::Extract(src, lane) => (inst.ty, get(src), Some(lane)),
                    &Op::Cast(Cast::Bitcast, src) => {
                        let src = get(src);
                        if let Some(&Op::Cast(Cast::Bitcast, x)) = self.op_of(src)
                            && self.type_of(x) == inst.ty
                        {
                            repl[i] = Some(get(x));
                            continue;
                        }
                        (inst.ty, src, None)
                    }
                    _ => continue,
                };
                let first = *local.entry(key).or_insert(V::Inst(id));
                if first != V::Inst(id) {
                    repl[i] = Some(first);
                }
            }
        }
        if repl.iter().all(Option::is_none) {
            return flipped;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
        }
        self.rewrite_values(&repl);
        self.resolve_md_values(&repl);
        true
    }

    /// VGPRs carry float bits through chains of selects and phis, including
    /// back edges. Retype a connected set of joins together when all of its
    /// inputs are float bits and its only external uses cast back to float.
    pub(super) fn retype_float_joins(&mut self) -> bool {
        if self.blocks.is_empty() || !bitcode_passes_enabled() {
            return false;
        }
        let (float, i32t) = (self.float(), self.int(32));
        let instructions = || {
            self.blocks
                .iter()
                .flat_map(|b| b.phis.iter().chain(&b.body).copied())
        };
        let joins: Vec<_> = instructions()
            .filter(|&i| {
                let inst = &self.insts[i as usize];
                inst.ty == i32t && matches!(inst.op, Op::Phi(_) | Op::Select(..))
            })
            .collect();
        if joins.is_empty() {
            return false;
        }
        let mut index = vec![None; self.insts.len()];
        for (n, &i) in joins.iter().enumerate() {
            index[i as usize] = Some(n);
        }
        let join_index = |v: V| match v {
            V::Inst(i) => index[i as usize],
            _ => None,
        };
        let mut neighbors = vec![Vec::new(); joins.len()];
        let mut blocked = vec![false; joins.len()];
        for (n, &i) in joins.iter().enumerate() {
            let mut input = |v| {
                if let Some(m) = join_index(v) {
                    if n != m {
                        neighbors[n].push(m);
                        neighbors[m].push(n);
                    }
                } else if !matches!(v, V::Const(_))
                    && !matches!(self.op_of(v), Some(&Op::Cast(Cast::Bitcast, f))
                        if self.type_of(f) == float)
                {
                    blocked[n] = true;
                }
            };
            match &self.insts[i as usize].op {
                Op::Phi(incoming) => incoming.iter().for_each(|&(v, _)| input(v)),
                &Op::Select(_, a, b) => {
                    input(a);
                    input(b);
                }
                _ => unreachable!(),
            }
        }
        let mut casts = Vec::new();
        let mut block_use = |v| {
            if let Some(n) = join_index(v) {
                blocked[n] = true;
            }
        };
        for i in instructions() {
            let inst = &self.insts[i as usize];
            if let Op::Cast(Cast::Bitcast, v) = inst.op
                && inst.ty == float
                && let Some(n) = join_index(v)
            {
                casts.push((i, n));
            } else if index[i as usize].is_none() {
                for_each_operand(&inst.op, &mut block_use);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, v) = *md {
                block_use(v);
            }
        }
        let mut seen = vec![false; joins.len()];
        let mut convert = vec![false; joins.len()];
        let mut repl = vec![None; self.insts.len()];
        for (cast, n) in casts {
            if !seen[n] {
                let mut component = vec![n];
                seen[n] = true;
                let mut cursor = 0;
                while let Some(&m) = component.get(cursor) {
                    cursor += 1;
                    for &next in &neighbors[m] {
                        if !seen[next] {
                            seen[next] = true;
                            component.push(next);
                        }
                    }
                }
                if component.iter().all(|&m| !blocked[m]) {
                    for m in component {
                        convert[m] = true;
                    }
                }
            }
            if convert[n] {
                repl[cast as usize] = Some(V::Inst(joins[n]));
            }
        }
        for (n, &i) in joins.iter().enumerate() {
            if !convert[n] {
                continue;
            }
            let mut op = self.insts[i as usize].op.clone();
            let mut input = |v: V| {
                if join_index(v).is_some() {
                    v
                } else if self.undef_value(v) {
                    self.undef(float)
                } else {
                    self.fold_bitcast(v, float).expect("proved float bits")
                }
            };
            match &mut op {
                Op::Phi(incoming) => incoming.iter_mut().for_each(|(v, _)| *v = input(*v)),
                Op::Select(_, a, b) => {
                    *a = input(*a);
                    *b = input(*b);
                }
                _ => unreachable!(),
            }
            self.insts[i as usize] = Inst { ty: float, op };
        }
        if repl.iter().all(Option::is_none) {
            return false;
        }
        // LMB v0.6.3: drop the replaced casts at once, so no pass between
        // here and dead-code removal sees a bitcast from float to float.
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
        }
        self.rewrite_values(&repl);
        self.resolve_md_values(&repl);
        true
    }

    /// A conservative bound for integer address expressions. Stop at unknown
    /// producers and at arithmetic that could wrap at the operand's width.
    pub(super) fn unsigned_max(&self, v: V, bits: u32, depth: u32) -> u64 {
        if let Some((_, k)) = self.int_k(v) {
            return k;
        }
        let full = mask(bits);
        let V::Inst(i) = v else { return full };
        if depth == 0 {
            return full;
        }
        let bound = |x| self.unsigned_max(x, bits, depth - 1);
        let constant = |x| self.int_k(x).map(|(_, k)| k);
        let op = &self.insts[i as usize].op;
        match *op {
            Op::Bin(Bin::And, a, b) => {
                let a = bound(a);
                if a == 0 { 0 } else { a.min(bound(b)) }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                // The numeric maximum is not itself a mask of possible bits.
                let possible = |x| {
                    constant(x).unwrap_or_else(|| {
                        u64::MAX.checked_shr(bound(x).leading_zeros()).unwrap_or(0)
                    })
                };
                let a = possible(a);
                if a == full { full } else { a | possible(b) }
            }
            Op::Bin(Bin::Add, a, b) => bound(a).saturating_add(bound(b)).min(full),
            Op::Bin(Bin::Mul, a, b) => bound(a).saturating_mul(bound(b)).min(full),
            Op::Bin(Bin::LShr | Bin::Shl, a, b) => {
                let Some(n) = constant(b).filter(|&n| n < u64::from(bits)) else {
                    return full;
                };
                let max = bound(a);
                if matches!(op, Op::Bin(Bin::LShr, ..)) {
                    max >> n
                } else if max <= full >> n {
                    max << n
                } else {
                    full & (full << n)
                }
            }
            Op::Cast(Cast::ZExt, x) => {
                let Some(from) = self.int_bits(self.type_of(x)) else {
                    return full;
                };
                self.unsigned_max(x, from, depth - 1)
            }
            Op::Select(c, a, b) => {
                let a_max = if bits == 32 && self.is_heap_view_offset(c, a) {
                    CONSTANTS_REACH
                } else {
                    bound(a)
                };
                if a_max == full {
                    full
                } else {
                    a_max.max(bound(b))
                }
            }
            Op::Phi(ref incoming) if !incoming.is_empty() => {
                // A cycle reaches the depth limit and contributes the full
                // range, unless a mask or clamp on the back edge bounds it.
                let mut max = 0;
                for &(x, _) in incoming {
                    max = max.max(bound(x));
                    if max == full {
                        break;
                    }
                }
                max
            }
            Op::Extract(..) | Op::Cast(Cast::Bitcast, _)
                if self.int_bits(self.type_of(v)) == Some(32)
                    && self.host_table_dword(v) == Some(SLOT_SHIFTS) =>
            {
                12
            }
            Op::Call(f, ref args) => {
                let name = self.funcs[f as usize].name.as_str();
                if name == "dx.op.legacyF32ToF16"
                    && args.first().and_then(|&op| self.int_value(op)) == Some(130)
                {
                    0xFFFF
                } else if name == "dx.op.tertiary.i32"
                    && args.len() == 4
                    && self.int_value(args[0]) == Some(52)
                    && let Some((_, w)) = self.int_k(args[1])
                {
                    let w = (w as u32) & 31;
                    (1u64 << w) - 1
                } else if name == "dx.op.tertiary.i32"
                    && let &[opcode, a, b, c] = args.as_slice()
                    && self.int_value(opcode) == Some(49)
                {
                    bound(a)
                        .saturating_mul(bound(b))
                        .saturating_add(bound(c))
                        .min(full)
                } else if let Some((a, b)) = self.binary_i32_operands(op, 40) {
                    bound(a).min(bound(b))
                } else if let Some((a, b)) = self.binary_i32_operands(op, 39) {
                    bound(a).max(bound(b))
                } else {
                    full
                }
            }
            _ => full,
        }
    }

    pub(super) fn add_cannot_wrap(&self, a: V, b: V, bits: u32, depth: u32) -> bool {
        self.unsigned_max(a, bits, depth)
            .checked_add(self.unsigned_max(b, bits, depth))
            .is_some_and(|max| max <= mask(bits))
    }

    pub(super) fn low_bits_zero(&self, v: V, count: u32, depth: u32) -> bool {
        if count == 0 {
            return true;
        }
        if let Some((_, k)) = self.int_k(v) {
            return k.trailing_zeros() >= count;
        }
        if depth == 0 {
            return false;
        }
        let aligned = |x| self.low_bits_zero(x, count, depth - 1);
        match self.op_of(v) {
            Some(&Op::Bin(Bin::Shl, x, s)) => self.int_k(s).is_some_and(|(bits, s)| {
                s < u64::from(bits)
                    && self.low_bits_zero(x, count.saturating_sub(s as u32), depth - 1)
            }),
            Some(&Op::Bin(Bin::LShr, x, s)) => self.int_k(s).is_some_and(|(bits, s)| {
                s < u64::from(bits)
                    && self.low_bits_zero(x, (count + s as u32).min(bits), depth - 1)
            }),
            Some(&Op::Cast(Cast::ZExt, x)) => self
                .int_bits(self.type_of(x))
                .is_some_and(|bits| self.low_bits_zero(x, count.min(bits), depth - 1)),
            Some(&Op::Bin(Bin::Mul, a, b)) => {
                if let Some((_, k)) = self.int_k(a) {
                    k == 0
                        || self.low_bits_zero(b, count.saturating_sub(k.trailing_zeros()), depth - 1)
                } else if let Some((_, k)) = self.int_k(b) {
                    k == 0
                        || self.low_bits_zero(a, count.saturating_sub(k.trailing_zeros()), depth - 1)
                } else {
                    aligned(a) || aligned(b)
                }
            }
            Some(&Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b))
            | Some(&Op::Select(_, a, b)) => aligned(a) && aligned(b),
            Some(&Op::Bin(Bin::And, a, b)) => aligned(a) || aligned(b),
            Some(Op::Phi(incoming)) if !incoming.is_empty() => {
                incoming.iter().all(|&(inc, _)| {
                    if inc == v {
                        return true;
                    }
                    if let Some(&Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b)) =
                        self.op_of(inc)
                    {
                        if a == v && aligned(b) {
                            return true;
                        }
                        if b == v && aligned(a) {
                            return true;
                        }
                    }
                    aligned(inc)
                })
            }
            _ => false,
        }
    }

    /// The sum in UMax(sum, term) is already at least term if it cannot wrap.
    pub(super) fn nonwrapping_max_sum(&self, op: &Op) -> Option<V> {
        let (a, b) = self.binary_i32_operands(op, 39)?;
        for (sum, term) in [(a, b), (b, a)] {
            if let Some(&Op::Bin(Bin::Add, x, y)) = self.op_of(sum)
                && (term == x || term == y)
                && self.add_cannot_wrap(x, y, 32, 8)
            {
                return Some(sum);
            }
        }
        None
    }

    /// Folds integer address operations and composes casts without changing width or signedness.
    pub(super) fn simplify_integer(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        if !bitcode_passes_enabled() {
            return None;
        }
        // Wave 11C: bits known in every lane (`LARP_W11C_DXIL_OPT`).
        if let Some(v) = self.fold_known_bits(i) {
            return Some(v);
        }
        let inst = &self.insts[i as usize];
        match inst.op {
            Op::Cmp(pred::IULT, sum, base) => {
                let &Op::Bin(Bin::Add, a, b) = self.op_of(sum)? else {
                    return None;
                };
                let bits = self.int_bits(self.type_of(sum))?;
                if (base == a || base == b) && self.add_cannot_wrap(a, b, bits, 8) {
                    return Some(self.bool(false));
                }
                None
            }
            Op::Call(..) => {
                if let Some(sum) = self.nonwrapping_max_sum(&inst.op) {
                    return Some(sum);
                }
                let (x, limit) = self.umin_limit(&inst.op)?;
                if self.unsigned_max(x, 32, 6) <= limit {
                    return Some(x);
                }
                if self.int_k(x).is_some() {
                    return Some(self.k(inst.ty, 32, limit));
                }
                // UMin(UMin(input, inner), limit) is UMin(input, limit) only
                // when the outer clamp is at least as tight as the inner one
                // (LMB v0.6.3: a looser outer clamp must keep the inner one).
                if let V::Inst(inner) = x
                    && let Some((input, inner_limit)) =
                        self.umin_limit(&self.insts[inner as usize].op)
                    && limit <= inner_limit
                    && let Op::Call(_, args) = &mut self.insts[i as usize].op
                {
                    for arg in &mut args[1..] {
                        if *arg == x {
                            *arg = input;
                        }
                    }
                    *changed = true;
                }
                None
            }
            Op::Bin(outer @ (Bin::LShr | Bin::Shl), source, amount) => {
                let (bits @ 1..=64, shift) = self.int_k(amount)? else {
                    return None;
                };
                if shift >= u64::from(bits) {
                    return None;
                }
                if shift == 0 {
                    return Some(source);
                }
                let ty = inst.ty;
                let &Op::Bin(inner, a, b) = self.op_of(source)? else {
                    return None;
                };
                if inner == Bin::And {
                    // Drop an input mask only if every bit it could clear
                    // is already zero or shifted out of the destination.
                    let (x, k) = self
                        .int_k(b)
                        .map(|(_, k)| (a, k))
                        .or_else(|| self.int_k(a).map(|(_, k)| (b, k)))?;
                    let retained = if outer == Bin::LShr {
                        mask(bits) << shift
                    } else {
                        mask(bits) >> shift
                    };
                    let max = self.unsigned_max(x, bits, 6);
                    let possible = u64::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
                    let lost = possible & retained & !k;
                    if self.low_bits_zero(x, u64::BITS - lost.leading_zeros(), 5) {
                        self.insts[i as usize].op = Op::Bin(outer, x, amount);
                        *changed = true;
                    }
                    return None;
                }
                if matches!(inner, Bin::Or | Bin::Xor) {
                    // Drop an input OR/XOR constant whose set bits are all shifted out.
                    let (x, k) = self
                        .int_k(b)
                        .map(|(_, k)| (a, k))
                        .or_else(|| self.int_k(a).map(|(_, k)| (b, k)))?;
                    let surviving = if outer == Bin::LShr {
                        (k & mask(bits)) >> shift
                    } else {
                        (k << shift) & mask(bits)
                    };
                    if surviving == 0 {
                        self.insts[i as usize].op = Op::Bin(outer, x, amount);
                        *changed = true;
                    }
                    return None;
                }
                if !matches!(inner, Bin::LShr | Bin::Shl) {
                    return None;
                }
                let (_, first) = self.int_k(b)?;
                if first >= u64::from(bits) {
                    return None;
                }
                let (op, n) = if inner == outer {
                    if first + shift >= u64::from(bits) {
                        return Some(self.k(ty, bits, 0));
                    }
                    (outer, first + shift)
                } else {
                    // Opposite shifts cancel only when the inner shift
                    // discarded no information.
                    let exact = if inner == Bin::Shl {
                        self.unsigned_max(a, bits, 6) <= mask(bits) >> first
                    } else {
                        self.low_bits_zero(a, first as u32, 6)
                    };
                    if !exact {
                        return None;
                    }
                    if first == shift {
                        return Some(a);
                    }
                    (
                        if first > shift { inner } else { outer },
                        first.abs_diff(shift),
                    )
                };
                let k = self.k(ty, bits, n);
                self.insts[i as usize].op = Op::Bin(op, a, k);
                *changed = true;
                None
            }
            Op::Bin(Bin::And, a, b) => {
                let (x, bits, k) = self
                    .int_k(b)
                    .map(|(w, k)| (a, w, k))
                    .or_else(|| self.int_k(a).map(|(w, k)| (b, w, k)))?;
                let max = self.unsigned_max(x, bits, 6);
                let possible = u64::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
                let cleared = possible & !k;
                let count = u64::BITS - cleared.leading_zeros();
                self.low_bits_zero(x, count, 4).then_some(x)
            }
            Op::Cast(outer @ (Cast::Trunc | Cast::ZExt | Cast::SExt), V::Inst(inner)) => {
                let Op::Cast(extension @ (Cast::ZExt | Cast::SExt), x) =
                    self.insts[inner as usize].op
                else {
                    return None;
                };
                let cast = match outer {
                    Cast::Trunc => {
                        let to = self.int_bits(inst.ty)?;
                        let from = self.int_bits(self.type_of(x))?;
                        match to.cmp(&from) {
                            std::cmp::Ordering::Less => Cast::Trunc,
                            std::cmp::Ordering::Equal => return Some(x),
                            std::cmp::Ordering::Greater => extension,
                        }
                    }
                    Cast::SExt => extension,
                    Cast::ZExt if extension == Cast::ZExt => Cast::ZExt,
                    _ => return None,
                };
                self.insts[i as usize].op = Op::Cast(cast, x);
                *changed = true;
                None
            }
            _ => None,
        }
    }

    /// Points metadata at the replacements of `repl` (v0.6.3 `rewrite_inst_values`).
    pub(super) fn resolve_md_values(&mut self, repl: &[Option<V>]) {
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = resolve(repl, *v);
            }
        }
    }

    /// Unsigned upper bounds of every reached integer value of at most 32
    /// bits. Starts from "anything" and only ever lowers a bound to one
    /// computed from sound bounds, so every round, including one cut short,
    /// is sound; loop-carried values settle within the round limit or stay
    /// at the type's maximum.
    pub(super) fn u32_upper_bounds(&self) -> Vec<u32> {
        let mut hi = vec![u32::MAX; self.insts.len()];
        if self.blocks.is_empty() {
            return hi;
        }
        let tree = self.dominator_tree();
        for _ in 0..8 {
            let mut changed = false;
            for &b in &tree.order {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    let inst = &self.insts[i as usize];
                    let Some(bits @ 1..=32) = self.int_bits(inst.ty) else {
                        continue;
                    };
                    let ty_max = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
                    let at = |v: V| bound_of(self, v, &hi);
                    let shift = |v: V| self.int_k(v).map(|(_, k)| k).filter(|&k| k < u64::from(bits));
                    let next = match &inst.op {
                        &Op::Bin(Bin::And, a, b) => at(a).min(at(b)),
                        &Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                            let up = |x: u32| u32::MAX.checked_shr(x.leading_zeros()).unwrap_or(0);
                            up(at(a)) | up(at(b))
                        }
                        &Op::Bin(Bin::LShr, a, b) => shift(b).map_or(ty_max, |s| at(a) >> s),
                        &Op::Bin(Bin::AShr, a, b) => {
                            if at(a) <= ty_max >> 1 {
                                shift(b).map_or(ty_max, |s| at(a) >> s)
                            } else {
                                ty_max
                            }
                        }
                        &Op::Bin(Bin::Shl, a, b) => shift(b).map_or(ty_max, |s| {
                            let x = at(a);
                            if x <= ty_max >> s { x << s } else { ty_max }
                        }),
                        &Op::Bin(Bin::Add, a, b) => at(a).checked_add(at(b)).unwrap_or(ty_max),
                        &Op::Bin(Bin::Mul, a, b) => at(a).checked_mul(at(b)).unwrap_or(ty_max),
                        &Op::Bin(Bin::UDiv, a, b) => match self.int_k(b) {
                            Some((_, d)) if d > 0 && d <= u64::from(u32::MAX) => at(a) / d as u32,
                            _ => ty_max,
                        },
                        &Op::Bin(Bin::URem, a, b) => match self.int_k(b) {
                            Some((_, d)) if d > 0 && d <= u64::from(u32::MAX) => {
                                at(a).min(d as u32 - 1)
                            }
                            _ => ty_max,
                        },
                        &Op::Cast(Cast::ZExt, x) => {
                            let from = self
                                .int_bits(self.type_of(x))
                                .filter(|&w| w < 32)
                                .map_or(u32::MAX, |w| (1u32 << w) - 1);
                            at(x).min(from)
                        }
                        &Op::Cast(Cast::Trunc, x) => at(x),
                        &Op::Select(_, a, b) => at(a).max(at(b)),
                        Op::Phi(incoming) if !incoming.is_empty() => {
                            incoming.iter().map(|&(x, _)| at(x)).max().unwrap_or(ty_max)
                        }
                        Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.") => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let code = args.first().and_then(|&a| self.int_k(a)).map(|(_, c)| c);
                            match (name, code, args.len()) {
                                // WaveGetLaneIndex / WaveGetLaneCount: sound for any wave size.
                                ("dx.op.waveGetLaneIndex", Some(111), 1) => MAX_WAVE_LANES - 1,
                                ("dx.op.waveGetLaneCount", Some(112), 1) => MAX_WAVE_LANES,
                                // ThreadIdInGroup / FlattenedThreadIdInGroup: D3D12 max 1024 threads.
                                (
                                    "dx.op.threadIdInGroup.i32"
                                    | "dx.op.flattenedThreadIdInGroup.i32",
                                    _,
                                    _,
                                ) => 1023,
                                // Countbits is at most 32.
                                ("dx.op.unaryBits.i32", Some(31), 2) => 32,
                                // UMin / UMax.
                                ("dx.op.binary.i32", Some(40), 3) => at(args[1]).min(at(args[2])),
                                ("dx.op.binary.i32", Some(39), 3) => at(args[1]).max(at(args[2])),
                                // UMad(a, b, c) = a * b + c (unsigned no-wrap upper bound).
                                ("dx.op.tertiary.i32", Some(49), 4) => at(args[1])
                                    .checked_mul(at(args[2]))
                                    .and_then(|p| p.checked_add(at(args[3])))
                                    .unwrap_or(ty_max),
                                // Ubfe(width, offset, value): width and offset are taken modulo 32.
                                ("dx.op.tertiary.i32", Some(52), 4) => {
                                    match self.int_k(args[1]).map(|(_, w)| (w & 31) as u32) {
                                        Some(0) => 0,
                                        Some(w) => {
                                            if let Some(off) =
                                                self.int_k(args[2]).map(|(_, o)| (o & 31) as u32)
                                            {
                                                let eff = w.min(32 - off);
                                                let field_max = (1u32 << eff) - 1;
                                                let shifted = at(args[3]) >> off;
                                                if shifted <= field_max {
                                                    shifted
                                                } else {
                                                    field_max
                                                }
                                            } else {
                                                (1u32 << w) - 1
                                            }
                                        }
                                        None => ty_max,
                                    }
                                }
                                // LegacyF32ToF16 gives the 16 bits of a half.
                                ("dx.op.legacyF32ToF16", Some(130), 2) => 0xFFFF,
                                _ => ty_max,
                            }
                        }
                        _ => ty_max,
                    }
                    .min(ty_max);
                    if next < hi[i as usize] {
                        hi[i as usize] = next;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        hi
    }

    /// LMB v0.6.3 lever 10 (`u32_range`): removes `UMin(x, K)` where the
    /// [`Self::u32_upper_bounds`] lattice proves `x <= K`, including clamps
    /// of loop-carried and deep address chains [`Self::unsigned_max`]'s
    /// bounded recursion cannot see through.
    pub(super) fn strip_redundant_u32_clamps(&mut self) -> bool {
        if self.blocks.is_empty() || !bitcode_passes_enabled() {
            return false;
        }
        let hi = self.u32_upper_bounds();
        let reached = self.reached();
        let k_false = self.bool(false);
        let mut repl = vec![None; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                if let Op::Cmp(pred::IULT, sum, term) = inst.op
                    && self.int_bits(self.type_of(sum)) == Some(32)
                    && let Some(&Op::Bin(Bin::Add, x, y)) = self.op_of(sum)
                    && (term == x || term == y)
                    && bound_of(self, x, &hi).checked_add(bound_of(self, y, &hi)).is_some()
                {
                    repl[i as usize] = Some(k_false);
                    continue;
                }
                if self.int_bits(inst.ty) != Some(32) {
                    continue;
                }
                if let Some((x, limit)) = self.umin_limit(&inst.op)
                    && self.int_bits(self.type_of(x)) == Some(32)
                    && (u64::from(bound_of(self, x, &hi)) <= limit
                        || self.known_max(x, 32) <= limit)
                {
                    repl[i as usize] = Some(x);
                } else if let Some((a, b)) = self.binary_i32_operands(&inst.op, 39) {
                    for (sum, term) in [(a, b), (b, a)] {
                        if let Some(&Op::Bin(Bin::Add, x, y)) = self.op_of(sum)
                            && (term == x || term == y)
                            && bound_of(self, x, &hi).checked_add(bound_of(self, y, &hi)).is_some()
                        {
                            repl[i as usize] = Some(sum);
                            break;
                        }
                    }
                } else if let Op::Select(cond, _, sum) = inst.op
                    && let Some(&Op::Cmp(pred::IULT, lhs, term)) = self.op_of(cond)
                    && lhs == sum
                    && let Some(&Op::Bin(Bin::Add, x, y)) = self.op_of(sum)
                    && (term == x || term == y)
                    && bound_of(self, x, &hi).checked_add(bound_of(self, y, &hi)).is_some()
                {
                    repl[i as usize] = Some(sum);
                } else if let Op::Bin(Bin::And, a, b) = inst.op {
                    for (x, k) in [(a, b), (b, a)] {
                        if let Some((32, k)) = self.int_k(k) {
                            let max = bound_of(self, x, &hi);
                            let possible = u32::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
                            let lost = possible & !(k as u32);
                            if self.low_bits_zero(x, 32 - lost.leading_zeros(), 4) {
                                repl[i as usize] = Some(x);
                                break;
                            }
                        }
                    }
                }
            }
        }
        if repl.iter().all(Option::is_none) {
            return false;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
        }
        self.rewrite_values(&repl);
        self.resolve_md_values(&repl);
        true
    }

    /// `xor i1 (cmp p x, y), true` whose compare has no other reader becomes
    /// that compare with the inverse predicate, rewritten where the compare
    /// stands: one instruction fewer, and no operand lives a step longer
    /// (the `xor`'s readers read the compare, which dominates them). Exact
    /// for every input: a float predicate's inverse swaps ordered and
    /// unordered, so `!(x ogt y)` is `x ule y` with NaNs included.
    pub(super) fn invert_negated_compares(&mut self) -> bool {
        if self.blocks.is_empty() || !bitcode_passes_enabled() {
            return false;
        }
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        // A compare that metadata names keeps its meaning.
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(u)) = md {
                uses[*u as usize] += 2;
            }
        }
        let mut repl = vec![None; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                let Op::Bin(Bin::Xor, x, y) = inst.op else {
                    continue;
                };
                if self.int_bits(inst.ty) != Some(1) {
                    continue;
                }
                let c = match (self.int_k(x), self.int_k(y)) {
                    (None, Some((1, 1))) => x,
                    (Some((1, 1)), None) => y,
                    _ => continue,
                };
                let V::Inst(ci) = c else { continue };
                if uses[ci as usize] != 1 {
                    continue;
                }
                let Op::Cmp(p, l, r) = self.insts[ci as usize].op else {
                    continue;
                };
                let Some(q) = inverse_pred(p) else { continue };
                repl[i as usize] = Some((ci, q, l, r));
            }
        }
        if repl.iter().all(Option::is_none) {
            return false;
        }
        let mut values = vec![None; self.insts.len()];
        for (i, r) in repl.iter().enumerate() {
            if let Some((ci, q, l, rhs)) = *r {
                self.insts[ci as usize].op = Op::Cmp(q, l, rhs);
                values[i] = Some(V::Inst(ci));
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| values[i as usize].is_none());
        }
        self.rewrite_values(&values);
        self.resolve_md_values(&values);
        true
    }
}

/// The predicate true exactly where `p` is false, if it is one the emitter
/// writes: never `FALSE`/`TRUE` (WARP drops its device on them) and never
/// `ONE` (the AMD driver reads it as `UNE`), so `UEQ` keeps its `xor`.
fn inverse_pred(p: u8) -> Option<u8> {
    let q = match p {
        pred::OEQ..=pred::UNE => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        pred::SLT => pred::SGE,
        _ => return None,
    };
    (q != pred::ONE).then_some(q)
}

// ---------------------------------------------------------------------------
// Wave 11C known bits. Ported from tequila-smooth v0.4.0
// `opt/bitcode_passes.rs` (`LARP_W11C_DXIL_OPT`), itself adapted from
// VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later. Only the integer
// folds are carried over; they run inside `simplify_integer` and
// `strip_redundant_u32_clamps`.
// ---------------------------------------------------------------------------

thread_local! {
    static W11C_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// `LARP_W11C_DXIL_OPT` (default on; `0`, `off`, `false` or `no` turns it
/// off): the Wave 11C known-bits folds ([`Module::fold_known_bits`]). Every
/// one is exact: a value is only replaced by a constant or by an operand
/// proven equal to it in every lane.
fn w11c_enabled() -> bool {
    if let Some(on) = W11C_OVERRIDE.with(Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_default_on(std::env::var("LARP_W11C_DXIL_OPT").ok().as_deref()))
}

/// Runs `f` with [`w11c_enabled`] forced on this thread.
#[cfg(test)]
fn with_w11c<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            W11C_OVERRIDE.with(|o| o.set(self.0));
        }
    }
    let _reset = Reset(W11C_OVERRIDE.with(|o| o.replace(Some(on))));
    f()
}

/// How deep [`Module::known_bits`] looks through operands.
const KNOWN_DEPTH: u32 = 6;

/// The bits of an integer value known to be zero and known to be one in
/// every lane (never both).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KnownBits {
    zero: u64,
    one: u64,
}

impl KnownBits {
    const UNKNOWN: Self = Self { zero: 0, one: 0 };

    fn constant(k: u64, all: u64) -> Self {
        Self { zero: !k & all, one: k & all }
    }

    fn intersect(self, other: Self) -> Self {
        Self {
            zero: self.zero & other.zero,
            one: self.one & other.one,
        }
    }

    /// The value, when every one of the low `all` bits is known.
    fn value(self, all: u64) -> Option<u64> {
        ((self.zero | self.one) & all == all).then_some(self.one & all)
    }

    /// Known-zero high bits, as a count.
    fn leading_zeros(self, bits: u32) -> u32 {
        let mut n = 0;
        while n < bits && self.zero & (1 << (bits - 1 - n)) != 0 {
            n += 1;
        }
        n
    }

    /// Known-zero low bits, as a count.
    fn trailing_zeros(self, bits: u32) -> u32 {
        (self.zero | !mask(bits)).trailing_ones().min(bits)
    }

    /// LLVM's `KnownBits::computeForAddCarry`: `x + y + carry` with the carry
    /// in known zero, known one or neither, modulo `2^bits`.
    fn add_carry(x: Self, y: Self, carry_zero: bool, carry_one: bool, all: u64) -> Self {
        let sum_zero = ((!x.zero & all) + (!y.zero & all) + u64::from(!carry_zero)) & all;
        let sum_one = (x.one + y.one + u64::from(carry_one)) & all;
        let carry_known_zero = !(sum_zero ^ x.zero ^ y.zero);
        let carry_known_one = sum_one ^ x.one ^ y.one;
        let known =
            (x.zero | x.one) & (y.zero | y.one) & (carry_known_zero | carry_known_one) & all;
        Self {
            zero: !sum_zero & known,
            one: sum_one & known,
        }
    }

    fn high_zeros(lead: u32, bits: u32) -> Self {
        Self {
            zero: !mask(bits - lead.min(bits)) & mask(bits),
            one: 0,
        }
    }

    /// How many low bits are known (zero or one), at most `bits`.
    fn known_low(self, bits: u32) -> u32 {
        (self.zero | self.one | !mask(bits)).trailing_ones().min(bits)
    }

    /// `x * y` modulo `2^bits`. The low `n` bits of a product are those of
    /// the product of the operands' low `n` bits, so where both operands are
    /// known that far the product is too; its trailing zeros are at least
    /// both operands' together.
    fn mul(x: Self, y: Self, bits: u32) -> Self {
        let tz = (x.trailing_zeros(bits) + y.trailing_zeros(bits)).min(bits);
        let n = x.known_low(bits).min(y.known_low(bits));
        let low = x.one.wrapping_mul(y.one) & mask(n);
        Self {
            zero: mask(tz) | (!low & mask(n)),
            one: low,
        }
    }

    /// `x >> s` (arithmetic) of a `bits`-wide `x`, `s < bits`: the sign bit,
    /// where known, fills the `s` high bits.
    fn ashr(x: Self, s: u32, bits: u32) -> Self {
        let (all, sign) = (mask(bits), 1u64 << (bits - 1));
        let high = !(all >> s) & all;
        let fill = |k: u64| if k & sign != 0 { high } else { 0 };
        Self {
            zero: ((x.zero & all) >> s) | fill(x.zero),
            one: ((x.one & all) >> s) | fill(x.one),
        }
    }

    /// `Ubfe(width, offset, x)` of a 32-bit `x` with both `width` (not 0) and
    /// `offset` constant (each already `& 31`): bits `offset..` of `x`, as
    /// many as `width` takes and `x` has (`width + offset >= 32` reads
    /// `x >> offset`), the rest zero.
    fn ubfe(x: Self, width: u32, offset: u32) -> Self {
        let taken = mask(width.min(32 - offset));
        Self {
            zero: ((x.zero >> offset) & taken) | (!taken & mask(32)),
            one: (x.one >> offset) & taken,
        }
    }

    /// `Ibfe(width, offset, x)` of a 32-bit `x` with both `width` (not 0) and
    /// `offset` constant (each already `& 31`): extracts bits `offset..`,
    /// sign-extending bit `min(width, 32 - offset) - 1`.
    fn ibfe(x: Self, width: u32, offset: u32) -> Self {
        let eff = width.min(32 - offset);
        let taken = mask(eff);
        let sign = 1u64 << (eff - 1);
        let ext = !taken & mask(32);
        let fill = |k: u64| if k & sign != 0 { ext } else { 0 };
        let z = (x.zero >> offset) & taken;
        let o = (x.one >> offset) & taken;
        Self {
            zero: z | fill(z),
            one: o | fill(o),
        }
    }

    /// Whether integer compare `p` of `bits`-wide `a` (known bits `x`) and
    /// `b` (known bits `y`) holds in every lane, fails in every lane, or
    /// (`None`) the known bits cannot tell. Signed compares are decided where
    /// both sign bits are known: opposite signs order by sign; within one
    /// sign two's complement orders as the unsigned bit patterns do.
    fn decide_cmp(p: u8, x: Self, y: Self, bits: u32) -> Option<bool> {
        let all = mask(bits);
        let (x_min, x_max, y_min, y_max) = (x.one & all, !x.zero & all, y.one & all, !y.zero & all);
        let unsigned = |p: u8| match p {
            pred::IULT if x_max < y_min => Some(true),
            pred::IULT if x_min >= y_max => Some(false),
            pred::IULE if x_max <= y_min => Some(true),
            pred::IULE if x_min > y_max => Some(false),
            pred::IUGT if x_min > y_max => Some(true),
            pred::IUGT if x_max <= y_min => Some(false),
            pred::IUGE if x_min >= y_max => Some(true),
            pred::IUGE if x_max < y_min => Some(false),
            _ => None,
        };
        match p {
            pred::EQ | pred::NE => {
                let differ = (x.zero & y.one) | (x.one & y.zero) != 0;
                let both = x.value(all).zip(y.value(all));
                let equal = if differ { Some(false) } else { both.map(|(u, v)| u == v) };
                equal.map(|e| e == (p == pred::EQ))
            }
            pred::IULT | pred::IULE | pred::IUGT | pred::IUGE => unsigned(p),
            pred::SLT | pred::SLE | pred::SGT | pred::SGE => {
                let sign = 1u64 << (bits - 1);
                let negative = |k: Self| match (k.one & sign != 0, k.zero & sign != 0) {
                    (true, _) => Some(true),
                    (_, true) => Some(false),
                    _ => None,
                };
                let (nx, ny) = (negative(x)?, negative(y)?);
                if nx != ny {
                    // a < b exactly when a is the negative one
                    let less = nx;
                    return Some(match p {
                        pred::SLT | pred::SLE => less,
                        _ => !less,
                    });
                }
                unsigned(match p {
                    pred::SLT => pred::IULT,
                    pred::SLE => pred::IULE,
                    pred::SGT => pred::IUGT,
                    _ => pred::IUGE,
                })
            }
            _ => None,
        }
    }
}

impl Module {
    /// Bits of the `bits`-wide integer `v` known in every lane, looking
    /// `depth` definitions deep (a loop's phi stops at the depth: unknown).
    fn known_bits(&self, v: V, bits: u32, depth: u32) -> KnownBits {
        let all = mask(bits);
        if let Some((_, k)) = self.int_k(v) {
            return KnownBits::constant(k, all);
        }
        let V::Inst(id) = v else {
            return KnownBits::UNKNOWN;
        };
        let Some(next) = depth.checked_sub(1) else {
            return KnownBits::UNKNOWN;
        };
        let inst = &self.insts[id as usize];
        if self.int_bits(inst.ty) != Some(bits) {
            return KnownBits::UNKNOWN;
        }
        let of = |x: V| self.known_bits(x, bits, next);
        let shift = |s: V| self.int_k(s).map(|(_, s)| s).filter(|&s| s < u64::from(bits));
        let known = match &inst.op {
            &Op::Bin(Bin::And, a, b) => {
                let (x, y) = (of(a), of(b));
                KnownBits { zero: x.zero | y.zero, one: x.one & y.one }
            }
            &Op::Bin(Bin::Or, a, b) => {
                let (x, y) = (of(a), of(b));
                KnownBits { zero: x.zero & y.zero, one: x.one | y.one }
            }
            &Op::Bin(Bin::Xor, a, b) => {
                let (x, y) = (of(a), of(b));
                KnownBits {
                    zero: (x.zero & y.zero) | (x.one & y.one),
                    one: (x.zero & y.one) | (x.one & y.zero),
                }
            }
            &Op::Bin(Bin::Shl, a, s) => match shift(s) {
                Some(s) => {
                    let x = of(a);
                    KnownBits {
                        zero: (x.zero << s) | mask(s as u32),
                        one: x.one << s,
                    }
                }
                None => KnownBits::UNKNOWN,
            },
            &Op::Bin(Bin::LShr, a, s) => match shift(s) {
                Some(s) => {
                    let x = of(a);
                    KnownBits {
                        zero: (x.zero >> s) | (!(all >> s) & all),
                        one: x.one >> s,
                    }
                }
                None => KnownBits::UNKNOWN,
            },
            &Op::Bin(Bin::AShr, a, s) => match shift(s) {
                Some(s) => KnownBits::ashr(of(a), s as u32, bits),
                None => KnownBits::UNKNOWN,
            },
            &Op::Bin(Bin::Add, a, b) => KnownBits::add_carry(of(a), of(b), true, false, all),
            &Op::Bin(Bin::Sub, a, b) => {
                let y = of(b);
                let not_y = KnownBits { zero: y.one, one: y.zero };
                KnownBits::add_carry(of(a), not_y, false, true, all)
            }
            &Op::Bin(Bin::Mul, a, b) => KnownBits::mul(of(a), of(b), bits),
            &Op::Cast(Cast::ZExt, src) => match self.int_bits(self.type_of(src)) {
                Some(sb) if sb < bits => {
                    let x = self.known_bits(src, sb, next);
                    KnownBits {
                        zero: x.zero | (!mask(sb) & all),
                        one: x.one,
                    }
                }
                _ => KnownBits::UNKNOWN,
            },
            &Op::Cast(Cast::Trunc, src) => match self.int_bits(self.type_of(src)) {
                Some(sb) if sb > bits && sb <= 32 => self.known_bits(src, sb, next),
                _ => KnownBits::UNKNOWN,
            },
            &Op::Cast(Cast::SExt, src) => match self.int_bits(self.type_of(src)) {
                Some(sb) if sb > 1 && sb < bits => {
                    // the source's sign bit, where known, fills the bits above it
                    let x = self.known_bits(src, sb, next);
                    let (sign, ext) = (1u64 << (sb - 1), !mask(sb) & all);
                    let fill = |k: u64| if k & sign != 0 { ext } else { 0 };
                    KnownBits { zero: x.zero | fill(x.zero), one: x.one | fill(x.one) }
                }
                _ => KnownBits::UNKNOWN,
            },
            &Op::Select(_, t, f) => of(t).intersect(of(f)),
            Op::Phi(incoming) if !incoming.is_empty() && incoming.len() <= 4 => incoming
                .iter()
                .map(|&(x, _)| of(x))
                .reduce(KnownBits::intersect)
                .unwrap_or(KnownBits::UNKNOWN),
            Op::Call(f, args) if bits == 32 => {
                let name = self.funcs[*f as usize].name.as_str();
                let code = args.first().and_then(|&c| self.int_value(c));
                match (name, code, args.as_slice()) {
                    // Ubfe(width, offset, x) keeps `width` low bits: with the
                    // offset constant too, those are bits of `x` it knows.
                    ("dx.op.tertiary.i32", Some(52), &[_, w, o, x]) => {
                        let field = |v: V| self.int_k(v).map(|(_, k)| (k & 31) as u32);
                        match (field(w), field(o)) {
                            (Some(0), _) => KnownBits::constant(0, all),
                            (Some(w), Some(o)) => KnownBits::ubfe(of(x), w, o),
                            (Some(w), None) => KnownBits::high_zeros(32 - w, 32),
                            _ => KnownBits::UNKNOWN,
                        }
                    }
                    // Ibfe(width, offset, x): sign-extends the extracted field.
                    ("dx.op.tertiary.i32", Some(51), &[_, w, o, x]) => {
                        let field = |v: V| self.int_k(v).map(|(_, k)| (k & 31) as u32);
                        match (field(w), field(o)) {
                            (Some(0), _) => KnownBits::constant(0, all),
                            (Some(w), Some(o)) => KnownBits::ibfe(of(x), w, o),
                            _ => KnownBits::UNKNOWN,
                        }
                    }
                    // FirstbitLo(x): when any bit is known 1, result <= x.one.trailing_zeros() <= 31.
                    ("dx.op.unaryBits.i32", Some(32), &[_, x]) => {
                        let ox = of(x);
                        if ox.one != 0 {
                            let max_tz = ox.one.trailing_zeros();
                            KnownBits::high_zeros(max_tz.leading_zeros(), 32)
                        } else {
                            KnownBits::UNKNOWN
                        }
                    }
                    // IMad / UMad(a, b, c): a * b + c modulo 2^32 (the same
                    // low 32 bits signed or not).
                    ("dx.op.tertiary.i32", Some(48 | 49), &[_, a, b, c]) => {
                        let product = KnownBits::mul(of(a), of(b), 32);
                        KnownBits::add_carry(product, of(c), true, false, all)
                    }
                    // UMin is at most either operand, UMax at most the larger.
                    ("dx.op.binary.i32", Some(40), &[_, a, b]) => {
                        let lead = of(a).leading_zeros(32).max(of(b).leading_zeros(32));
                        KnownBits::high_zeros(lead, 32)
                    }
                    ("dx.op.binary.i32", Some(39), &[_, a, b]) => {
                        let lead = of(a).leading_zeros(32).min(of(b).leading_zeros(32));
                        KnownBits::high_zeros(lead, 32)
                    }
                    // Countbits is at most 32.
                    ("dx.op.unaryBits.i32", Some(31), _) => KnownBits::high_zeros(26, 32),
                    // D3D12 waves have fewer than 128 lanes, groups at most
                    // 1024 threads.
                    ("dx.op.waveGetLaneIndex", _, _) => KnownBits::high_zeros(25, 32),
                    ("dx.op.flattenedThreadIdInGroup.i32", _, _)
                    | ("dx.op.threadIdInGroup.i32", _, _) => KnownBits::high_zeros(22, 32),
                    _ => KnownBits::UNKNOWN,
                }
            }
            _ => KnownBits::UNKNOWN,
        };
        KnownBits {
            zero: known.zero & all,
            one: known.one & all & !known.zero,
        }
    }

    /// The largest value the `bits`-wide integer `v` can take, from the bits
    /// known zero.
    fn known_max(&self, v: V, bits: u32) -> u64 {
        if !w11c_enabled() {
            return mask(bits);
        }
        !self.known_bits(v, bits, KNOWN_DEPTH).zero & mask(bits)
    }

    /// Wave 11C: the known-bits folds of instruction `i`, for
    /// [`Self::simplify_integer`]. `None`: no fold.
    fn fold_known_bits(&mut self, i: u32) -> Option<V> {
        if !w11c_enabled() {
            return None;
        }
        match self.insts[i as usize].op {
            Op::Bin(..) => self.fold_known_bits_bin(i),
            Op::Cmp(p, a, b) => self.fold_known_bits_cmp(p, a, b),
            ref op @ Op::Call(..) => {
                // Fold UMin/UMax/IMin/IMax whenever known bits order the operands
                // (constant or dynamic), and constant-fold / peel redundant Ubfe.
                if let Op::Call(f, args) = op {
                    let name = self.funcs[*f as usize].name.as_str();
                    let code = args.first().and_then(|&c| self.int_value(c));
                    match (name, code, args.as_slice()) {
                        ("dx.op.binary.i32", Some(c @ 37..=40), &[_, a, b]) => {
                            if self.int_bits(self.insts[i as usize].ty) == Some(32) {
                                let (kx, ky) = (
                                    self.known_bits(a, 32, KNOWN_DEPTH),
                                    self.known_bits(b, 32, KNOWN_DEPTH),
                                );
                                let (pick_a, pick_b) = match c {
                                    37 => (pred::SGE, pred::SLE),  // IMax
                                    38 => (pred::SLE, pred::SGE),  // IMin
                                    39 => (pred::IUGE, pred::IULE), // UMax
                                    _ => (pred::IULE, pred::IUGE),  // UMin
                                };
                                if KnownBits::decide_cmp(pick_a, kx, ky, 32) == Some(true) {
                                    return Some(a);
                                }
                                if KnownBits::decide_cmp(pick_b, kx, ky, 32) == Some(true) {
                                    return Some(b);
                                }
                            }
                        }
                        ("dx.op.tertiary.i32", Some(52), &[_, w, o, x]) => {
                            let ty = self.insts[i as usize].ty;
                            if self.int_bits(ty) == Some(32)
                                && let (Some((_, w)), Some((_, o))) = (self.int_k(w), self.int_k(o))
                            {
                                let (w, o) = ((w & 31) as u32, (o & 31) as u32);
                                if w == 0 {
                                    return Some(self.k(ty, 32, 0));
                                }
                                let kx = self.known_bits(x, 32, KNOWN_DEPTH - 1);
                                let field = KnownBits::ubfe(kx, w, o);
                                if let Some(val) = field.value(mask(32)) {
                                    return Some(self.k(ty, 32, val));
                                }
                                if o == 0 && (!mask(w) & mask(32)) & !kx.zero == 0 {
                                    return Some(x);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// An integer `and`, `or`, `xor`, shift, sum or difference whose known
    /// bits fix every bit is that constant; an `and` with a constant clearing
    /// only bits known zero, or an `or` with a constant setting only bits
    /// known one, is its other operand.
    fn fold_known_bits_bin(&mut self, i: u32) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let bits = self.int_bits(ty).filter(|b| (2..=32).contains(b))?;
        let Op::Bin(op, a, b) = self.insts[i as usize].op else {
            return None;
        };
        if !matches!(
            op,
            Bin::And | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr | Bin::Add | Bin::Sub | Bin::Mul
        ) {
            return None;
        }
        let all = mask(bits);
        if let Some(k) = self.known_bits(V::Inst(i), bits, KNOWN_DEPTH).value(all) {
            return Some(self.k(ty, bits, k));
        }
        for (x, kv) in [(a, b), (b, a)] {
            let Some((_, k)) = self.int_k(kv) else { continue };
            let known = self.known_bits(x, bits, KNOWN_DEPTH - 1);
            match op {
                Bin::And if !k & all & !known.zero == 0 => return Some(x),
                Bin::Or if k & all & !known.one == 0 => return Some(x),
                _ => {}
            }
        }
        None
    }

    /// An integer equality, unsigned or signed compare that the known bits
    /// of its operands decide ([`KnownBits::decide_cmp`]).
    fn fold_known_bits_cmp(&mut self, p: u8, a: V, b: V) -> Option<V> {
        let bits = self.int_bits(self.type_of(a)).filter(|b| (2..=32).contains(b))?;
        let (x, y) = (self.known_bits(a, bits, KNOWN_DEPTH), self.known_bits(b, bits, KNOWN_DEPTH));
        let holds = KnownBits::decide_cmp(p, x, y, bits)?;
        Some(self.bool(holds))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    /// Forces the passes on for one test, whatever `LARP_BITCODE_PASSES` says.
    struct On(Option<bool>);

    impl Drop for On {
        fn drop(&mut self) {
            PASSES_OVERRIDE.with(|o| o.set(self.0));
        }
    }

    fn on() -> On {
        On(PASSES_OVERRIDE.with(|o| o.replace(Some(true))))
    }

    fn umin(s: &mut Shader, b: usize, x: V, k: u32) -> V {
        let k = s.m.i32(k);
        let i32t = s.t.i32;
        s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[x, k])
    }

    fn inst(v: V) -> u32 {
        let V::Inst(i) = v else { unreachable!() };
        i
    }

    fn call_args(m: &Module, v: V) -> Vec<V> {
        match &m.insts[inst(v) as usize].op {
            Op::Call(_, args) => args.clone(),
            _ => Vec::new(),
        }
    }

    #[test]
    fn late_uint_tree_keeps_face_guards_and_exact_integer_leaves() {
        let _on = on();
        let mut s = Shader::new(false);
        let b = s.entry;
        let out = s.m.global("out", s.t.i32, 3);
        let flag = s.m.global("flag", s.t.i1, 3);
        let [a, b1, c] = std::array::from_fn(|_| s.m.load(b, flag));
        let [z, one, four, max] = [-0.0f32, 1.0, 4.0, 4294967040.0].map(|x| s.m.f32(x.to_bits()));
        let left = s.m.select(b, a, one, z);
        let right = s.m.select(b, b1, max, four);
        let face = s.m.select(b, c, right, left);
        let cast = s.m.cast(b, Cast::FpToUi, face, s.t.i32);
        s.m.md_value(cast);
        s.m.store(b, out, cast);
        s.m.terminate(b, Term::Ret);
        let peak = pressure::scalar_peak(&s.m);
        with_bitcode_passes(false, || assert!(!s.m.fold_late_idioms()));
        assert!(s.m.fold_late_idioms());
        assert!(!s.m.blocks[b].body.contains(&inst(cast)));
        assert!(s.m.mds.iter().any(|md| matches!(md, MdDef::Value(ty, v)
            if *ty == s.t.i32 && *v == face)));
        assert!(matches!(s.m.op_of(face), Some(&Op::Select(g, t, f))
            if (g, t, f) == (c, right, left)));
        for (v, cond, yes, no) in [(left, a, 1, 0), (right, b1, 0xffff_ff00, 4)] {
            let Some(&Op::Select(g, t, f)) = s.m.op_of(v) else {
                panic!()
            };
            assert_eq!(g, cond);
            assert_eq!(s.m.int_k(t), Some((32, yes)));
            assert_eq!(s.m.int_k(f), Some((32, no)));
        }
        assert!(pressure::scalar_peak(&s.m) <= peak);
        assert_eq!(s.m.verify(), Ok(()));
        assert!(!s.m.fold_late_idioms());
    }

    #[test]
    fn late_uint_tree_rejects_partial_shared_or_inexact_conversions() {
        let _on = on();
        for bad in [f32::NAN, f32::INFINITY, -1.0, 1.5, 4294967296.0, 0.0, 1.0] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let out = s.m.global("out", s.t.i32, 3);
            let flag = s.m.global("flag", s.t.i1, 3);
            let c = s.m.load(b, flag);
            let k = s.m.f32(bad.to_bits());
            let two = s.m.f32(2.0f32.to_bits());
            let inner = s.m.select(b, c, two, k);
            if bad == 0.0 {
                s.m.md_value(inner);
            } else if bad == 1.0 {
                let other = s.m.global("other", s.t.f32, 3);
                s.m.store(b, other, inner);
            }
            let root = s.m.select(b, c, two, inner);
            let cast = s.m.cast(b, Cast::FpToUi, root, s.t.i32);
            s.m.store(b, out, cast);
            s.m.terminate(b, Term::Ret);
            assert!(!s.m.fold_late_idioms(), "{bad}");
            assert_eq!(s.m.type_of(root), s.t.f32);
            assert_eq!(s.m.type_of(inner), s.t.f32);
            assert_eq!(s.m.verify(), Ok(()));
        }
    }

    #[test]
    fn late_case_default_needs_the_same_index_disjoint_cases_and_identical_bits() {
        let _on = on();
        for case in ["disjoint", "overlap", "different index", "different zero"] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let input = s.m.global("input", s.t.i32, 3);
            let out = s.m.global("out", s.t.f32, 3);
            let x = s.m.load(b, input);
            let y = if case == "different index" {
                s.m.load(b, input)
            } else {
                x
            };
            let [two, three, four, five] = [2, 3, 4, 5].map(|n| s.m.i32(n));
            let a = s.m.cmp(b, pred::EQ, x, four);
            let b5 = s.m.cmp(b, pred::EQ, five, x);
            let guard = s.m.bin(b, Bin::Or, a, b5);
            let c =
                s.m.cmp(b, pred::EQ, y, if case == "overlap" { five } else { two });
            let d = s.m.cmp(b, pred::EQ, three, x);
            let zero = s.m.f32(0);
            let fallback = if case == "different zero" {
                s.m.f32(0x8000_0000)
            } else {
                zero
            };
            let nan = s.m.f32(0x7fc0_1234);
            let first = s.m.select(b, c, nan, zero);
            let second = s.m.select(b, d, nan, first);
            let result = s.m.select(b, guard, fallback, second);
            s.m.store(b, out, result);
            if case == "disjoint" {
                // The new abs must follow the substitution of its input.
                s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 6, &[zero]);
                let lt = s.m.cmp(b, pred::OLT, result, zero);
                let gt = s.m.cmp(b, pred::OGT, result, zero);
                let nz = s.m.bin(b, Bin::Or, lt, gt);
                let flag = s.m.global("flag", s.t.i1, 3);
                s.m.store(b, flag, nz);
            }
            s.m.terminate(b, Term::Ret);
            let folded = case == "disjoint";
            assert_eq!(s.m.fold_late_idioms(), folded, "{case}");
            s.m.drop_dead();
            assert_eq!(s.m.blocks[b].body.contains(&inst(guard)), !folded);
            let expected = if folded { second } else { result };
            assert!(s.m.blocks[b].body.iter().any(|&id| matches!(
                s.m.insts[id as usize].op, Op::Store(p, v) if p == out && v == expected)));
            if folded {
                assert!(s.m.blocks[b].body.iter().any(|&id| s.m.unary_arg(
                    V::Inst(id),
                    "dx.op.unary.f32",
                    6
                ) == Some(second)));
            }
            assert_eq!(s.m.verify(), Ok(()));
        }
    }

    #[test]
    fn late_ordered_nonzero_is_exact_and_pressure_checked() {
        let _on = on();
        for bits in [
            0u32,
            1,
            0x007f_ffff,
            0x0080_0000,
            0x3f80_0000,
            0x7f7f_ffff,
            0x7f80_0000,
            0x7fc0_1234,
            0x7f80_0001,
        ] {
            for sign in [0, 0x8000_0000] {
                let x = f32::from_bits(bits | sign);
                assert_eq!(
                    fcmp(pred::OLT, x, -0.0) | fcmp(pred::OGT, x, 0.0),
                    fcmp(pred::OGT, x.abs(), 0.0)
                );
            }
        }
        for case in [
            "normal",
            "reverse",
            "pressure",
            "shared",
            "metadata",
            "same side",
            "unordered",
            "nonzero",
            "gap",
        ] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let input = s.m.global("input", s.t.f32, 3);
            let out = s.m.global("out", s.t.i1, 3);
            let x = s.m.load(b, input);
            let zero = s.m.f32(0);
            let threshold = s.m.f32(if case == "nonzero" {
                1.0f32.to_bits()
            } else {
                0x8000_0000
            });
            // Declare the intrinsic without making another live float.
            s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 6, &[zero]);
            let (a, z) = if case == "reverse" {
                (zero, x)
            } else {
                (x, zero)
            };
            let lt = s.m.cmp(b, pred::OLT, a, z);
            if case == "gap" {
                s.m.store(b, input, zero);
            }
            let gt = match case {
                "same side" => s.m.cmp(b, pred::OGT, threshold, x),
                "unordered" => s.m.cmp(b, pred::UGT, x, threshold),
                "reverse" => s.m.cmp(b, pred::OGT, threshold, x),
                _ => s.m.cmp(b, pred::OGT, x, threshold),
            };
            let test = s.m.bin(b, Bin::Or, gt, lt);
            match case {
                "pressure" => s.m.store(b, input, x),
                "shared" => s.m.store(b, out, lt),
                "metadata" => {
                    s.m.md_value(gt);
                }
                _ => {}
            }
            s.m.store(b, out, test);
            s.m.terminate(b, Term::Ret);
            let peak = pressure::scalar_peak(&s.m);
            let weighted = pressure::widening_peaks(&s.m);
            let folded = matches!(case, "normal" | "reverse");
            assert_eq!(s.m.fold_late_idioms(), folded, "{case}");
            if folded {
                assert!(matches!(s.m.op_of(test), Some(&Op::Cmp(pred::OGT, v, k))
                    if v == gt && k == zero));
                assert_eq!(s.m.unary_arg(gt, "dx.op.unary.f32", 6), Some(x));
                s.m.drop_dead();
                assert!(!s.m.blocks[b].body.contains(&inst(lt)));
            } else {
                assert!(matches!(s.m.op_of(test), Some(&Op::Bin(Bin::Or, ..))));
                assert_eq!(s.m.type_of(gt), s.t.i1);
            }
            assert!(pressure::scalar_peak(&s.m) <= peak);
            assert_eq!(pressure::widening_peaks(&s.m), weighted);
            assert_eq!(s.m.verify(), Ok(()));
        }
    }

    #[test]
    fn late_nonzero_rejects_only_the_block_that_needs_an_extra_register() {
        let _on = on();
        let mut s = Shader::new(false);
        let first = s.entry;
        let second = s.m.new_block();
        let input = s.m.global("input", s.t.f32, 3);
        let out = s.m.global("out", s.t.i1, 3);
        let zero = s.m.f32(0);
        s.op(first, "unary.f32", Attr::ReadNone, s.t.f32, 6, &[zero]);
        let [hot, cold] = [first, second].map(|block| {
            let x = s.m.load(block, input);
            let lt = s.m.cmp(block, pred::OLT, x, zero);
            let gt = s.m.cmp(block, pred::OGT, x, zero);
            let either = s.m.bin(block, Bin::Or, lt, gt);
            if block == first {
                s.m.store(block, input, x);
            }
            s.m.store(block, out, either);
            either
        });
        s.m.terminate(first, Term::Br(second));
        s.m.terminate(second, Term::Ret);
        let before = pressure::block_register_peaks(&s.m);
        assert!(s.m.fold_late_idioms());
        s.m.drop_dead();
        assert!(matches!(s.m.op_of(hot), Some(Op::Bin(Bin::Or, ..))));
        assert!(matches!(s.m.op_of(cold), Some(Op::Cmp(pred::OGT, ..))));
        assert_eq!(pressure::block_register_peaks(&s.m), before);
        assert_eq!(s.m.verify(), Ok(()));
    }

    #[test]
    fn late_umad_only_drops_masks_hidden_by_the_final_reduction() {
        let _on = on();
        for case in ["low", "wider", "input", "result", "metadata", "other_opcode"] {
            let mut s = Shader::new(false);
            let b = s.m.new_block();
            let ty = s.t.i32;
            let ptr = s.m.global("out", ty, 3);
            let x = s.m.load(b, ptr);
            let low = s.m.i32(0x00ff_ffff);
            let input = s.m.bin(b, Bin::And, x, low);
            let k = s.m.i32(12_616_645);
            let add = s.m.i32(1_013_904_223);
            let code = if case == "other_opcode" { 52 } else { 49 };
            let mad = s.op(b, "tertiary.i32", Attr::ReadNone, ty, code, &[k, input, add]);
            let mask = if case == "wider" { s.m.i32(0x0fff_ffff) } else { low };
            let output = s.m.bin(b, Bin::And, mask, mad);
            s.m.store(b, ptr, output);
            match case {
                "input" => s.m.store(b, ptr, input),
                "result" => s.m.store(b, ptr, mad),
                "metadata" => { s.m.md_value(mad); }
                _ => {}
            }
            s.m.terminate(b, Term::Ret);
            let mut repl = vec![None; s.m.insts.len()];
            s.m.late_umad_masks(&s.m.heap_index_kinds(), &mut repl);
            assert_eq!(repl[inst(input) as usize], (case == "low").then_some(x), "{case}");
            assert_eq!(repl[inst(output) as usize], None);
        }
    }

    #[test]
    fn shifted_fields_only_cancel_when_no_bits_are_lost() {
        let _on = on();
        let mut m = Module::default();
        let b = m.new_block();
        let ty = m.int(32);
        let ptr = m.global("x", ty, 3);
        let x = m.load(b, ptr);
        let four = m.i32(4);
        let eight = m.i32(8);
        let high = m.i32(!15);
        let low = m.i32(255);
        let aligned = m.bin(b, Bin::And, x, high);
        let small = m.bin(b, Bin::And, x, low);
        for (a, inner, outer, exact) in [
            (aligned, Bin::LShr, Bin::Shl, true),
            (x, Bin::LShr, Bin::Shl, false),
            (small, Bin::Shl, Bin::LShr, true),
            (x, Bin::Shl, Bin::LShr, false),
        ] {
            let v = m.bin(b, inner, a, four);
            let result = m.bin(b, outer, v, four);
            let mut changed = false;
            assert_eq!(
                m.simplify_integer(inst(result), &mut changed),
                exact.then_some(a)
            );
            assert!(!changed);
        }
        let left = m.bin(b, Bin::Shl, small, eight);
        let net = m.bin(b, Bin::LShr, left, four);
        let mut changed = false;
        assert_eq!(m.simplify_integer(inst(net), &mut changed), None);
        assert!(changed);
        assert!(matches!(m.op_of(net), Some(&Op::Bin(Bin::Shl, v, s)) if v == small && s == four));
        let invalid = m.i32(32);
        let bad = m.bin(b, Bin::Shl, left, invalid);
        assert_eq!(m.simplify_integer(inst(bad), &mut false), None);
        m.terminate(b, Term::Ret);
        assert_eq!(m.ssa_check(), Ok(()));
    }

    #[test]
    fn shift_only_drops_masks_outside_the_observed_field() {
        let _on = on();
        let mut m = Module::default();
        let b = m.new_block();
        let ty = m.int(32);
        let ptr = m.global("x", ty, 3);
        let x = m.load(b, ptr);
        let eight = m.i32(8);
        for (op, mask, remove) in [
            (Bin::LShr, 0xffff_ff00, true),
            (Bin::LShr, 0xffff_fe00, false),
            (Bin::Shl, 0x00ff_ffff, true),
            (Bin::Shl, 0x00ff_fffe, false),
        ] {
            let mask = m.i32(mask);
            let field = m.bin(b, Bin::And, mask, x);
            let shifted = m.bin(b, op, field, eight);
            let mut changed = false;
            assert_eq!(m.simplify_integer(inst(shifted), &mut changed), None);
            assert_eq!(changed, remove);
            assert!(matches!(m.op_of(shifted), Some(&Op::Bin(_, v, _))
                if v == if remove { x } else { field }));
        }
    }

    #[test]
    fn late_exact_copies_keep_types_metadata_and_phi_dominance() {
        let _on = on();
        let mut s = Shader::new(false);
        let b = s.entry;
        let [l, r, join] = std::array::from_fn(|_| s.m.new_block());
        let h = s.user_data_handle();
        let z = s.m.i32(0);
        let row = s.op(
            b,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[h, z],
        );
        let x = s.m.extract(b, row, 0);
        let copy = s.m.extract(b, row, 0);
        let other = s.m.extract(b, row, 1);
        let a = s.m.cast(b, Cast::Bitcast, x, s.t.f32);
        let dup = s.m.cast(b, Cast::Bitcast, copy, s.t.f32);
        let c = s.m.cmp(b, pred::NE, other, z);
        let identity = s.m.select(b, c, a, dup);
        let yes = s.m.bool(true);
        let selected = s.m.select(b, yes, identity, dup);
        s.m.terminate(b, Term::CondBr(c, l, r));
        s.m.terminate(l, Term::Br(join));
        s.m.terminate(r, Term::Br(join));
        let phi = s.m.phi(join, s.t.f32);
        s.m.set_phi(phi, vec![(selected, l), (a, r)]);
        s.m.md_value(phi);
        let ptr = s.m.global("out", s.t.f32, 3);
        s.m.store(join, ptr, phi);
        s.m.terminate(join, Term::Ret);
        assert!(s.m.fold_exact_copies());
        assert!(s.m.blocks[join].phis.is_empty());
        assert!(s.m.blocks[b].body.contains(&inst(other)));
        assert!(
            s.m.mds
                .iter()
                .any(|md| matches!(md, MdDef::Value(_, v) if *v == a))
        );
        assert!(
            matches!(s.m.insts[s.m.blocks[join].body[0] as usize].op, Op::Store(_, v) if v == a)
        );
        assert!(!s.m.fold_exact_copies());
        assert_eq!(s.m.ssa_check(), Ok(()));
    }

    #[test]
    fn switch_values_parse_both_polarities() {
        for on in [None, Some(""), Some("1"), Some(" on "), Some("TRUE")] {
            assert!(switch_default_on(on), "{on:?}");
        }
        for off in ["0", "off", "OFF", " false ", "No"] {
            assert!(!switch_default_on(Some(off)), "{off:?}");
            assert!(!switch_opt_in(Some(off)), "{off:?}");
        }
        assert!(!switch_opt_in(None));
        for on in ["1", "on", " Yes ", "true"] {
            assert!(switch_opt_in(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn nested_clamp_keeps_a_tighter_inner_limit() {
        let _on = on();
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let ptr = s.m.global("offset", i32t, 3);
        let x = s.m.load(b, ptr);
        // UMin(UMin(x, 10), 20) is UMin(x, 10): the outer clamp never acts.
        let tight = umin(&mut s, b, x, 10);
        let loose = umin(&mut s, b, tight, 20);
        // UMin(UMin(x, 20), 10) is UMin(x, 10): the inner one never acts.
        let wide = umin(&mut s, b, x, 20);
        let narrow = umin(&mut s, b, wide, 10);
        s.m.terminate(b, Term::Ret);

        let mut changed = false;
        // The outer clamp is redundant: the bound of the inner clamp proves it.
        assert_eq!(s.m.simplify_integer(inst(loose), &mut changed), Some(tight));
        assert!(!changed);
        // A looser outer clamp must never replace a tighter inner one.
        let before = call_args(&s.m, loose);
        assert_eq!(before[1], tight, "UMin(UMin(x, 10), 20) must keep its inner clamp");

        assert_eq!(s.m.simplify_integer(inst(narrow), &mut changed), None);
        assert!(changed);
        assert_eq!(call_args(&s.m, narrow)[1], x, "UMin(UMin(x, 20), 10) reads x");
    }

    #[test]
    fn disabled_switch_leaves_every_pass_inert() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let ptr = s.m.global("offset", i32t, 3);
        let x = s.m.load(b, ptr);
        let mask = s.m.i32(255);
        let small = s.m.bin(b, Bin::And, x, mask);
        let clamp = umin(&mut s, b, small, 255);
        s.m.store(b, ptr, clamp);
        s.m.terminate(b, Term::Ret);
        with_bitcode_passes(false, || {
            assert_eq!(s.m.simplify_integer(inst(clamp), &mut false), None);
            assert!(!s.m.strip_redundant_u32_clamps());
            assert!(!s.m.remove_guarded_selects());
            assert!(!s.m.retype_float_joins());
            assert!(!s.m.fold_exact_copies());
        });
        with_bitcode_passes(true, || {
            assert_eq!(s.m.simplify_integer(inst(clamp), &mut false), Some(small));
        });
    }

    /// A chain of selects deeper than `unsigned_max`'s recursion, carried
    /// round a loop: only the whole-function lattice bounds it.
    #[test]
    fn lattice_strips_clamps_of_deep_and_loop_carried_values_only_when_proven() {
        let _on = on();
        let mut s = Shader::new(false);
        let entry = s.entry;
        let header = s.m.new_block();
        let exit = s.m.new_block();
        let i32t = s.t.i32;
        let ptr = s.m.global("offset", i32t, 3);
        let seed = s.m.load(entry, ptr);
        let zero = s.m.i32(0);
        let lane = s.op(entry, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        s.m.terminate(entry, Term::Br(header));

        let i = s.m.phi(header, i32t);
        let one = s.m.i32(1);
        let next = s.m.bin(header, Bin::Add, i, one);
        let k63 = s.m.i32(63);
        let wrapped = s.m.bin(header, Bin::And, next, k63);
        let c = s.m.cmp(header, pred::NE, seed, zero);
        let mut deep = wrapped;
        for n in 0..10 {
            let k = s.m.i32(n);
            deep = s.m.select(header, c, deep, k);
        }
        let deep_kept = umin(&mut s, header, deep, 62);
        let deep_gone = umin(&mut s, header, deep, 63);
        let lane_gone = umin(&mut s, header, lane, 127);
        let lane_kept = umin(&mut s, header, lane, 31);
        let raw_kept = umin(&mut s, header, seed, 0x7fff_ffc0);
        for v in [deep_kept, deep_gone, lane_gone, lane_kept, raw_kept] {
            s.m.store(header, ptr, v);
        }
        let more = s.m.cmp(header, pred::NE, next, k63);
        s.m.terminate(header, Term::CondBr(more, header, exit));
        s.m.set_phi(i, vec![(zero, entry), (wrapped, header)]);
        s.m.terminate(exit, Term::Ret);
        assert!(s.m.unsigned_max(deep, 32, 6) > 63, "fixture must defeat the recursion");

        assert!(s.m.strip_redundant_u32_clamps());
        let stored: Vec<V> = s.m.blocks[header]
            .body
            .iter()
            .filter_map(|&id| match s.m.insts[id as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(stored, [deep_kept, deep, lane, lane_kept, raw_kept]);
        assert!(s.m.ssa_check().is_ok());
        assert!(!s.m.strip_redundant_u32_clamps());
    }

    #[test]
    fn guarded_select_takes_the_demanded_side_unless_metadata_reads_it() {
        let _on = on();
        for named in [false, true] {
            let mut m = Module::default();
            let b = m.new_block();
            let i32t = m.int(32);
            let ptr = m.global("out", i32t, 3);
            let x = m.load(b, ptr);
            let y = m.load(b, ptr);
            let z = m.load(b, ptr);
            let zero = m.i32(0);
            let c = m.cmp(b, pred::NE, x, zero);
            let inner = m.select(b, c, y, z);
            let outer = m.select(b, c, inner, x);
            m.store(b, ptr, outer);
            m.terminate(b, Term::Ret);
            if named {
                m.md_value(inner);
            }
            assert_eq!(m.remove_guarded_selects(), !named);
            let Op::Select(_, t, _) = m.insts[inst(outer) as usize].op else {
                unreachable!()
            };
            assert_eq!(t, if named { inner } else { y });
            assert!(m.ssa_check().is_ok());
        }
    }

    #[test]
    fn flip_terminal_not_preserves_edge_values_and_other_users() {
        let _on = on();
        for shared in [false, true] {
            let mut m = Module::default();
            let [entry, yes, no] = std::array::from_fn(|_| m.new_block());
            let ty = m.int(1);
            let ptr = m.global("flag", ty, 3);
            let c = m.load(entry, ptr);
            let one = m.bool(true);
            let inv = m.bin(entry, Bin::Xor, one, c);
            m.terminate(entry, Term::CondBr(inv, yes, no));
            if shared {
                m.store(yes, ptr, inv);
            }
            m.terminate(yes, Term::Ret);
            m.terminate(no, Term::Ret);
            assert_eq!(m.fold_exact_copies(), !shared);
            m.drop_dead();
            let expected = if shared { (inv, yes, no) } else { (c, no, yes) };
            assert!(matches!(m.blocks[entry].term, Some(Term::CondBr(v, t, f))
                if (v, t, f) == expected));
            assert_eq!(m.blocks[entry].body.contains(&inst(inv)), shared);
            assert!(!m.fold_exact_copies());
            assert_eq!(m.ssa_check(), Ok(()));
        }
    }

    #[test]
    fn float_joins_retype_and_drop_their_casts() {
        let _on = on();
        let mut m = Module::default();
        let [entry, left, right, join] = std::array::from_fn(|_| m.new_block());
        let f32t = m.float();
        let i32t = m.int(32);
        let fptr = m.global("in", f32t, 3);
        let a = m.load(entry, fptr);
        let b = m.load(entry, fptr);
        let ia = m.cast(entry, Cast::Bitcast, a, i32t);
        let ib = m.cast(entry, Cast::Bitcast, b, i32t);
        let zero = m.f32(0);
        let c = m.cmp(entry, pred::OGT, a, zero);
        m.terminate(entry, Term::CondBr(c, left, right));
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        let phi = m.phi(join, i32t);
        m.set_phi(phi, vec![(ia, left), (ib, right)]);
        let back = m.cast(join, Cast::Bitcast, phi, f32t);
        m.store(join, fptr, back);
        m.terminate(join, Term::Ret);

        assert!(m.retype_float_joins());
        assert_eq!(m.insts[inst(phi) as usize].ty, f32t);
        let Op::Phi(incoming) = &m.insts[inst(phi) as usize].op else {
            unreachable!()
        };
        assert_eq!(incoming.as_slice(), [(a, left), (b, right)]);
        assert!(!m.blocks[join].body.contains(&inst(back)), "replaced cast left the body");
        assert!(matches!(
            m.blocks[join].body.iter().find_map(|&i| match m.insts[i as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            }),
            Some(v) if v == phi
        ));
        assert!(m.ssa_check().is_ok());
    }

    #[test]
    fn float_join_with_an_integer_use_keeps_its_type() {
        let _on = on();
        let mut m = Module::default();
        let [entry, left, right, join] = std::array::from_fn(|_| m.new_block());
        let f32t = m.float();
        let i32t = m.int(32);
        let fptr = m.global("in", f32t, 3);
        let iptr = m.global("bits", i32t, 3);
        let a = m.load(entry, fptr);
        let ia = m.cast(entry, Cast::Bitcast, a, i32t);
        let zero = m.f32(0);
        let c = m.cmp(entry, pred::OGT, a, zero);
        m.terminate(entry, Term::CondBr(c, left, right));
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        let phi = m.phi(join, i32t);
        let k = m.i32(7);
        m.set_phi(phi, vec![(ia, left), (k, right)]);
        let back = m.cast(join, Cast::Bitcast, phi, f32t);
        m.store(join, fptr, back);
        m.store(join, iptr, phi);
        m.terminate(join, Term::Ret);
        assert!(!m.retype_float_joins());
        assert_eq!(m.insts[inst(phi) as usize].ty, i32t);
    }

    /// Wave 11C: masks, `Ubfe` compares and clamps that only the known bits
    /// decide, in `simplify_integer` and the lattice strip, and none of them
    /// with `LARP_W11C_DXIL_OPT` off.
    #[test]
    fn known_bits_decide_masks_field_compares_and_clamps() {
        let _on = on();
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let ptr = s.m.global("offset", i32t, 3);
        let x = s.m.load(b, ptr);
        let bit = s.m.i32(0x100);
        let set = s.m.bin(b, Bin::Or, x, bit);
        let kept = s.m.bin(b, Bin::And, set, bit);
        let (width, offset) = (s.m.i32(4), s.m.i32(8));
        let field = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[width, offset, x]);
        let sixteen = s.m.i32(16);
        let eq = s.m.cmp(b, pred::EQ, field, sixteen);
        let ult = s.m.cmp(b, pred::IULT, field, sixteen);
        let low = s.m.i32(0xF);
        let nibble = s.m.bin(b, Bin::And, x, low);
        let sub = s.m.bin(b, Bin::Sub, bit, nibble);
        // 0x100 - (x & 15) is in 0xF1..=0x100: known bits give at most 0x1FF.
        let clamp = umin(&mut s, b, sub, 0x1FF);
        let tight = umin(&mut s, b, sub, 0x1FE);
        for v in [kept, clamp, tight] {
            s.m.store(b, ptr, v);
        }
        s.m.terminate(b, Term::Ret);
        let (no, yes) = (s.m.bool(false), s.m.bool(true));
        let k = s.m.k(i32t, 32, 0x100);
        with_w11c(false, || {
            for v in [kept, eq, ult, clamp, tight] {
                assert_eq!(s.m.simplify_integer(inst(v), &mut false), None);
            }
            assert!(!s.m.strip_redundant_u32_clamps());
        });
        with_w11c(true, || {
            for (v, expected) in
                [(kept, Some(k)), (eq, Some(no)), (ult, Some(yes)), (clamp, Some(sub)), (tight, None)]
            {
                assert_eq!(s.m.simplify_integer(inst(v), &mut false), expected);
            }
            assert!(s.m.strip_redundant_u32_clamps());
        });
        let clamps = s.m.blocks[b]
            .body
            .iter()
            .filter(|&&i| s.m.umin_limit(&s.m.insts[i as usize].op).is_some())
            .count();
        assert_eq!(clamps, 1, "only the clamp the known bits cannot prove stays");
        assert_eq!(s.m.verify(), Ok(()));
    }

    /// Every concrete sum and difference of values that fit two partially
    /// known 3-bit operands fits their known bits.
    #[test]
    fn known_bits_of_sums_and_differences_are_sound() {
        let all = mask(3);
        let partial: Vec<KnownBits> = (0..27u32)
            .map(|n| {
                let (mut zero, mut one) = (0, 0);
                for bit in 0..3 {
                    match n / 3u32.pow(bit) % 3 {
                        1 => zero |= 1 << bit,
                        2 => one |= 1 << bit,
                        _ => {}
                    }
                }
                KnownBits { zero, one }
            })
            .collect();
        let fits = |k: KnownBits, v: u64| v & k.zero == 0 && v & k.one == k.one;
        for &x in &partial {
            for &y in &partial {
                let sum = KnownBits::add_carry(x, y, true, false, all);
                let not_y = KnownBits { zero: y.one, one: y.zero };
                let diff = KnownBits::add_carry(x, not_y, false, true, all);
                assert_eq!(sum.zero & sum.one, 0);
                for u in (0..8).filter(|&u| fits(x, u)) {
                    for v in (0..8).filter(|&v| fits(y, v)) {
                        assert!(fits(sum, (u + v) & all), "{x:?} + {y:?}");
                        assert!(fits(diff, u.wrapping_sub(v) & all), "{x:?} - {y:?}");
                    }
                }
            }
        }
    }

    /// Every partially known value of `bits` bits (each bit zero, one or
    /// unknown).
    fn partial(bits: u32) -> Vec<KnownBits> {
        (0..3u32.pow(bits))
            .map(|n| {
                let (mut zero, mut one) = (0, 0);
                for bit in 0..bits {
                    match n / 3u32.pow(bit) % 3 {
                        1 => zero |= 1 << bit,
                        2 => one |= 1 << bit,
                        _ => {}
                    }
                }
                KnownBits { zero, one }
            })
            .collect()
    }

    fn fits(k: KnownBits, v: u64) -> bool {
        v & k.zero == 0 && v & k.one == k.one
    }

    /// Products, arithmetic shifts and every integer compare of concrete
    /// 4-bit values fit (or agree with) what the known bits of partially
    /// known operands say, and the rules know more than the old ones did.
    #[test]
    fn known_bits_of_products_shifts_and_signed_compares_are_sound() {
        const BITS: u32 = 4;
        let all = mask(BITS);
        let signed = |u: u64| if u >> (BITS - 1) & 1 != 0 { u as i64 - 16 } else { u as i64 };
        let preds = [
            pred::EQ,
            pred::NE,
            pred::IUGT,
            pred::IUGE,
            pred::IULT,
            pred::IULE,
            pred::SGT,
            pred::SGE,
            pred::SLT,
            pred::SLE,
        ];
        let holds = |p: u8, u: u64, v: u64| match p {
            pred::EQ => u == v,
            pred::NE => u != v,
            pred::IUGT => u > v,
            pred::IUGE => u >= v,
            pred::IULT => u < v,
            pred::IULE => u <= v,
            pred::SGT => signed(u) > signed(v),
            pred::SGE => signed(u) >= signed(v),
            pred::SLT => signed(u) < signed(v),
            _ => signed(u) <= signed(v),
        };
        let values = partial(BITS);
        let (mut decided_signed, mut low_product) = (0, 0);
        for &x in &values {
            for s in 0..BITS {
                let shifted = KnownBits::ashr(x, s, BITS);
                assert_eq!(shifted.zero & shifted.one, 0);
                for u in (0..16).filter(|&u| fits(x, u)) {
                    assert!(fits(shifted, (signed(u) >> s) as u64 & all), "{x:?} >> {s}");
                }
            }
            for &y in &values {
                let product = KnownBits::mul(x, y, BITS);
                assert_eq!(product.zero & product.one, 0);
                let old = (x.trailing_zeros(BITS) + y.trailing_zeros(BITS)).min(BITS);
                assert_eq!(product.zero & mask(old), mask(old));
                low_product += usize::from(product.one != 0 || product.zero != mask(old));
                let decided = preds.map(|p| KnownBits::decide_cmp(p, x, y, BITS));
                decided_signed += decided[6..].iter().filter(|d| d.is_some()).count();
                for u in (0..16).filter(|&u| fits(x, u)) {
                    for v in (0..16).filter(|&v| fits(y, v)) {
                        assert!(fits(product, (u * v) & all), "{x:?} * {y:?}");
                        for (&p, d) in preds.iter().zip(decided) {
                            if let Some(d) = d {
                                assert_eq!(d, holds(p, u, v), "{p} {x:?} {y:?}");
                            }
                        }
                    }
                }
            }
        }
        assert!(decided_signed > 0 && low_product > 0);
    }

    /// `Ubfe` fields at a constant offset carry the bits of their source
    /// (`width + offset` past 32 reads `x >> offset`), and a signed compare
    /// of a field against a negative constant folds; `IMad` of even values
    /// stays even.
    #[test]
    fn known_bits_follow_fields_mads_and_signs() {
        let _on = on();
        for (w, o) in [(4u32, 8u32), (8, 28), (31, 1), (1, 31), (16, 16)] {
            let x = KnownBits { zero: 0x5555_5555, one: 0xAAAA_AAAA };
            let f = KnownBits::ubfe(x, w, o);
            let k = (0xAAAA_AAAAu64 >> o) & mask(w.min(32 - o));
            assert_eq!(f, KnownBits::constant(k, mask(32)), "ubfe({w}, {o})");
        }
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let ptr = s.m.global("offset", i32t, 3);
        let x = s.m.load(b, ptr);
        let (width, offset) = (s.m.i32(4), s.m.i32(8));
        let bit = s.m.i32(0x100);
        let set = s.m.bin(b, Bin::Or, x, bit);
        // bit 8 of `set` is one: its field at offset 8 is odd
        let field = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[width, offset, set]);
        let one = s.m.i32(1);
        let odd = s.m.bin(b, Bin::And, field, one);
        let minus = s.m.i32(-1i32 as u32);
        let sgt = s.m.cmp(b, pred::SGT, field, minus);
        let two = s.m.i32(2);
        let even = s.m.bin(b, Bin::Shl, x, two);
        let mad = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 48, &[even, x, even]);
        let low = s.m.bin(b, Bin::And, mad, one);
        for v in [odd, low] {
            s.m.store(b, ptr, v);
        }
        s.m.terminate(b, Term::Ret);
        let (yes, kone, kzero) = (s.m.bool(true), s.m.k(i32t, 32, 1), s.m.k(i32t, 32, 0));
        with_w11c(false, || {
            for v in [odd, sgt, low] {
                assert_eq!(s.m.simplify_integer(inst(v), &mut false), None);
            }
        });
        with_w11c(true, || {
            for (v, expected) in [(odd, kone), (sgt, yes), (low, kzero)] {
                assert_eq!(s.m.simplify_integer(inst(v), &mut false), Some(expected));
            }
        });
        assert_eq!(s.m.verify(), Ok(()));
    }

    #[test]
    fn lattice_handles_umad_countbits_tid_ubfe_and_nonwrapping_guards() {
        let _on = on();
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let ptr = s.m.global("out", i32t, 3);
        let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let (k4, k16, k32) = (s.m.i32(4), s.m.i32(16), s.m.i32(32));
        let umad = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 49, &[tid, k4, k16]);
        let cb = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[tid]);
        let ubfe = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[k16, k4, tid]);
        let ashr = s.m.bin(b, Bin::AShr, umad, k4);
        let sum = s.m.bin(b, Bin::Add, umad, cb);
        let carry = s.m.cmp(b, pred::IULT, sum, umad);
        let umax = s.op(b, "binary.i32", Attr::ReadNone, i32t, 39, &[sum, umad]);
        let sel = s.m.select(b, carry, umad, sum);
        let clamp_ubfe = umin(&mut s, b, ubfe, 63);
        let clamp_ashr = umin(&mut s, b, ashr, 256);
        let _ = k32;
        let bptr = s.m.global("b", s.t.i1, 3);
        s.m.store(b, bptr, carry);
        for v in [umax, sel, clamp_ubfe, clamp_ashr] {
            s.m.store(b, ptr, v);
        }
        s.m.terminate(b, Term::Ret);
        let hi = s.m.u32_upper_bounds();
        assert_eq!(bound_of(&s.m, umad, &hi), 1023 * 4 + 16);
        assert_eq!(bound_of(&s.m, cb, &hi), 32);
        assert_eq!(bound_of(&s.m, ubfe, &hi), 63);
        assert_eq!(bound_of(&s.m, ashr, &hi), (1023 * 4 + 16) >> 4);
        assert!(s.m.strip_redundant_u32_clamps());
        let stored: Vec<V> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match s.m.insts[id as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(stored, [s.m.bool(false), sum, sum, ubfe, ashr]);
        assert_eq!(s.m.verify(), Ok(()));
    }

    #[test]
    fn known_bits_ibfe_firstbitlo_dynamic_minmax_ubfe_and_shift_drop() {
        let _on = on();
        let x = KnownBits { zero: 0x0F0F_0F00, one: 0x00F0_F0F0 };
        // Extract bits 8..16: bits 12..16 are 0xF (sign=1), bits 8..12 are 0x0.
        let ib_neg_hi = KnownBits::ibfe(x, 8, 8);
        assert_eq!(ib_neg_hi, KnownBits::constant(0xFFFF_FFF0, mask(32)));
        // Extract bits 12..20: bits 16..20 are 0x0 (sign=0), bits 12..16 are 0xF.
        let ib_pos = KnownBits::ibfe(x, 8, 12);
        assert_eq!(ib_pos, KnownBits::constant(0x0000_000F, mask(32)));
        // Extract bits 4..12: bits 8..12 are 0x0 (sign=0), bits 4..8 are 0xF.
        let ib_neg = KnownBits::ibfe(x, 8, 4);
        assert_eq!(ib_neg, KnownBits::constant(0x0000_000F, mask(32)));

        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let ptr = s.m.global("in", i32t, 3);
        let v = s.m.load(b, ptr);
        let (k0, k4, k8, k15, k16, k255, k_hi) = (
            s.m.i32(0),
            s.m.i32(4),
            s.m.i32(8),
            s.m.i32(15),
            s.m.i32(16),
            s.m.i32(255),
            s.m.i32(0x100),
        );
        let lo_val = s.m.bin(b, Bin::And, v, k15);
        let hi_val = s.m.bin(b, Bin::Or, v, k_hi);
        let k_511 = s.m.i32(0x1FF);
        let k_neg1 = s.m.i32(-1i32 as u32);
        let k_top4 = s.m.i32(0xF000_0000);
        let hi_val_masked = s.m.bin(b, Bin::And, hi_val, k_511);
        let umin_dyn = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[lo_val, hi_val_masked]);
        let umax_dyn = s.op(b, "binary.i32", Attr::ReadNone, i32t, 39, &[lo_val, hi_val_masked]);
        let sgt_umin = s.op(b, "binary.i32", Attr::ReadNone, i32t, 37, &[lo_val, k_neg1]);
        let ubfe_peel = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[k8, k0, lo_val]);
        let ubfe_const = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[k4, k8, hi_val_masked]);
        let or_low = s.m.bin(b, Bin::Or, v, k15);
        let lshr_drop = s.m.bin(b, Bin::LShr, or_low, k4);
        let xor_hi = s.m.bin(b, Bin::Xor, v, k_top4);
        let shl_drop = s.m.bin(b, Bin::Shl, xor_hi, k4);
        let fbl = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi_val]);
        let fbl_clamp = umin(&mut s, b, fbl, 15);
        let _ = (k16, k255);
        s.m.terminate(b, Term::Ret);
        with_w11c(true, || {
            assert_eq!(s.m.simplify_integer(inst(umin_dyn), &mut false), Some(lo_val));
            assert_eq!(s.m.simplify_integer(inst(umax_dyn), &mut false), Some(hi_val_masked));
            assert_eq!(s.m.simplify_integer(inst(sgt_umin), &mut false), Some(lo_val));
            assert_eq!(s.m.simplify_integer(inst(ubfe_peel), &mut false), Some(lo_val));
            assert_eq!(s.m.simplify_integer(inst(ubfe_const), &mut false), Some(s.m.k(i32t, 32, 1)));
            assert_eq!(s.m.simplify_integer(inst(fbl_clamp), &mut false), Some(fbl));
            let mut c1 = false;
            assert_eq!(s.m.simplify_integer(inst(lshr_drop), &mut c1), None);
            assert!(c1 && matches!(s.m.op_of(lshr_drop), Some(&Op::Bin(Bin::LShr, src, _)) if src == v));
            let mut c2 = false;
            assert_eq!(s.m.simplify_integer(inst(shl_drop), &mut c2), None);
            assert!(c2 && matches!(s.m.op_of(shl_drop), Some(&Op::Bin(Bin::Shl, src, _)) if src == v));
        });
        assert_eq!(s.m.verify(), Ok(()));
    }

    #[test]
    fn negated_single_use_compares_invert_in_place() {
        // Every emitted predicate's inverse is its complement on all inputs,
        // NaNs included, and is never FALSE/TRUE/ONE.
        for p in (pred::OEQ..=pred::UNE).chain(pred::EQ..=pred::SLE) {
            let Some(q) = inverse_pred(p) else {
                assert!(p == pred::UEQ || p == pred::ONE, "{p}");
                continue;
            };
            assert!(!matches!(q, pred::FALSE | pred::TRUE | pred::ONE), "{p} -> {q}");
            assert_eq!(inverse_pred(q), (p != pred::ONE).then_some(p));
            if p < pred::EQ {
                let vals = [f32::NAN, -1.0, -0.0, 0.0, 1.0];
                for a in vals {
                    for b in vals {
                        assert_ne!(fcmp(p, a, b), fcmp(q, a, b), "{p} {a} {b}");
                    }
                }
            } else {
                for a in [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
                    for b in [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
                        assert_ne!(icmp(p, a, b), icmp(q, a, b), "{p} {a} {b}");
                    }
                }
            }
        }

        let _on = on();
        let mut s = Shader::new(false);
        let b = s.entry;
        let next = s.m.new_block();
        let done = s.m.new_block();
        let (i32t, f32t, i1t) = (s.t.i32, s.t.f32, s.t.i1);
        let fp = s.m.global("f", f32t, 3);
        let ip = s.m.global("i", i32t, 3);
        let bp = s.m.global("b", i1t, 3);
        let (fx, fy) = (s.m.load(b, fp), s.m.load(b, fp));
        let (ix, iy) = (s.m.load(b, ip), s.m.load(b, ip));
        let t = s.m.bool(true);
        // Single use: inverted where it stands.
        let ogt = s.m.cmp(b, pred::OGT, fx, fy);
        let not_ogt = s.m.bin(b, Bin::Xor, ogt, t);
        // `true` on the left, read by a branch.
        let slt = s.m.cmp(b, pred::SLT, ix, iy);
        let not_slt = s.m.bin(b, Bin::Xor, t, slt);
        // Read twice: kept.
        let ult = s.m.cmp(b, pred::IULT, ix, iy);
        let not_ult = s.m.bin(b, Bin::Xor, ult, t);
        // `UEQ`'s inverse is `ONE`, never emitted: kept.
        let ueq = s.m.cmp(b, pred::UEQ, fx, fy);
        let not_ueq = s.m.bin(b, Bin::Xor, ueq, t);
        // Not a negation: kept.
        let eq = s.m.cmp(b, pred::EQ, ix, iy);
        let x_eq = s.m.bin(b, Bin::Xor, eq, ult);
        for v in [not_ogt, not_ult, ult, not_ueq, x_eq] {
            s.m.store(b, bp, v);
        }
        s.m.terminate(b, Term::CondBr(not_slt, next, done));
        s.m.store(next, bp, not_ogt);
        s.m.terminate(next, Term::Br(done));
        s.m.terminate(done, Term::Ret);
        with_bitcode_passes(false, || assert!(!s.m.invert_negated_compares()));
        assert!(s.m.invert_negated_compares());
        assert!(matches!(s.m.op_of(ogt), Some(&Op::Cmp(pred::ULE, a, c)) if (a, c) == (fx, fy)));
        assert!(matches!(s.m.op_of(slt), Some(&Op::Cmp(pred::SGE, a, c)) if (a, c) == (ix, iy)));
        assert!(matches!(s.m.op_of(ult), Some(&Op::Cmp(pred::IULT, ..))));
        assert!(matches!(s.m.op_of(ueq), Some(&Op::Cmp(pred::UEQ, ..))));
        assert!(matches!(s.m.op_of(eq), Some(&Op::Cmp(pred::EQ, ..))));
        assert!(matches!(s.m.blocks[b].term, Some(Term::CondBr(c, _, _)) if c == slt));
        let stored = |m: &Module, blk: usize| -> Vec<V> {
            m.blocks[blk]
                .body
                .iter()
                .filter_map(|&id| match m.insts[id as usize].op {
                    Op::Store(_, v) => Some(v),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(stored(&s.m, b), [ogt, not_ult, ult, not_ueq, x_eq]);
        assert_eq!(stored(&s.m, next), [ogt]);
        for gone in [not_ogt, not_slt] {
            let V::Inst(g) = gone else { unreachable!() };
            assert!(!s.m.blocks.iter().any(|blk| blk.body.contains(&g)));
        }
        assert!(!s.m.invert_negated_compares());
        assert_eq!(s.m.verify(), Ok(()));
    }

    fn fcmp(p: u8, a: f32, b: f32) -> bool {
        let unordered = a.is_nan() || b.is_nan();
        let (lt, eq, gt) = (a < b, a == b, a > b);
        match p {
            pred::OEQ => eq,
            pred::OGT => gt,
            pred::OGE => gt || eq,
            pred::OLT => lt,
            pred::OLE => lt || eq,
            pred::ONE => lt || gt,
            pred::ORD => !unordered,
            pred::UNO => unordered,
            pred::UEQ => unordered || eq,
            pred::UGT => unordered || gt,
            pred::UGE => unordered || gt || eq,
            pred::ULT => unordered || lt,
            pred::ULE => unordered || lt || eq,
            pred::UNE => unordered || !eq,
            _ => unreachable!(),
        }
    }

    fn icmp(p: u8, a: u32, b: u32) -> bool {
        let (sa, sb) = (a as i32, b as i32);
        match p {
            pred::EQ => a == b,
            pred::NE => a != b,
            pred::IUGT => a > b,
            pred::IUGE => a >= b,
            pred::IULT => a < b,
            pred::IULE => a <= b,
            pred::SGT => sa > sb,
            pred::SGE => sa >= sb,
            pred::SLT => sa < sb,
            pred::SLE => sa <= sb,
            _ => unreachable!(),
        }
    }
}
