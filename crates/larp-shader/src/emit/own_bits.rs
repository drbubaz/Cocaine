//! Wave ORs that only steer a loop over each lane's own bits.
//!
//! The title's light loops are "scalarised": the lanes' light masks are ORed over the wave and
//! the wave walks the set bits of the result together, each lane working only where its own
//! mask has the bit:
//!
//! ```text
//! merged = WaveActiveBitOr(mask);            // over the lanes that run
//! while (merged != 0) {
//!     bit = firstbitlow(merged);
//!     if (mask & (1 << bit)) { ... }         // the body
//!     merged ^= 1 << bit;
//! }
//! ```
//!
//! A console wave64 program in two host waves of 32 cannot exchange the halves' ORs where not
//! every lane runs (a group barrier must be reached by every thread). It does not have to: as
//! one thread runs it, the loop visits the bits of `merged` in rising order and does something
//! only at the bits of the thread's own mask, so any `merged` that holds the thread's own bits
//! gives that thread the same run. The host wave's own OR is such a value.
//!
//! That holds only if the OR is used for nothing else, and if a round of the loop at a bit the
//! thread does not have leaves nothing behind. [`find`] proves both for each wave OR, with no
//! instruction sequence taken on trust:
//!
//! - the OR and what derives from it as "the bits still to visit" (copies, the loop's join, the
//!   first-lane read of it, the set less the visited bit) are read only by the loop's own
//!   steps: the test for an empty set, the lowest set bit, the removal of that bit, the test
//!   that ends the loop;
//! - the lane's test is its own bit of the very value that was ORed, and "the body" is what a
//!   lane only reaches with that test true in the same round;
//! - outside the body the loop has no side effect and no cross-lane step, writes nothing that
//!   is read after the loop or carried into a later round, and is left only by the test for
//!   "no bits left";
//! - no lane mask that depends on the test is used outside the round that made it.
//!
//! Anything else is refused there as before ("a wave reduction where not every lane runs") and
//! left to the forms of the program in which every lane runs that code (`emit`'s retries: the
//! skips left out, the branches around it taken wave-wide), where the halves do exchange.
//!
//! The thread's own bits alone are such a value too ([`find_alone`]). A wave that goes through
//! the OR's bits together has a round for every bit any lane has, and in it only the lanes with
//! that bit work; a lane alone goes through as many rounds as it has bits, and the lanes work at
//! the same time, each at a bit of its own. That is less where the lanes' masks have little in
//! common, and it asks more of the body: no step in it may ask another lane, which is at another
//! bit then.

use std::collections::{HashMap, HashSet};

use super::wave::{self, Op, Shape};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};

type Why = &'static str;

const USED: Why = "a wave OR used as data";
const NO_LOOP: Why = "a wave OR that steers no loop over its bits";
const SHAPE: Why = "a loop over a wave OR's bits of another shape";
const TEST: Why = "a loop over a wave OR's bits whose lanes do not test their own bit";
const LEAVES: Why = "a value of a round over a wave OR's bits that outlives the round";
const EFFECT: Why = "an effect in a loop over a wave OR's bits outside the lanes' own bits";
const CROSS: Why = "a cross-lane step in a loop over a wave OR's bits outside the lanes' own bits";
const EXIT: Why = "a loop over a wave OR's bits left another way";
const STALE: Why = "a lane's own-bit test used outside its round";
const MASK: Why = "a wave OR over a mask a running lane may be outside";
const ALONE: Why = "a step between the lanes in a loop over a wave OR's bits";

/// What [`find`] proved.
#[derive(Debug, Default)]
pub(super) struct OwnBits {
    /// Wave ORs (the values their sections leave) a host wave may take over its own lanes.
    pub totals: HashSet<Value>,
    /// VGPR values of those loops that every lane of a host wave holds alike (the bits still
    /// to visit): a first-lane read of one is the lane's own value.
    pub alike: HashSet<Value>,
    /// The blocks of the loops each lane goes through alone ([`find_alone`]; empty for
    /// [`find`]): what a round makes of its bit is the lane's own there, not the wave's.
    pub alone: HashSet<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum User {
    Inst(usize, usize),
    Phi(usize, usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arg {
    Val(Value),
    K(u32),
    Other,
}

struct Ctx<'a> {
    p: &'a Program,
    st: &'a Structured,
    users: HashMap<Value, Vec<User>>,
    /// The instruction writing each value.
    def: HashMap<Value, (usize, usize)>,
    /// Values an instruction reads, directly or through joins.
    live: HashSet<Value>,
    idom: Vec<usize>,
    sections: Vec<HashMap<usize, wave::Section>>,
}

/// The values instruction `i` of block `b` uses: what its operands read, without EXEC (lane
/// masks are followed as booleans) and without the old value of a VGPR it writes, which only
/// lanes outside a guard keep.
fn used(p: &Program, st: &Structured, b: usize, i: usize) -> Vec<Value> {
    let inst = &p.blocks[b].insts[i];
    let ops = crate::ir::operand_reads(p, inst);
    let guarded = st.guards[b][i].is_some();
    inst.reads
        .iter()
        .filter(|&&(r, _)| match r {
            Reg::S(c) if c == EXEC || c == EXEC + 1 => false,
            Reg::V(_) => ops.contains(&r) || guarded,
            _ => true,
        })
        .map(|r| r.1)
        .collect()
}

fn value(inst: &Inst, op: &Operand) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

/// The sources of a scalar or unmodified vector operation.
fn args(inst: &Inst) -> Vec<Arg> {
    let src: &[Operand] = match &inst.fields {
        Fields::Sop { src, .. } => src,
        Fields::Valu(v)
            if v.dpp.is_none()
                && v.sdwa.is_none()
                && v.abs == 0
                && v.neg == 0
                && !v.clamp
                && v.omod == 0 =>
        {
            &v.src
        }
        _ => &[],
    };
    src.iter()
        .map(|o| match (value(inst, o), o) {
            (Some(v), _) => Arg::Val(v),
            (None, &Operand::Const(c)) => crate::resource::inline(c).map_or(Arg::Other, Arg::K),
            (None, &Operand::Literal(x)) => Arg::K(x),
            _ => Arg::Other,
        })
        .collect()
}

/// The other source of a two-source operation that reads `a`.
fn other(inst: &Inst, a: Value) -> Option<Arg> {
    match args(inst)[..] {
        [Arg::Val(x), o] if x == a => Some(o),
        [o, Arg::Val(x)] if x == a => Some(o),
        _ => None,
    }
}

/// The scalar (not SCC) or vector dword an instruction writes, if it writes one.
fn result(inst: &Inst) -> Option<Value> {
    let mut w = inst.writes.iter().filter(|w| w.0 != Reg::Scc);
    match (w.next(), w.next()) {
        (Some(&(_, v)), None) => Some(v),
        _ => None,
    }
}

/// The same test as `wave_local`'s and `Lower::inst`'s `effect`, and the messages a program
/// sends.
fn effect(inst: &Inst) -> bool {
    let name = inst.name();
    matches!(inst.fields, Fields::Exp { .. })
        || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
        || name.contains("store")
        || name.contains("atomic")
        || matches!(inst.fields, Fields::Ds { .. })
            && !(name.starts_with("ds_read") || name.starts_with("ds_swizzle") || name.contains("permute"))
        || matches!(name, "s_barrier" | "s_sendmsg" | "s_sendmsghalt")
}

impl Ctx<'_> {
    fn new<'a>(p: &'a Program, st: &'a Structured) -> Ctx<'a> {
        let mut users: HashMap<Value, Vec<User>> = HashMap::new();
        let mut def = HashMap::new();
        let mut live: HashSet<Value> = HashSet::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (k, phi) in block.phis.iter().enumerate() {
                for &a in &phi.args {
                    users.entry(a).or_default().push(User::Phi(b, k));
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for v in used(p, st, b, i) {
                    users.entry(v).or_default().push(User::Inst(b, i));
                    live.insert(v);
                }
                for &(_, w) in &inst.writes {
                    def.insert(w, (b, i));
                }
            }
        }
        // through joins
        let mut changed = true;
        while changed {
            changed = false;
            for block in &p.blocks {
                for phi in &block.phis {
                    if live.contains(&phi.value) {
                        for &a in &phi.args {
                            changed |= live.insert(a);
                        }
                    }
                }
            }
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        for (n, &b) in order.iter().enumerate() {
            index[b] = n;
        }
        let idom = crate::ir::idoms(&p.blocks, &order, &index);
        let sections = (0..p.blocks.len()).map(|b| wave::sections(p, b)).collect();
        Ctx {
            p,
            st,
            users,
            def,
            live,
            idom,
            sections,
        }
    }

    fn inst(&self, u: (usize, usize)) -> &Inst {
        &self.p.blocks[u.0].insts[u.1]
    }

    fn at(&self, u: (usize, usize)) -> usize {
        self.inst(u).machine.offset
    }

    /// Whether block `a` dominates block `b`.
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            let d = self.idom.get(b).copied().unwrap_or(usize::MAX);
            if d == b || d == usize::MAX {
                return false;
            }
            b = d;
        }
    }

    fn readers(&self, v: Value) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = self
            .users
            .get(&v)
            .into_iter()
            .flatten()
            .filter_map(|u| match *u {
                User::Inst(b, i) => Some((b, i)),
                User::Phi(..) => None,
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The joins reading `v` whose value something reads.
    fn joins(&self, v: Value) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = self
            .users
            .get(&v)
            .into_iter()
            .flatten()
            .filter_map(|u| match *u {
                User::Phi(b, k) if self.live.contains(&self.p.blocks[b].phis[k].value) => Some((b, k)),
                _ => None,
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The loop of header `h`: the blocks that reach one of its back edges without passing it.
    fn natural_loop(&self, h: usize) -> Vec<bool> {
        let mut inside = vec![false; self.p.blocks.len()];
        let mut work: Vec<usize> = self.p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| self.dominates(h, q))
            .collect();
        if work.is_empty() {
            return inside;
        }
        inside[h] = true;
        while let Some(b) = work.pop() {
            if inside[b] {
                continue;
            }
            inside[b] = true;
            work.extend(self.p.blocks[b].preds.iter().copied());
        }
        inside
    }

    /// Whether `b` holds only in lanes where `a` does.
    fn implied(&self, b: Bool, a: Atom, memo: &mut HashMap<Bool, bool>) -> bool {
        if b == Bool::FALSE {
            return true;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let r = match self.st.bools.node(b) {
            None => false,
            Some((x, lo, _)) if x == a => lo == Bool::FALSE,
            Some((_, lo, hi)) => self.implied(lo, a, memo) && self.implied(hi, a, memo),
        };
        memo.insert(b, r);
        r
    }

    /// The conditional branch reading `scc`, as (its place, the block it goes to when SCC is
    /// set, the other one).
    fn branch(&self, scc: Value) -> Option<((usize, usize), usize, usize)> {
        let [u] = self.readers(scc)[..] else {
            return None;
        };
        let Exit::Branch { taken, not_taken } = self.p.blocks[u.0].exit else {
            return None;
        };
        if u.1 + 1 != self.p.blocks[u.0].insts.len() {
            return None;
        }
        match self.inst(u).name() {
            "s_cbranch_scc1" => Some((u, taken, not_taken)),
            "s_cbranch_scc0" => Some((u, not_taken, taken)),
            _ => None,
        }
    }

    /// Whether instruction `i` of block `b` is a step between the lanes of the wave.
    fn crosses(&self, b: usize, i: usize) -> bool {
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        name.starts_with("ds_swizzle")
            || name.contains("permute")
            || name.starts_with("v_mbcnt")
            || name.contains("lane")
            || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
            || super::lower::reads_mask_as_data(self.st, inst)
            || self.sections[b].iter().any(|(&s, sec)| i >= s && i <= sec.end)
    }

    /// Whether `x` is a VGPR made lane by lane from scalars alone, with no old value kept
    /// outside EXEC: lanes with the same scalars hold the same in it.
    fn of_scalars(&self, x: Value) -> bool {
        let (p, st) = (self.p, self.st);
        let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
        let mut seen = HashSet::from([x]);
        let mut work = vec![x];
        while let Some(v) = work.pop() {
            // (none for a join and for what the wave starts with)
            let Some(&(b, i)) = self.def.get(&v) else {
                return false;
            };
            let inst = self.inst((b, i));
            let plain = matches!(&inst.fields, Fields::Valu(v)
                if !v.src.iter().any(|o| matches!(o, Operand::Const(251..=254))));
            if !plain || st.guards[b][i].is_some() || self.crosses(b, i) {
                return false;
            }
            let ops = crate::ir::operand_reads(p, inst);
            for &(r, w) in inst.reads.iter().filter(|r| ops.contains(&r.0)) {
                match r {
                    // (the lane runs it)
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => {}
                    Reg::V(_) if seen.insert(w) => work.push(w),
                    Reg::V(_) => {}
                    _ if is_mask(w) => return false,
                    _ => {}
                }
            }
        }
        true
    }

    /// Whether every lane may go through the loop `lp` ([`Self::site`]'s, which keeps `bits`
    /// alike) alone: its rounds are at the lane's own bits then, and at one time the lanes are
    /// at different ones. No step may ask the other lanes, but for a first-lane read the lowering
    /// takes from the lane anyway (`own`), of the bits still to visit, or of a VGPR made lane by
    /// lane from scalars alone: on the console every lane of the round holds the same, so the
    /// lane's own is what it reads. The sources of these reads are returned.
    fn alone(&self, lp: &[bool], bits: &[Value], own: &[Value]) -> Result<Vec<Value>, (usize, Why)> {
        let (p, st) = (self.p, self.st);
        let mut alike = Vec::new();
        for b in (0..p.blocks.len()).filter(|&b| lp[b]) {
            // a branch the wave takes together, or one that asks it whether a lane is left
            if st.wide.contains(&b) || st.left.contains_key(&b) {
                return Err((p.blocks[b].offset, ALONE));
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                let at = self.at((b, i));
                if matches!(inst.name(), "s_barrier" | "s_sendmsg" | "s_sendmsghalt")
                    || inst.write(Reg::Scc).is_some_and(|w| st.scc_some.contains_key(&w) && self.live.contains(&w))
                {
                    return Err((at, ALONE));
                }
                if !self.crosses(b, i) {
                    continue;
                }
                match args(inst)[..] {
                    _ if inst.name() != "v_readfirstlane_b32" => return Err((at, ALONE)),
                    _ if result(inst).is_some_and(|w| own.contains(&w)) => {}
                    [Arg::Val(x)] if bits.contains(&x) || self.of_scalars(x) => alike.push(x),
                    _ => return Err((at, ALONE)),
                }
            }
        }
        Ok(alike)
    }

    /// One wave OR `t` of `x` over the lanes of `mask`, left by a section of block `sb`: the
    /// VGPR values its loop keeps alike and the loop's blocks, or where and why it is not such a
    /// loop.
    fn site(&self, sb: usize, t: Value, x: Value, mask: Value) -> Result<(Vec<Value>, Vec<bool>), (usize, Why)> {
        let p = self.p;
        let st = self.st;
        let n = p.blocks.len();
        let here = p.blocks[sb].offset;
        let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
        // every lane that runs the section is one of the lanes ORed
        let &mb = st.masks.get(&mask).ok_or((here, MASK))?;
        if st.bools.meet(&[(st.reach[sb], true), (mb, false)]) {
            return Err((here, MASK));
        }
        // ---- the bits still to visit, and the loop's own steps ----
        let mut rem: HashSet<Value> = HashSet::from([t]);
        let mut pattern: HashSet<(usize, usize)> = HashSet::new();
        let mut alike: Vec<Value> = Vec::new();
        // an unguarded copy
        let copy = |u: (usize, usize)| -> Option<Value> {
            let i = self.inst(u);
            (matches!(i.name(), "v_mov_b32" | "s_mov_b32") && args(i).len() == 1 && st.guards[u.0][u.1].is_none())
                .then(|| result(i))
                .flatten()
        };
        let mut init = vec![t];
        // (SCC, whether it is set when the OR is empty)
        let mut zero: Option<(Value, bool)> = None;
        for u in self.readers(t) {
            let i = self.inst(u);
            let name = i.name();
            if matches!(name, "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32")
                && other(i, t) == Some(Arg::K(0))
                && zero.is_none()
                && let Some(scc) = i.write(Reg::Scc)
            {
                zero = Some((scc, name.contains("_eq_")));
                rem.insert(scc);
            } else if let Some(w) = copy(u) {
                init.push(w);
                rem.insert(w);
                if matches!(i.writes[0].0, Reg::V(_)) {
                    alike.push(w);
                }
            } else {
                return Err((self.at(u), USED));
            }
            pattern.insert(u);
        }
        // the loop's join of them
        let mut join: Option<(usize, usize)> = None;
        for &v in &init {
            if v != t
                && let Some(&u) = self.readers(v).first()
            {
                return Err((self.at(u), USED));
            }
            for j in self.joins(v) {
                if join.is_some_and(|q| q != j) {
                    return Err((p.blocks[j.0].offset, USED));
                }
                join = Some(j);
            }
        }
        let (h, k) = join.ok_or((here, NO_LOOP))?;
        let phi = &p.blocks[h].phis[k];
        let r = phi.value;
        rem.insert(r);
        let head = p.blocks[h].offset;
        let lp = self.natural_loop(h);
        if !lp[h] || lp[sb] {
            return Err((head, NO_LOOP));
        }
        // the set as a scalar: the first lane's copy of it
        let cur = if matches!(phi.reg, Reg::V(_)) {
            alike.push(r);
            let [u] = self.readers(r)[..] else {
                return Err((head, USED));
            };
            let i = self.inst(u);
            if i.name() != "v_readfirstlane_b32" || args(i).len() != 1 || !lp[u.0] {
                return Err((self.at(u), USED));
            }
            pattern.insert(u);
            let c = result(i).ok_or((self.at(u), SHAPE))?;
            if !self.joins(r).is_empty() {
                return Err((head, USED));
            }
            c
        } else {
            r
        };
        rem.insert(cur);
        // its lowest bit, the set without it, the tests for "that was the last"
        let mut idx: Option<Value> = None;
        let mut next: Option<(Value, Value)> = None;
        // (SCC, whether it is set while bits remain)
        let mut more: Vec<(Value, bool)> = Vec::new();
        let mut bits: Vec<Value> = Vec::new();
        for u in self.readers(cur) {
            let i = self.inst(u);
            let name = i.name();
            if !lp[u.0] {
                return Err((self.at(u), USED));
            }
            match (name, &args(i)[..]) {
                ("s_ff1_i32_b32", [Arg::Val(_)]) if idx.is_none() => idx = result(i),
                ("s_xor_b32", _) | ("s_andn2_b32", [Arg::Val(_), Arg::Val(_)]) if next.is_none() => {
                    let bit = match (name, &args(i)[..]) {
                        ("s_andn2_b32", [Arg::Val(c), Arg::Val(b)]) if *c == cur && *b != cur => *b,
                        ("s_xor_b32", _) => match other(i, cur) {
                            Some(Arg::Val(b)) if b != cur => b,
                            _ => return Err((self.at(u), USED)),
                        },
                        _ => return Err((self.at(u), USED)),
                    };
                    let w = result(i).ok_or((self.at(u), SHAPE))?;
                    next = Some((w, bit));
                    bits.push(bit);
                    if let Some(scc) = i.write(Reg::Scc) {
                        more.push((scc, true));
                        rem.insert(scc);
                    }
                }
                ("s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32", _) => {
                    let (Some(Arg::Val(b)), Some(scc)) = (other(i, cur), i.write(Reg::Scc)) else {
                        return Err((self.at(u), USED));
                    };
                    bits.push(b);
                    more.push((scc, name.contains("_lg_")));
                    rem.insert(scc);
                }
                _ => return Err((self.at(u), USED)),
            }
            pattern.insert(u);
        }
        if cur != r && !self.joins(cur).is_empty() {
            return Err((head, USED));
        }
        let (Some(idx), Some((nx, bit))) = (idx, next) else {
            return Err((head, SHAPE));
        };
        if bits.iter().any(|&b| b != bit) {
            return Err((head, SHAPE));
        }
        // the bit: 1 shifted by the lowest set bit's number (a shift takes five bits of it)
        let made = |v: Value| self.def.get(&v).map(|&u| (u, self.inst(u)));
        let shifted = match made(bit) {
            Some((u, i)) if i.name() == "s_lshl_b32" && lp[u.0] => match args(i)[..] {
                [Arg::K(1), Arg::Val(sh)] => Some(sh),
                _ => None,
            },
            _ => None,
        };
        let by_idx = shifted.is_some_and(|sh| {
            sh == idx
                || made(sh).is_some_and(|(_, i)| i.name() == "s_and_b32" && other(i, idx) == Some(Arg::K(31)))
        });
        if !by_idx {
            return Err((head, SHAPE));
        }
        // the set less the bit: back into the join, or tested for empty
        rem.insert(nx);
        let mut nexts = vec![nx];
        for u in self.readers(nx) {
            let i = self.inst(u);
            let name = i.name();
            if matches!(name, "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32")
                && other(i, nx) == Some(Arg::K(0))
                && let Some(scc) = i.write(Reg::Scc)
            {
                more.push((scc, name.contains("_lg_")));
                rem.insert(scc);
            } else if let Some(w) = copy(u) {
                nexts.push(w);
                rem.insert(w);
                if matches!(i.writes[0].0, Reg::V(_)) {
                    alike.push(w);
                }
            } else {
                return Err((self.at(u), USED));
            }
            pattern.insert(u);
        }
        for &v in &nexts {
            if v != nx
                && let Some(&u) = self.readers(v).first()
            {
                return Err((self.at(u), USED));
            }
            if self.joins(v).iter().any(|&j| j != (h, k)) {
                return Err((head, USED));
            }
        }
        for (q, a) in p.blocks[h].preds.iter().zip(&phi.args) {
            let ok = if lp[*q] { nexts.contains(a) } else { init.contains(a) };
            if !ok {
                return Err((head, SHAPE));
            }
        }
        // the loop goes on while bits remain and is left when none does
        let mut leaves: HashSet<usize> = HashSet::new();
        for &(scc, set_while_more) in &more {
            if !self.joins(scc).is_empty() {
                return Err((head, USED));
            }
            if self.readers(scc).is_empty() {
                continue;
            }
            let (u, set, clear) = self.branch(scc).ok_or((head, USED))?;
            let (on, out) = if set_while_more { (set, clear) } else { (clear, set) };
            if !lp[u.0] || !lp[on] || lp[out] {
                return Err((self.at(u), SHAPE));
            }
            leaves.insert(u.0);
            pattern.insert(u);
        }
        if leaves.is_empty() {
            return Err((head, SHAPE));
        }
        // "no bit at all" skips the loop; what lies between that test and the loop runs only
        // when there is one
        let mut pre = vec![false; n];
        if let Some((scc, set_when_empty)) = zero {
            if !self.joins(scc).is_empty() {
                return Err((here, USED));
            }
            if !self.readers(scc).is_empty() {
                let (u, set, clear) = self.branch(scc).ok_or((here, USED))?;
                let (none, some) = if set_when_empty { (set, clear) } else { (clear, set) };
                if none == some || lp[u.0] {
                    return Err((self.at(u), SHAPE));
                }
                if some != h {
                    if p.blocks[some].preds[..] != [u.0] || !self.dominates(some, h) {
                        return Err((self.at(u), SHAPE));
                    }
                    for b in 0..n {
                        pre[b] = self.dominates(some, b) && !self.dominates(h, b);
                    }
                    for b in (0..n).filter(|&b| pre[b]) {
                        let inside = match p.blocks[b].exit {
                            Exit::End | Exit::Indirect => false,
                            ref e => e.successors().iter().all(|&s| pre[s] || s == h),
                        };
                        if !inside {
                            return Err((p.blocks[b].offset, SHAPE));
                        }
                    }
                }
                pattern.insert(u);
            }
        }
        // ---- the lane's test of its own bit ----
        // (the atom of the compare, its block, its index)
        let mut tests: Vec<(Atom, usize, usize)> = Vec::new();
        for u in self.readers(bit) {
            let i = self.inst(u);
            if i.name() != "v_and_b32" || other(i, bit) != Some(Arg::Val(x)) || st.guards[u.0][u.1].is_some() {
                continue;
            }
            let Some(y) = result(i) else { continue };
            for c in self.readers(y) {
                let ci = self.inst(c);
                if matches!(
                    ci.name(),
                    "v_cmp_ne_u32" | "v_cmpx_ne_u32" | "v_cmp_lg_u32" | "v_cmpx_lg_u32" | "v_cmp_ne_i32" | "v_cmpx_ne_i32"
                        | "v_cmp_lg_i32" | "v_cmpx_lg_i32"
                ) && other(ci, y) == Some(Arg::K(0))
                    && lp[c.0]
                {
                    tests.extend(ci.writes.iter().map(|w| (Atom::Lane(w.1), c.0, c.1)));
                }
            }
        }
        if tests.is_empty() {
            return Err((head, TEST));
        }
        let mut memo: Vec<HashMap<Bool, bool>> = vec![HashMap::new(); tests.len()];
        // what a lane only reaches with its own bit set, in the round of that test
        let mut body_block = vec![false; n];
        for b in (0..n).filter(|&b| lp[b]) {
            body_block[b] = tests.iter().enumerate().any(|(j, &(a, tb, _))| {
                b != tb && self.dominates(tb, b) && self.implied(st.reach[b], a, &mut memo[j])
            });
        }
        let body_inst = |b: usize, i: usize, memo: &mut Vec<HashMap<Bool, bool>>| {
            body_block[b]
                || lp[b]
                    && st.guards[b][i].is_some_and(|g| {
                        tests.iter().enumerate().any(|(j, &(a, tb, ti))| {
                            (b == tb && i > ti || b != tb && self.dominates(tb, b)) && self.implied(g, a, &mut memo[j])
                        })
                    })
        };
        // ---- a round outside the body leaves nothing behind ----
        for b in (0..n).filter(|&b| lp[b] || pre[b]) {
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if lp[b] && body_inst(b, i, &mut memo) {
                    continue;
                }
                let u = (b, i);
                for &(reg, w) in &inst.writes {
                    if rem.contains(&w) || is_mask(w) || matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                        continue;
                    }
                    for user in self.users.get(&w).into_iter().flatten() {
                        let stays = match *user {
                            User::Inst(b2, _) => lp[b2] || pre[b2],
                            User::Phi(b2, k2) => {
                                body_block[b2] || !self.live.contains(&p.blocks[b2].phis[k2].value)
                            }
                        };
                        if !stays {
                            return Err((self.at(u), LEAVES));
                        }
                    }
                }
                if pattern.contains(&u) {
                    continue;
                }
                if effect(inst) {
                    return Err((self.at(u), EFFECT));
                }
                if self.crosses(b, i) {
                    return Err((self.at(u), CROSS));
                }
                if used(p, st, b, i).iter().any(|v| rem.contains(v)) {
                    return Err((self.at(u), USED));
                }
            }
            // left only by "no bits left"; the body may leave it as it likes
            if lp[b] && !body_block[b] {
                let ok = match p.blocks[b].exit {
                    Exit::End | Exit::Indirect => false,
                    ref e => leaves.contains(&b) || e.successors().iter().all(|&s| lp[s]),
                };
                if !ok {
                    return Err((p.blocks[b].offset, EXIT));
                }
            }
        }
        // ---- no mask that depends on the test outlives its round ----
        let mut dep: HashSet<Atom> = tests.iter().map(|t| t.0).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for (&id, edges) in &st.phi_masks {
                if !dep.contains(&Atom::Phi(id))
                    && edges.iter().any(|&e| st.bools.support(e).iter().any(|a| dep.contains(a)))
                {
                    dep.insert(Atom::Phi(id));
                    changed = true;
                }
            }
        }
        let mut seen: HashMap<Bool, bool> = HashMap::new();
        let mut tainted = |b: Bool| -> bool {
            *seen
                .entry(b)
                .or_insert_with(|| st.bools.support(b).iter().any(|a| dep.contains(a)))
        };
        for b in 0..n {
            if lp[b] && tests.iter().any(|&(_, tb, _)| self.dominates(tb, b)) {
                continue;
            }
            let stale = st.guards[b].iter().flatten().any(|&g| tainted(g))
                || matches!(st.exits[b], LaneExit::Branch { when, .. } if tainted(when));
            if stale {
                return Err((p.blocks[b].offset, STALE));
            }
        }
        for (&v, &m) in &st.masks {
            if !tainted(m) {
                continue;
            }
            for user in self.users.get(&v).into_iter().flatten() {
                let outside = match *user {
                    User::Inst(b2, _) => !lp[b2],
                    User::Phi(b2, k2) => !lp[b2] && self.live.contains(&p.blocks[b2].phis[k2].value),
                };
                if outside {
                    return Err((head, STALE));
                }
            }
        }
        Ok((alike, lp))
    }
}

/// The wave ORs of `p` that only steer a loop over each lane's own bits (see the module
/// notes).
pub(super) fn find(p: &Program, st: &Structured) -> OwnBits {
    search(p, st, None)
}

/// Those of them whose loop each lane can go through alone, at its own bits: the OR is the
/// lane's own mask then. `own`: the first-lane reads the lowering takes from the lane
/// (`resource::Waterfall`).
pub(super) fn find_alone(p: &Program, st: &Structured, own: &[Value]) -> OwnBits {
    search(p, st, Some(own))
}

fn search(p: &Program, st: &Structured, alone: Option<&[Value]>) -> OwnBits {
    let mut out = OwnBits::default();
    let mut ctx: Option<Ctx> = None;
    for b in 0..p.blocks.len() {
        let sections = wave::sections(p, b);
        let mut starts: Vec<_> = sections.keys().copied().collect();
        starts.sort_unstable();
        for s in starts {
            let sec = &sections[&s];
            let mut left: Vec<_> = sec.shapes.iter().collect();
            left.sort_unstable_by_key(|(v, _)| v.0);
            for (&t, &shape) in left {
                let Shape::Active(Op::Or, x, mask, 0) = shape else {
                    continue;
                };
                let ctx = ctx.get_or_insert_with(|| Ctx::new(p, st));
                // (values only the section itself reads are not results)
                let inside = |u: &User| matches!(*u, User::Inst(b2, i) if b2 == b && i > s && i < sec.end);
                if ctx.users.get(&t).is_none_or(|us| us.iter().all(inside)) {
                    continue;
                }
                let found = ctx.site(b, t, x, mask).and_then(|(mut alike, lp)| {
                    if let Some(own) = alone {
                        alike.extend(ctx.alone(&lp, &alike, own)?);
                        out.alone.extend((0..lp.len()).filter(|&b| lp[b]));
                    }
                    Ok(alike)
                });
                if let Ok(alike) = found {
                    out.totals.insert(t);
                    out.alike.extend(alike);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::by_hash::{Lowering, enter_lowering};
    use crate::emit::lower::{self, int_image_load_tests::dxil_names};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    /// The body of a light only adds its number to `v3`: `v_add_nc_u32 v3, s2, v3`.
    const PLAIN: &[u32] = &[0x4A06_0602];
    /// What a first-lane read takes is made of the light's scalars: `v_mov_b32 v5, s2`,
    /// `v_add_nc_u32 v5, s48, v5`, `v_readfirstlane_b32 s20, v5`, `v_add_nc_u32 v3, s20, v3`.
    const OF_SCALARS: &[u32] = &[0x7E0A_0202, 0x4A0A_0A30, 0x7E28_0505, 0x4A06_0614];

    /// The title's light loop as 5a51983c7d66607b has it at 0xc0b0, over the masks `v0` of a wave
    /// of 32: their OR to `s3`, then a round for each bit, `body` where the lane has it (`s2` the
    /// bit's number, `s48` the bit). Its `v3` is stored in the end.
    fn light_loop(body: &[u32]) -> NativeProgram {
        let n = body.len() as u32;
        let mut words = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xBED8_037E, // s_mov_b32 s88, exec_lo
            0x7E6E_0300, // v_mov_b32 v55, v0
            0x7E06_0280, // v_mov_b32 v3, 0
            0xBE82_3DC1, 0x8703_0258, 0xD501_0001, 0x000E_6E80, 0x3802_02E9, 0xDE54_C101, 0x3802_02E9,
            0x9360_1201, 0x3802_02E9, 0x0009_2401, 0x3802_02FA, 0xFF09_4001, 0xD778_0002, 0x0201_0101,
            0x3802_0302, 0xD760_0003, 0x0001_0101, 0xBEFE_0302, // the OR of v55 to s3
            0xBF06_8003, // s_cmp_eq_u32 s3, 0
            0xBF85_0000 | (n + 15), // s_cbranch_scc1 end
            0x7E70_0203, // v_mov_b32 v56, s3
            0xBF82_0001, // s_branch round
            0x7E70_0202, // next: v_mov_b32 v56, s2
            0x7E5E_0538, // round: v_readfirstlane_b32 s47, v56
            0xBEB1_037E, // s_mov_b32 s49, exec_lo
            0xBE82_132F, // s_ff1_i32_b32 s2, s47
            0x8703_9F02, // s_and_b32 s3, s2, 31
            0x8F30_0381, // s_lshl_b32 s48, 1, s3
            0x3670_6E30, // v_and_b32 v56, s48, v55
            0x7DAA_7080, // v_cmpx_ne_u32 exec_lo, 0, v56
            0xBF88_0000 | n, // s_cbranch_execz skip
        ];
        words.extend_from_slice(body);
        words.extend([
            0xBEFE_0331, // skip: s_mov_b32 exec_lo, s49
            0x8902_2F30, // s_xor_b32 s2, s48, s47
            0xBF06_302F, // s_cmp_eq_u32 s47, s48
            0xBF84_0000 | (0x1_0000 - (n + 13)), // s_cbranch_scc0 next
            0xE070_0000, 0x8002_0300, // end: buffer_store_dword v3, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ]);
        let table = |user_data: u8, dwords: u32| RootParam {
            root: if dwords == 0 { RootType::Table } else { RootType::Constants },
            table_offset_dwords: 0,
            sgprs: dwords.max(1),
            base_register: 0,
            user_data,
            slot: u8::from(dwords == 0),
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 64,
            layout: vec![table(0, 4), table(4, 0)],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn found(body: &[u32]) -> (OwnBits, OwnBits, usize) {
        let native = light_loop(body);
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        (find(&p, &st), find_alone(&p, &st, &[]), p.blocks.len())
    }

    #[test]
    fn a_light_loop_can_be_gone_through_alone_unless_its_body_asks_another_lane() {
        for body in [PLAIN, OF_SCALARS] {
            let (together, alone, blocks) = found(body);
            assert_eq!((together.totals.len(), together.alone.len()), (1, 0));
            assert_eq!(alone.totals, together.totals);
            // the round, the body and the way to the next round; not what is before or after
            assert!(!alone.alone.is_empty() && alone.alone.len() < blocks);
            assert!(!alone.alone.contains(&0) && !alone.alone.contains(&(blocks - 1)));
            assert!(alone.alike.is_superset(&together.alike));
        }
        // the register made of scalars counts as the same in every lane, no other does
        assert_eq!(found(OF_SCALARS).1.alike.len(), found(PLAIN).1.alike.len() + 1);
        for body in [
            &[0x7E28_0500, 0x4A06_0614][..], // v_readfirstlane_b32 s20, v0: the lane's own number
            &[0xD765_0005, 0x0001_00C1, 0x4A06_0705], // v_mbcnt_lo_u32_b32 v5, -1, 0
            &[0xBF8A_0000], // s_barrier
        ] {
            let alone = found(body).1;
            assert!(alone.totals.is_empty() && alone.alike.is_empty() && alone.alone.is_empty(), "{body:x?}");
        }
    }

    #[test]
    fn a_lane_alone_needs_no_wave_operation() {
        let native = light_loop(OF_SCALARS);
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let wave_ops = |own_walks| {
            let _rule = enter_lowering(Lowering { own_walks, ..Lowering::default() });
            let shader = lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            });
            let names = dxil_names(&shader.unwrap().dxil);
            // (a lane may ask for its own number)
            let asks = |n: &String| n.starts_with("dx.op.wave") && n != "dx.op.waveGetLaneIndex";
            names.into_iter().filter(asks).collect::<Vec<_>>()
        };
        assert!(wave_ops(false).iter().any(|n| n.starts_with("dx.op.waveActiveBit")), "{:?}", wave_ops(false));
        assert_eq!(wave_ops(true), [] as [String; 0]);
    }
}
