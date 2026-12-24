//! Cross-block reuse of group-uniform heap descriptors, and coalescing and
//! narrowing of raw SRV loads (`LARP_REUSE_OPT`, default on; `0`, `off` or
//! `false` turns it off).
//!
//! GPL-3.0-or-later adaptation of `emit/bitcode/reuse.rs` (and of the
//! uniformity and control helpers of `emit/bitcode/uniformity.rs`) from the
//! larp-more-better v0.6.1 sibling fork, rewritten for Tequila's IR (its
//! three-operand [`Op::Bin`], its private globals and its lack of a shared
//! dominator-tree type outside `opt`). Everything iterates in block or
//! instruction order, or over `BTreeMap`s, so the emitted code never depends
//! on hashing.
//!
//! - [`descriptors`]: an identical `createHandleFromHeap` + `annotateHandle`
//!   pair (same function, same uniform-flagged, group-uniform index, same
//!   properties) moves to a dominating block only where every path from
//!   there must reach one of the pairs (so no path starts naming a descriptor
//!   it did not name), or to a loop's preheader when the loop's first
//!   iteration always runs it. Pairs past a `discard` never move.
//! - [`raw_loads`]: within a block, between writes, contiguous raw SRV reads
//!   of one view at a constant or provably non-wrapping offset join into one
//!   `mask = 3/7/15` read; dead trailing (and, when no wrap is proven, dead
//!   leading) components of a raw or structured read are dropped. A read
//!   never moves across a store, atomic, barrier or any other write.
//!
//! The module also holds [`Cfg`], a self-contained dominator and loop helper
//! that `d2` shares.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::OnceLock;

use super::opt::{Effect, map_operands};
use super::{
    Bin, Cast, Const, Inst, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, successors,
};

/// `LARP_REUSE_OPT` (default on; `0`, `off` or `false` turns it off).
pub(crate) fn reuse_opt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_REUSE_OPT"))
}

// ---------------------------------------------------------------------------
// Control flow: reverse postorder, dominators, natural loops.
// ---------------------------------------------------------------------------

/// The blocks reached from the entry in reverse postorder, their dominator
/// tree (as DFS intervals for O(1) queries) and the block of each reached
/// instruction.
pub(super) struct Cfg {
    /// Reached blocks, each after its dominators.
    pub(super) order: Vec<usize>,
    /// Position of each block in `order` (`usize::MAX`: unreached).
    pub(super) rank: Vec<usize>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub(super) preds: Vec<Vec<usize>>,
    /// Immediate dominators (`usize::MAX`: unreached; the entry is its own).
    pub(super) idom: Vec<usize>,
    /// Dominator-tree children, in reverse postorder.
    pub(super) children: Vec<Vec<usize>>,
    /// Per instruction: its reached block (`usize::MAX`: none).
    pub(super) owner: Vec<usize>,
    /// A branch names a block that does not exist, or a block lists an
    /// instruction that does not exist: passes leave such a module alone.
    pub(super) malformed: bool,
    spans: Vec<(usize, usize)>,
}

/// A natural loop: the blocks that reach one of its latches without passing
/// its header.
pub(super) struct CfgLoop {
    pub(super) header: usize,
    pub(super) latches: Vec<usize>,
    /// Per block: in the loop.
    pub(super) body: Vec<bool>,
    /// The predecessors of the header outside the loop, once per edge.
    pub(super) entries: Vec<usize>,
}

impl Cfg {
    pub(super) fn new(m: &Module) -> Self {
        let n = m.blocks.len();
        let mut cfg = Cfg {
            order: Vec::new(),
            rank: vec![usize::MAX; n],
            preds: vec![Vec::new(); n],
            idom: vec![usize::MAX; n],
            children: vec![Vec::new(); n],
            owner: vec![usize::MAX; m.insts.len()],
            malformed: false,
            spans: vec![(0, 0); n],
        };
        if n == 0 {
            return cfg;
        }
        let succs = |b: usize| successors(m.blocks[b].term);
        let mut seen = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if s >= n => cfg.malformed = true,
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        for (k, &b) in post.iter().enumerate() {
            cfg.rank[b] = k;
        }
        for &b in &post {
            for &s in succs(b).iter() {
                if s < n {
                    cfg.preds[s].push(b);
                }
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        cfg.idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &post[1..] {
                let mut new = usize::MAX;
                for &p in &cfg.preds[b] {
                    if cfg.idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while cfg.rank[x] > cfg.rank[y] {
                            x = cfg.idom[x];
                        }
                        while cfg.rank[y] > cfg.rank[x] {
                            y = cfg.idom[y];
                        }
                    }
                    new = x;
                }
                if new != usize::MAX && cfg.idom[b] != new {
                    cfg.idom[b] = new;
                    changed = true;
                }
            }
        }
        for &b in &post[1..] {
            let d = cfg.idom[b];
            cfg.children[d].push(b);
        }
        let mut sequence = 0;
        let mut work = vec![(0usize, false)];
        while let Some((b, exit)) = work.pop() {
            if exit {
                cfg.spans[b].1 = sequence;
            } else {
                cfg.spans[b].0 = sequence;
                sequence += 1;
                work.push((b, true));
                work.extend(cfg.children[b].iter().rev().map(|&c| (c, false)));
            }
        }
        for &b in &post {
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                if let Some(o) = cfg.owner.get_mut(i as usize) {
                    *o = b;
                }
            }
        }
        let insts = m.insts.len();
        cfg.malformed |= m
            .blocks
            .iter()
            .any(|blk| blk.phis.iter().chain(&blk.body).any(|&i| i as usize >= insts));
        cfg.order = post;
        cfg
    }

    pub(super) fn reached(&self, b: usize) -> bool {
        self.rank.get(b).is_some_and(|&r| r != usize::MAX)
    }

    /// Whether block `a` dominates block `b` (both reached).
    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        self.reached(a)
            && self.reached(b)
            && self.spans[a].0 <= self.spans[b].0
            && self.spans[b].0 < self.spans[a].1
    }

    /// Whether `v` is defined at the end of block `b`.
    pub(super) fn available(&self, v: V, b: usize) -> bool {
        match v {
            V::Inst(i) => self
                .owner
                .get(i as usize)
                .is_some_and(|&o| o != usize::MAX && self.dominates(o, b)),
            _ => true,
        }
    }

    /// Whether every retreating edge goes to a block that dominates its
    /// source (no cycle has two entries).
    pub(super) fn reducible(&self, m: &Module) -> bool {
        self.order.iter().all(|&b| {
            successors(m.blocks[b].term).iter().all(|&s| {
                !self.reached(s) || self.rank[s] > self.rank[b] || self.dominates(s, b)
            })
        })
    }

    /// The natural loops, by header in reverse postorder.
    pub(super) fn loops(&self) -> Vec<CfgLoop> {
        let n = self.rank.len();
        let mut loops = Vec::new();
        for &header in &self.order {
            let latches: Vec<usize> = self.preds[header]
                .iter()
                .copied()
                .filter(|&p| self.dominates(header, p))
                .collect();
            if latches.is_empty() {
                continue;
            }
            let mut body = vec![false; n];
            body[header] = true;
            let mut work = Vec::new();
            for &l in &latches {
                if !body[l] {
                    body[l] = true;
                    work.push(l);
                }
            }
            while let Some(u) = work.pop() {
                for &p in &self.preds[u] {
                    if !body[p] {
                        body[p] = true;
                        work.push(p);
                    }
                }
            }
            let entries = self.preds[header].iter().copied().filter(|&p| !body[p]).collect();
            loops.push(CfgLoop {
                header,
                latches,
                body,
                entries,
            });
        }
        loops
    }
}

// ---------------------------------------------------------------------------
// Small integer facts shared with `d2`.
// ---------------------------------------------------------------------------

pub(super) fn int_bits(m: &Module, ty: Ty) -> Option<u32> {
    match m.types.get(ty.0 as usize) {
        Some(TypeDef::Int(bits)) => Some(*bits),
        _ => None,
    }
}

fn inst_of(m: &Module, v: V) -> Option<&Inst> {
    let V::Inst(i) = v else { return None };
    m.insts.get(i as usize)
}

/// Low bits of the 32-bit integer `v` that are zero whatever the program reads.
pub(super) fn even_low_bits(m: &Module, v: V, depth: u32) -> u32 {
    if let Some((32, k)) = m.int_k(v) {
        return if k == 0 { 32 } else { (k as u32).trailing_zeros() };
    }
    let Some(inst) = inst_of(m, v) else { return 0 };
    if depth == 0 || int_bits(m, inst.ty) != Some(32) {
        return 0;
    }
    let low = |x: V| even_low_bits(m, x, depth - 1);
    match &inst.op {
        Op::Bin(Bin::Shl, a, s) => match m.int_k(*s) {
            Some((32, k)) if k < 32 => (low(*a) + k as u32).min(32),
            _ => 0,
        },
        Op::Bin(Bin::Mul, a, b) => (low(*a) + low(*b)).min(32),
        Op::Bin(Bin::And, a, b) => low(*a).max(low(*b)),
        Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => low(*a).min(low(*b)),
        Op::Select(_, t, f) => low(*t).min(low(*f)),
        Op::Cast(Cast::ZExt, a) => {
            let bits = int_bits(
                m,
                inst_of(m, *a)
                    .map(|i| i.ty)
                    .or_else(|| match *a {
                        V::Const(c) => m.consts.get(c as usize).map(|c| c.0),
                        _ => None,
                    })
                    .unwrap_or(inst.ty),
            )
            .unwrap_or(32);
            let z = low(*a);
            if z >= bits { 32 } else { z }
        }
        Op::Call(f, args) => match (
            m.funcs.get(*f as usize).map(|f| f.name.as_str()),
            args.as_slice(),
        ) {
            (Some("dx.op.binary.i32"), &[code, a, b])
                if matches!(m.int_k(code), Some((32, 39 | 40))) =>
            {
                low(a).min(low(b))
            }
            (Some("dx.op.tertiary.i32"), &[code, a, b, c])
                if matches!(m.int_k(code), Some((32, 48 | 49))) =>
            {
                (low(a) + low(b)).min(low(c)).min(32)
            }
            _ => 0,
        },
        _ => 0,
    }
}

/// An upper bound of the unsigned 32-bit integer `v`, when one is known.
pub(super) fn u32_max_bound(m: &Module, v: V, depth: u32) -> Option<u32> {
    if let Some((32, k)) = m.int_k(v) {
        return Some(k as u32);
    }
    let inst = inst_of(m, v)?;
    if depth == 0 || int_bits(m, inst.ty) != Some(32) {
        return None;
    }
    let bound = |x: V| u32_max_bound(m, x, depth - 1);
    match &inst.op {
        Op::Bin(Bin::And, a, b) => match (bound(*a), bound(*b)) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        },
        Op::Bin(Bin::LShr, a, s) => match m.int_k(*s) {
            Some((32, k)) if k < 32 => Some(bound(*a).unwrap_or(u32::MAX) >> k),
            _ => None,
        },
        // `x % k` for a constant `k != 0` (a zero divisor gives all ones on
        // D3D hardware, which this does not claim to bound).
        Op::Bin(Bin::URem, _, d) => match m.int_k(*d) {
            Some((32, k)) if k != 0 => Some(k as u32 - 1),
            _ => None,
        },
        Op::Bin(Bin::Add, a, b) => bound(*a)?.checked_add(bound(*b)?),
        Op::Bin(Bin::Mul, a, b) => bound(*a)?.checked_mul(bound(*b)?),
        Op::Bin(Bin::Shl, a, s) => match m.int_k(*s) {
            Some((32, k)) if k < 32 => bound(*a)?.checked_shl(k as u32),
            _ => None,
        },
        Op::Bin(Bin::Or, a, b) => {
            let x = bound(*a)?.max(bound(*b)?);
            Some(if x == 0 { 0 } else { u32::MAX >> x.leading_zeros() })
        }
        Op::Select(_, t, f) => Some(bound(*t)?.max(bound(*f)?)),
        Op::Cast(Cast::ZExt, x) => {
            let bits = int_bits(m, inst_of(m, *x).map(|i| i.ty).or_else(|| match *x {
                V::Const(c) => m.consts.get(c as usize).map(|c| c.0),
                _ => None,
            })?)?;
            (bits < 32).then(|| (1u32 << bits) - 1)
        }
        Op::Call(f, args) => match (
            m.funcs.get(*f as usize).map(|f| f.name.as_str()),
            args.as_slice(),
        ) {
            // `UMin` (opcode 40).
            (Some("dx.op.binary.i32"), &[code, a, b]) if m.int_k(code) == Some((32, 40)) => {
                match (bound(a), bound(b)) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                }
            }
            // `UMax` (opcode 39).
            (Some("dx.op.binary.i32"), &[code, a, b]) if m.int_k(code) == Some((32, 39)) => {
                Some(bound(a)?.max(bound(b)?))
            }
            // `UMad` (opcode 49).
            (Some("dx.op.tertiary.i32"), &[code, a, b, c]) if m.int_k(code) == Some((32, 49)) => {
                bound(a)?.checked_mul(bound(b)?)?.checked_add(bound(c)?)
            }
            // `Ubfe` (opcode 52).
            (Some("dx.op.tertiary.i32"), &[code, w, off, x]) if m.int_k(code) == Some((32, 52)) => {
                let w = (m.int_k(w)?.1 & 31) as u32;
                if w == 0 {
                    return Some(0);
                }
                if let Some((32, o)) = m.int_k(off) {
                    let o = (o & 31) as u32;
                    let eff = w.min(32 - o);
                    let field_max = (1u32 << eff) - 1;
                    Some(
                        bound(x)
                            .map_or(field_max, |bx| (bx >> o).min(field_max)),
                    )
                } else {
                    Some((1u32 << w) - 1)
                }
            }
            // `Countbits` (opcode 31).
            (Some("dx.op.unaryBits.i32"), &[code, _]) if m.int_k(code) == Some((32, 31)) => {
                Some(32)
            }
            (
                Some("dx.op.threadIdInGroup.i32" | "dx.op.flattenedThreadIdInGroup.i32"),
                _,
            ) => Some(1023),
            (Some("dx.op.waveGetLaneIndex"), _) => Some(127),
            _ => None,
        },
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Group uniformity of descriptor indices.
// ---------------------------------------------------------------------------

/// Whether `h` is the root SRV of a host table (`SLOT_TABLES`,
/// `SLOT_SHIFTS`, `SLOT_STRIDES` in `ROOT_CBV_SPACE`): bytes the host keeps
/// and no shader writes.
pub(super) fn is_host_table_handle(m: &Module, h: V) -> bool {
    use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};
    let Some(Inst { op: Op::Call(fa, a_args), .. }) = inst_of(m, h) else {
        return false;
    };
    if m.funcs.get(*fa as usize).is_none_or(|f| f.name != "dx.op.annotateHandle") {
        return false;
    }
    let Some(&created) = a_args.get(1) else { return false };
    let Some(Inst { op: Op::Call(fb, b_args), .. }) = inst_of(m, created) else {
        return false;
    };
    if m.funcs.get(*fb as usize).is_none_or(|f| f.name != "dx.op.createHandleFromBinding") {
        return false;
    }
    let Some(&V::Const(bind)) = b_args.get(1) else {
        return false;
    };
    let Some((_, Const::Aggregate(fields))) = m.consts.get(bind as usize) else {
        return false;
    };
    let field = |n: usize| match m.consts.get(*fields.get(n)? as usize)?.1 {
        Const::Int(x) => Some(x as u64 & 0xffff_ffff),
        _ => None,
    };
    let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
    field(0).is_some_and(|s| tables.contains(&s))
        && field(2) == Some(u64::from(ROOT_CBV_SPACE))
        && field(3) == Some(0)
}

/// Whether `v` is provably the same in every lane of the group that
/// computes it. `memo` holds what is known per instruction (loop phis
/// [`uniform_phis`] proved).
fn uniform(m: &Module, v: V, memo: &mut [Option<bool>], depth: u32) -> bool {
    match v {
        V::Const(i) => match m.consts.get(i as usize).map(|c| &c.1) {
            Some(Const::Undef) | None => false,
            Some(Const::Aggregate(fields)) => fields.iter().all(|&f| uniform(m, V::Const(f), memo, depth)),
            Some(_) => true,
        },
        V::Global(_) | V::Func(_) => true,
        V::Inst(i) if depth != 0 => {
            let i = i as usize;
            if i >= m.insts.len() || i >= memo.len() {
                return false;
            }
            if let Some(value) = memo[i] {
                return value;
            }
            let op = m.insts[i].op.clone();
            let mut same = |v| uniform(m, v, memo, depth - 1);
            let value = match &op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => same(*a) && same(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => same(*v),
                Op::Select(c, a, b) => same(*c) && same(*a) && same(*b),
                Op::Call(f, args) => {
                    let name = m.funcs.get(*f as usize).map_or("", |f| f.name.as_str());
                    // Derivatives (83..=86) read the quad's other lanes.
                    let pure_unary = name.starts_with("dx.op.unary.")
                        && !args
                            .first()
                            .and_then(|&op| m.int_k(op))
                            .is_some_and(|(_, code)| matches!(code, 83..=86));
                    let table_load = name.starts_with("dx.op.rawBufferLoad.")
                        && args.len() >= 3
                        && is_host_table_handle(m, args[1]);
                    if table_load {
                        same(args[1]) && same(args[2]) && args[3..].iter().all(|&a| same(a))
                    } else {
                        (matches!(
                            name,
                            "dx.op.groupId.i32"
                                | "dx.op.createHandleFromBinding"
                                | "dx.op.createHandle"
                                | "dx.op.createHandleFromHeap"
                                | "dx.op.annotateHandle"
                                | "dx.op.binaryWithTwoOuts.i32"
                        ) || name.starts_with("dx.op.cbufferLoadLegacy.")
                            || name.starts_with("dx.op.getDimensions")
                            || name.starts_with("dx.op.binary.")
                            || pure_unary
                            || name.starts_with("dx.op.tertiary."))
                            && args.iter().all(|&a| same(a))
                    }
                }
                _ => false,
            };
            memo[i] = Some(value);
            value
        }
        _ => false,
    }
}

/// Header phis of single-entry loops whose recurrences and every branch
/// inside the loop are uniform: the group goes round such a loop together.
fn uniform_phis(m: &Module, cfg: &Cfg, loops: &[CfgLoop]) -> Vec<Option<bool>> {
    let mut proven = vec![None; m.insts.len()];
    for lp in loops {
        if lp.entries.len() != 1
            || !(0..lp.body.len()).all(|b| !lp.body[b] || cfg.dominates(lp.header, b))
        {
            continue;
        }
        let mut phis = m.blocks[lp.header].phis.clone();
        while !phis.is_empty() {
            let mut assumed = proven.clone();
            for &i in &phis {
                assumed[i as usize] = Some(true);
            }
            let count = phis.len();
            phis.retain(|&i| match &m.insts[i as usize].op {
                Op::Phi(incoming) => incoming
                    .iter()
                    .all(|&(v, _)| uniform(m, v, &mut assumed, 48)),
                _ => false,
            });
            if phis.len() != count {
                continue;
            }
            // A varying exit or back edge desynchronises otherwise identical
            // recurrences.
            let branches_uniform = (0..lp.body.len()).filter(|&b| lp.body[b]).all(|b| {
                match m.blocks[b].term {
                    Some(Term::CondBr(c, t, f)) if t != f => uniform(m, c, &mut assumed, 48),
                    _ => true,
                }
            });
            if branches_uniform {
                for i in phis {
                    proven[i as usize] = Some(true);
                }
            }
            break;
        }
    }
    proven
}

// ---------------------------------------------------------------------------
// Descriptor reuse.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum IndexOp {
    Add,
    And,
    Or,
    Shl,
    LShr,
}

impl IndexOp {
    fn of(op: Bin) -> Option<Self> {
        Some(match op {
            Bin::Add => Self::Add,
            Bin::And => Self::And,
            Bin::Or => Self::Or,
            Bin::Shl => Self::Shl,
            Bin::LShr => Self::LShr,
            _ => return None,
        })
    }

    fn bin(self) -> Bin {
        match self {
            Self::Add => Bin::Add,
            Self::And => Bin::And,
            Self::Or => Bin::Or,
            Self::Shl => Bin::Shl,
            Self::LShr => Bin::LShr,
        }
    }
}

/// A descriptor index made of SSA leaves (so different reads or different
/// dynamic definitions never match) and the integer operations over them
/// that are cheap to repeat.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Index {
    Value(V),
    Binary(IndexOp, Box<[Index; 2]>),
    /// `dx.op.binary.i32` `UMin` (opcode 40): function and opcode operand.
    Minimum(u32, V, Box<[Index; 2]>),
}

impl Index {
    fn parse(m: &Module, v: V, depth: u32) -> Self {
        if depth != 0
            && let Some(inst) = inst_of(m, v)
        {
            match &inst.op {
                Op::Bin(op, a, b) if int_bits(m, inst.ty) == Some(32) => {
                    if let Some(op) = IndexOp::of(*op) {
                        return Self::Binary(
                            op,
                            Box::new([*a, *b].map(|v| Self::parse(m, v, depth - 1))),
                        );
                    }
                }
                Op::Call(f, args)
                    if m.funcs.get(*f as usize).is_some_and(|f| f.name == "dx.op.binary.i32") =>
                {
                    if let [code, a, b] = args[..]
                        && m.int_k(code) == Some((32, 40))
                    {
                        return Self::Minimum(
                            *f,
                            code,
                            Box::new([a, b].map(|v| Self::parse(m, v, depth - 1))),
                        );
                    }
                }
                _ => {}
            }
        }
        Self::Value(v)
    }

    fn available(&self, at: &impl Fn(V) -> bool) -> bool {
        match self {
            Self::Value(v) => at(*v),
            Self::Binary(_, args) | Self::Minimum(_, _, args) => args.iter().all(|a| a.available(at)),
        }
    }

    fn emit(&self, m: &mut Module, b: usize) -> V {
        match self {
            Self::Value(v) => *v,
            Self::Binary(op, args) => {
                let a = args[0].emit(m, b);
                let c = args[1].emit(m, b);
                m.bin(b, op.bin(), a, c)
            }
            Self::Minimum(f, code, args) => {
                let a = args[0].emit(m, b);
                let c = args[1].emit(m, b);
                m.call(b, V::Func(*f), vec![*code, a, c])
            }
        }
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Descriptor {
    annotate: u32,
    create: u32,
    code: V,
    annotation_code: V,
    sampler: V,
    nonuniform: V,
    properties: V,
    index: Index,
}

/// Replaces every read of a key of `replacements` (operands and branch
/// conditions) by its value.
fn substitute(m: &mut Module, replacements: &BTreeMap<V, V>) {
    if replacements.is_empty() {
        return;
    }
    let Module { blocks, insts, .. } = m;
    for blk in blocks.iter_mut() {
        if let Some(Term::CondBr(c, t, f)) = blk.term
            && let Some(&v) = replacements.get(&c)
        {
            blk.term = Some(Term::CondBr(v, t, f));
        }
        for &i in blk.phis.iter().chain(&blk.body) {
            if let Some(inst) = insts.get_mut(i as usize) {
                map_operands(&mut inst.op, |v| replacements.get(&v).copied().unwrap_or(v));
            }
        }
    }
}

/// Drops from the blocks the candidates (pure calls) nothing reads any more,
/// and then what only they read among the candidates.
fn drop_unread(m: &mut Module, candidates: &[u32]) {
    if candidates.is_empty() {
        return;
    }
    let effects = m.effects();
    let mut uses = vec![0u32; m.insts.len()];
    for blk in &m.blocks {
        if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term
            && let Some(u) = uses.get_mut(c as usize)
        {
            *u += 1;
        }
        for &i in blk.phis.iter().chain(&blk.body) {
            for_each_operand(&m.insts[i as usize].op, |v| {
                if let V::Inst(d) = v
                    && let Some(u) = uses.get_mut(d as usize)
                {
                    *u += 1;
                }
            });
        }
    }
    let mut dead = vec![false; m.insts.len()];
    let mut work: Vec<u32> = candidates.to_vec();
    while let Some(i) = work.pop() {
        let iu = i as usize;
        if iu >= m.insts.len() || dead[iu] || uses[iu] != 0 {
            continue;
        }
        let Op::Call(f, args) = &m.insts[iu].op else { continue };
        if effects.get(*f as usize) != Some(&Effect::Pure) {
            continue;
        }
        dead[iu] = true;
        for &a in args {
            if let V::Inst(d) = a
                && let Some(u) = uses.get_mut(d as usize)
            {
                *u -= 1;
                if *u == 0 && candidates.contains(&d) {
                    work.push(d);
                }
            }
        }
    }
    for blk in &mut m.blocks {
        blk.body.retain(|&i| !dead.get(i as usize).copied().unwrap_or(false));
    }
}

/// [`reuse_fixed_reads`], then [`reuse_descriptors`], when `LARP_REUSE_OPT` is on.
#[allow(dead_code)]
pub(crate) fn descriptors(m: &mut Module) -> bool {
    if !reuse_opt() {
        return false;
    }
    let reads = reuse_fixed_reads(m);
    reuse_descriptors(m) | reads
}

/// Reuses structurally identical handle pairs on disjoint paths. At the new
/// point every path must encounter the same pair, so an untaken path never
/// starts accessing a descriptor it did not name. The index must also be
/// uniform across the group and all its leaves available there.
pub(super) fn reuse_descriptors(m: &mut Module) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::new(m);
    if cfg.malformed {
        return false;
    }
    let loops = cfg.loops();
    let mut invariant = uniform_phis(m, &cfg, &loops);
    let mut groups = BTreeMap::<Descriptor, Vec<(usize, u32)>>::new();
    let mut blocked = vec![false; m.blocks.len()];
    for &b in &cfg.order {
        for &i in &m.blocks[b].body {
            // Stores do not change bound descriptors. A discard can change
            // whether the indexing instruction ever executes.
            blocked[b] |= matches!(
                &m.insts[i as usize].op,
                Op::Call(f, _) if m.funcs.get(*f as usize).is_some_and(|f| f.name == "dx.op.discard")
            );
            if blocked[b] {
                continue;
            }
            let Op::Call(annotate, args) = &m.insts[i as usize].op else {
                continue;
            };
            if m.funcs.get(*annotate as usize).is_none_or(|f| f.name != "dx.op.annotateHandle") {
                continue;
            }
            let [annotation_code, V::Inst(h), properties] = args[..] else {
                continue;
            };
            if cfg.owner.get(h as usize) != Some(&b) {
                continue;
            }
            let Op::Call(create, args) = &m.insts[h as usize].op else {
                continue;
            };
            let [code, index, sampler, nonuniform] = args[..] else {
                continue;
            };
            if m.funcs.get(*create as usize).is_none_or(|f| f.name != "dx.op.createHandleFromHeap")
                || m.int_k(nonuniform) != Some((1, 0))
                || !uniform(m, index, &mut invariant, 48)
            {
                continue;
            }
            let key = Descriptor {
                annotate: *annotate,
                create: *create,
                code,
                annotation_code,
                sampler,
                nonuniform,
                properties,
                index: Index::parse(m, index, 8),
            };
            groups.entry(key).or_default().push((b, i));
        }
    }
    if groups.is_empty() {
        return false;
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|(_, occurrences)| occurrences[0].1);

    // Per block: preheaders of loops whose first iteration always reaches
    // the block (outermost first).
    let mut preheaders = vec![Vec::new(); m.blocks.len()];
    for lp in &loops {
        let [entry] = lp.entries[..] else { continue };
        if !matches!(m.blocks[entry].term, Some(Term::Br(h)) if h == lp.header)
            || !(0..lp.body.len()).all(|b| !lp.body[b] || cfg.dominates(lp.header, b))
        {
            continue;
        }
        let mut b = lp.header;
        while lp.body[b] {
            preheaders[b].push(entry);
            if blocked[b] {
                break;
            }
            // A conditional body may run zero times: stay in the prefix
            // every iteration enters before any branch.
            let Some(Term::Br(next)) = m.blocks[b].term else {
                break;
            };
            if next >= lp.body.len() || next == b || next == lp.header || !cfg.dominates(b, next) {
                break;
            }
            b = next;
        }
    }

    let mut replacements = BTreeMap::<V, V>::new();
    let mut replaced = Vec::new();
    let mut shared_index = false;
    for (key, group) in groups {
        let available = |b: usize| {
            key.index.available(&|v| cfg.available(v, b))
                && [key.code, key.annotation_code, key.sampler, key.nonuniform, key.properties]
                    .into_iter()
                    .all(|v| cfg.available(v, b))
        };
        let emit_pair = |m: &mut Module, b: usize| {
            let index = key.index.emit(m, b);
            let handle = m.call(b, V::Func(key.create), vec![key.code, index, key.sampler, key.nonuniform]);
            m.call(b, V::Func(key.annotate), vec![key.annotation_code, handle, key.properties])
        };
        let mut hoisted = BTreeMap::<usize, V>::new();
        for &(block, instruction) in &group {
            if let Some(preheader) = preheaders[block].iter().copied().find(|&b| available(b)) {
                let value = match hoisted.get(&preheader) {
                    Some(&v) => v,
                    None => {
                        let v = emit_pair(m, preheader);
                        hoisted.insert(preheader, v);
                        v
                    }
                };
                replacements.insert(V::Inst(instruction), value);
                replaced.push(instruction);
            }
        }
        if group.len() < 2 {
            continue;
        }
        let n = m.blocks.len();
        let mut anticipated = vec![false; n];
        let mut in_group = vec![false; n];
        let mut queue = VecDeque::new();
        for &(b, _) in &group {
            anticipated[b] = true;
            in_group[b] = true;
            queue.push_back(b);
        }
        // Least fixed point: a loop with an exit or cycle avoiding the
        // descriptor does not become anticipated from that cycle alone.
        while let Some(b) = queue.pop_front() {
            for &p in &cfg.preds[b] {
                if !anticipated[p]
                    && !blocked[p]
                    && successors(m.blocks[p].term)
                        .iter()
                        .all(|&s| s < n && anticipated[s])
                {
                    anticipated[p] = true;
                    queue.push_back(p);
                }
            }
        }
        for &b in &cfg.order {
            if !anticipated[b] || in_group[b] || !available(b) {
                continue;
            }
            let covered: Vec<u32> = group
                .iter()
                .filter(|&&(s, i)| cfg.dominates(b, s) && !replacements.contains_key(&V::Inst(i)))
                .map(|&(_, i)| i)
                .collect();
            if covered.len() < 2 {
                continue;
            }
            let annotated = emit_pair(m, b);
            for i in covered {
                replacements.insert(V::Inst(i), annotated);
                replaced.push(i);
            }
        }
        // These paths may skip the descriptor itself. Share only the bounded
        // index math of frequently repeated pairs: the heap access stays in
        // its original block.
        if matches!(key.index, Index::Value(_)) {
            continue;
        }
        let remaining: Vec<(usize, u32)> = group
            .iter()
            .copied()
            .filter(|&(_, i)| !replacements.contains_key(&V::Inst(i)))
            .collect();
        if remaining.len() < 3 {
            continue;
        }
        let Some(&common) = cfg.order.iter().rev().find(|&&b| {
            !in_group[b] && available(b) && remaining.iter().all(|&(s, _)| cfg.dominates(b, s))
        }) else {
            continue;
        };
        let index = key.index.emit(m, common);
        for (_, i) in remaining {
            let Op::Call(_, args) = &m.insts[i as usize].op else { continue };
            let Some(&V::Inst(h)) = args.get(1) else { continue };
            if let Op::Call(_, args) = &mut m.insts[h as usize].op
                && args.len() == 4
            {
                args[1] = index;
                shared_index = true;
            }
        }
    }
    let changed = shared_index || !replacements.is_empty();
    substitute(m, &replacements);
    // The replaced pairs: annotations no one reads, then their handles.
    let mut candidates = replaced.clone();
    for &i in &replaced {
        if let Op::Call(_, args) = &m.insts[i as usize].op
            && let Some(&V::Inst(h)) = args.get(1)
        {
            candidates.push(h);
        }
    }
    candidates.sort_unstable();
    candidates.dedup();
    drop_unread(m, &candidates);
    changed
}

// ---------------------------------------------------------------------------
// Host table reads within a low-pressure window.
// ---------------------------------------------------------------------------

/// A read of a host table ([`is_host_table_handle`]) at a structurally
/// equal offset: the same bytes wherever it runs.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct FixedRead {
    func: u32,
    handle: V,
    offset: Index,
    element: V,
    mask: V,
    alignment: V,
}

/// The most windows [`reuse_fixed_reads`] measures in one module.
const MOST_WINDOWS: usize = 48;

/// Reuses a host table read in the blocks it dominates. A program whose
/// pressure profile keeps reads block-local (`Balanced` and narrower) reads
/// the same table word again in each dominated block; each such read joins
/// the first one only when the register peak ([`super::opt::pressure`])
/// stays where it was, so a value is never stretched across a hot region or
/// loop that would move the program past an occupancy step. Nothing moves:
/// the dominated readers take the dominating read's lanes, and the bytes
/// are ones no shader writes, so no store or barrier can stand between.
pub(super) fn reuse_fixed_reads(m: &mut Module) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::new(m);
    if cfg.malformed {
        return false;
    }
    let pinned = pinned_values(m);
    let mut groups = BTreeMap::<FixedRead, Vec<(usize, u32)>>::new();
    for &b in &cfg.order {
        for &i in &m.blocks[b].body {
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                continue;
            };
            let [_, handle, offset, element, mask, alignment] = args[..] else {
                continue;
            };
            if !is_raw_load(m, *f) || !is_host_table_handle(m, handle) || pinned.contains(&i) {
                continue;
            }
            let key = FixedRead {
                func: *f,
                handle,
                offset: Index::parse(m, offset, 8),
                element,
                mask,
                alignment,
            };
            groups.entry(key).or_default().push((b, i));
        }
    }
    // Per dominating read, the later reads it covers (reverse postorder, so
    // a representative is always the first read on its dominator path).
    let mut windows = BTreeMap::<u32, Vec<u32>>::new();
    for reads in groups.values() {
        for (k, &(b, i)) in reads.iter().enumerate() {
            if let Some(&(_, first)) = reads[..k]
                .iter()
                .find(|&&(rb, _)| rb != b && cfg.dominates(rb, b))
            {
                windows.entry(first).or_default().push(i);
            }
        }
    }
    if windows.is_empty() {
        return false;
    }
    // Both estimates: the half-register peak the occupancy steps are taken
    // from, and one value per SSA value (predicates included).
    let peaks = |m: &Module| {
        let regs = super::opt::pressure::block_register_peaks(m)?
            .into_iter()
            .max()?;
        Some((regs, super::opt::pressure::scalar_peak(m)?))
    };
    let Some(mut limit) = peaks(m) else {
        return false;
    };
    let mut changed = false;
    for (first, later) in windows.into_iter().take(MOST_WINDOWS) {
        let mut after = limit;
        let kept = m.checked_rewrite(|m| {
            join_fixed_reads(m, &cfg, &pinned, first, &later)
                && peaks(m).is_some_and(|(regs, values)| {
                    after = (regs, values);
                    regs <= limit.0 && values <= limit.1
                })
        });
        if kept {
            limit = after;
            changed = true;
        }
    }
    changed
}

/// Points the readers of each of `later` at `first`: an extract takes the
/// matching extract of `first` (made just after it when there is none), any
/// other reader the read itself. Then drops `later`, its unread extracts and
/// the offset arithmetic only they read.
fn join_fixed_reads(
    m: &mut Module,
    cfg: &Cfg,
    pinned: &BTreeSet<u32>,
    first: u32,
    later: &[u32],
) -> bool {
    let home = cfg.owner[first as usize];
    if home == usize::MAX {
        return false;
    }
    let mut lanes = BTreeMap::<u32, V>::new();
    for &i in &m.blocks[home].body {
        if let Op::Extract(V::Inst(src), k) = m.insts[i as usize].op
            && src == first
        {
            lanes.entry(k).or_insert(V::Inst(i));
        }
    }
    let joined: BTreeSet<u32> = later.iter().copied().collect();
    let mut wanted = BTreeSet::new();
    let mut readers = Vec::new();
    for blk in &m.blocks {
        for &i in blk.phis.iter().chain(&blk.body) {
            if let Op::Extract(V::Inst(src), k) = m.insts[i as usize].op
                && joined.contains(&src)
            {
                if pinned.contains(&i) {
                    return false;
                }
                if !lanes.contains_key(&k) {
                    wanted.insert(k);
                }
                readers.push(i);
            }
        }
    }
    // New lanes of `first`, in order, directly after it.
    let mut made = Vec::new();
    for k in wanted {
        let at = m.blocks[home].body.len();
        let v = m.extract(home, V::Inst(first), k);
        m.blocks[home].body.truncate(at);
        if let V::Inst(e) = v {
            made.push(e);
        }
        lanes.insert(k, v);
    }
    if !made.is_empty() {
        let Some(pos) = m.blocks[home].body.iter().position(|&i| i == first) else {
            return false;
        };
        let tail = m.blocks[home].body.split_off(pos + 1);
        m.blocks[home].body.extend(made);
        m.blocks[home].body.extend(tail);
    }
    let mut replacements = BTreeMap::new();
    for &i in &readers {
        if let Op::Extract(_, k) = m.insts[i as usize].op {
            replacements.insert(V::Inst(i), lanes[&k]);
        }
    }
    for &i in later {
        replacements.insert(V::Inst(i), V::Inst(first));
    }
    substitute(m, &replacements);
    readers.extend_from_slice(later);
    drop_unread_chains(m, &readers);
    // What the next value-numbering walk would now join across blocks is
    // joined here, so the window's measurement includes it.
    let seeds: Vec<V> = lanes.values().copied().chain([V::Inst(first)]).collect();
    merge_dominated_users(m, pinned, seeds);
    true
}

/// The instructions metadata names: never joined or dropped here.
fn pinned_values(m: &Module) -> BTreeSet<u32> {
    m.mds
        .iter()
        .filter_map(|md| match md {
            MdDef::Value(_, V::Inst(i)) => Some(*i),
            _ => None,
        })
        .collect()
}

/// Joins each instruction without effects that reads a value of `seeds`
/// (transitively, through what it joins) into an equal one that dominates
/// it. A derivative never joins (it reads its quad), and an index the
/// heap reads as uniform never joins one it reads as non-uniform (the
/// separation [`super::opt`]'s value numbering keeps for AMD's compiler).
fn merge_dominated_users(m: &mut Module, pinned: &BTreeSet<u32>, seeds: Vec<V>) {
    let effects = m.effects();
    let mut kinds = heap_index_kinds(m);
    let mut frontier: BTreeSet<V> = seeds.into_iter().collect();
    let mut joined = Vec::new();
    for _ in 0..16 {
        if frontier.is_empty() {
            break;
        }
        let cfg = Cfg::new(m);
        let mut keyed = BTreeMap::<String, Vec<(usize, usize, u32)>>::new();
        for &b in &cfg.order {
            for (pos, &i) in m.blocks[b].body.iter().enumerate() {
                let inst = &m.insts[i as usize];
                let mut reads_seed = false;
                for_each_operand(&inst.op, |v| reads_seed |= frontier.contains(&v));
                if reads_seed && !pinned.contains(&i) && joinable(m, &effects, i) {
                    keyed
                        .entry(format!("{:?}|{:?}", inst.ty, inst.op))
                        .or_default()
                        .push((cfg.rank[b], pos, i));
                }
            }
        }
        let mut replacements = BTreeMap::new();
        let mut next = BTreeSet::new();
        for mut members in keyed.into_values() {
            if members.len() < 2 {
                continue;
            }
            members.sort_unstable();
            let block = |i: u32| cfg.owner[i as usize];
            for k in 1..members.len() {
                let (_, _, x) = members[k];
                let Some(&(_, _, y)) = members[..k].iter().find(|&&(_, _, y)| {
                    !replacements.contains_key(&V::Inst(y))
                        && (block(y) == block(x) || cfg.dominates(block(y), block(x)))
                }) else {
                    continue;
                };
                let (kx, ky) = (kinds[x as usize], kinds[y as usize]);
                if kx != 0 && ky != 0 && kx != ky {
                    continue;
                }
                kinds[y as usize] |= kx;
                replacements.insert(V::Inst(x), V::Inst(y));
                next.insert(V::Inst(y));
                joined.push(x);
            }
        }
        substitute(m, &replacements);
        frontier = next;
    }
    drop_unread_chains(m, &joined);
}

/// Whether [`merge_dominated_users`] may join `i`: arithmetic, a selection,
/// a conversion, an extract, or a call without effects other than a
/// derivative.
fn joinable(m: &Module, effects: &[Effect], i: u32) -> bool {
    match &m.insts[i as usize].op {
        Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
        Op::Call(f, args) => {
            let Some(func) = m.funcs.get(*f as usize) else {
                return false;
            };
            effects.get(*f as usize) == Some(&Effect::Pure)
                && !(func.name.starts_with("dx.op.unary.")
                    && args
                        .first()
                        .and_then(|&code| m.int_k(code))
                        .is_none_or(|(_, code)| (83..=86).contains(&code)))
        }
        _ => false,
    }
}

/// Per instruction: how `createHandleFromHeap` takes it as an index (`1`
/// uniform, `2` non-uniform, `0` not at all).
fn heap_index_kinds(m: &Module) -> Vec<u8> {
    let mut kinds = vec![0u8; m.insts.len()];
    for blk in &m.blocks {
        for &i in &blk.body {
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                continue;
            };
            if m.funcs
                .get(*f as usize)
                .is_none_or(|f| f.name != "dx.op.createHandleFromHeap")
            {
                continue;
            }
            if let (Some(&V::Inst(index)), Some(&flag)) = (args.get(1), args.get(3)) {
                kinds[index as usize] |= if m.int_k(flag) == Some((1, 0)) { 1 } else { 2 };
            }
        }
    }
    kinds
}

/// Drops `roots` once nothing reads them, then the instructions without
/// effects only they read (offset arithmetic, extracts), transitively.
fn drop_unread_chains(m: &mut Module, roots: &[u32]) {
    let effects = m.effects();
    let mut uses = vec![0u32; m.insts.len()];
    for blk in &m.blocks {
        if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
            uses[c as usize] += 1;
        }
        for &i in blk.phis.iter().chain(&blk.body) {
            for_each_operand(&m.insts[i as usize].op, |v| {
                if let V::Inst(d) = v
                    && let Some(u) = uses.get_mut(d as usize)
                {
                    *u += 1;
                }
            });
        }
    }
    let removable = |m: &Module, i: usize| match &m.insts[i].op {
        Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
        Op::Call(f, _) => {
            matches!(effects.get(*f as usize), Some(Effect::Pure)) || is_raw_load(m, *f)
        }
        _ => false,
    };
    let mut dead = vec![false; m.insts.len()];
    let mut work = roots.to_vec();
    while let Some(i) = work.pop() {
        let iu = i as usize;
        if dead[iu] || uses[iu] != 0 || !removable(m, iu) {
            continue;
        }
        dead[iu] = true;
        for_each_operand(&m.insts[iu].op, |v| {
            if let V::Inst(d) = v {
                uses[d as usize] -= 1;
                if uses[d as usize] == 0 {
                    work.push(d);
                }
            }
        });
    }
    for blk in &mut m.blocks {
        blk.body.retain(|&i| !dead[i as usize]);
    }
}

// ---------------------------------------------------------------------------
// Raw SRV loads.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum RawBase {
    Const,
    Value(V),
}

struct RawLoadCand {
    inst: u32,
    pos: usize,
    delta: u64,
    width: u64,
    offset: V,
}

fn is_raw_load(m: &Module, f: u32) -> bool {
    m.funcs
        .get(f as usize)
        .is_some_and(|f| matches!(f.name.as_str(), "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32"))
}

fn is_undef(m: &Module, v: V) -> bool {
    matches!(v, V::Const(c) if matches!(m.consts.get(c as usize), Some((_, Const::Undef))))
}

/// `v = a + k` (or disjoint `a | k`) with a 32-bit constant `k`: `(a, k)`.
fn add_const_parts(m: &Module, v: V) -> Option<(V, u64)> {
    let inst = inst_of(m, v)?;
    let Op::Bin(op @ (Bin::Add | Bin::Or), a, b) = inst.op else {
        return None;
    };
    if int_bits(m, inst.ty) != Some(32) {
        return None;
    }
    let (base, k) = if let Some((32, k)) = m.int_k(b) {
        (a, k)
    } else if let Some((32, k)) = m.int_k(a) {
        (b, k)
    } else {
        return None;
    };
    if op == Bin::Or && k != 0 {
        let bits_needed = u32::BITS - (k as u32).leading_zeros();
        if bits_needed >= 32 || even_low_bits(m, base, 8) < bits_needed {
            return None;
        }
    }
    Some((base, k))
}

/// `aligned + bias` with `aligned` a multiple of 16 and `bias <= 12`.
fn is_biased_raw_base(m: &Module, v: V) -> bool {
    let Some(inst) = inst_of(m, v) else { return false };
    let Op::Bin(Bin::Add, a, b) = inst.op else {
        return false;
    };
    let ok = |aligned: V, bias: V| {
        even_low_bits(m, aligned, 8) >= 4 && u32_max_bound(m, bias, 8).is_some_and(|max_b| max_b <= 12)
    };
    ok(a, b) || ok(b, a)
}

fn decompose_raw_offset(m: &Module, mut offset: V) -> Option<(RawBase, u64)> {
    for _ in 0..8 {
        if let Some((inner, 0)) = add_const_parts(m, offset) {
            offset = inner;
        } else {
            break;
        }
    }
    if let Some((32, k)) = m.int_k(offset) {
        return Some((RawBase::Const, k));
    }
    if even_low_bits(m, offset, 8) >= 4 {
        return Some((RawBase::Value(offset), 0));
    }
    let mut cur = offset;
    let mut delta = 0u64;
    for _ in 0..8 {
        let Some((inner, k)) = add_const_parts(m, cur) else {
            break;
        };
        delta = delta.checked_add(k)?;
        if even_low_bits(m, inner, 8) >= 4 {
            return Some((RawBase::Value(inner), delta));
        }
        if is_biased_raw_base(m, inner) && add_const_parts(m, inner).is_none() {
            return Some((RawBase::Value(inner), delta));
        }
        cur = inner;
    }
    if is_biased_raw_base(m, offset) {
        return Some((RawBase::Value(offset), 0));
    }
    None
}

/// How many bytes past `base` stay below 2^32 whatever `base` is.
fn raw_base_bound(m: &Module, base: RawBase) -> u64 {
    match base {
        RawBase::Const => 1u64 << 32,
        RawBase::Value(v) => {
            let align = even_low_bits(m, v, 8);
            if align >= 4 {
                return 1u64 << align.min(31);
            }
            if let Some(inst) = inst_of(m, v)
                && let Op::Bin(Bin::Add, a, b) = inst.op
            {
                let headroom = |aligned: V, bias: V| {
                    let al = even_low_bits(m, aligned, 8);
                    if al >= 4
                        && let Some(max_b) = u32_max_bound(m, bias, 8)
                        && max_b <= 12
                    {
                        (1u64 << al.min(31)).saturating_sub(u64::from(max_b))
                    } else {
                        0
                    }
                };
                return headroom(a, b).max(headroom(b, a));
            }
            0
        }
    }
}

fn flush_raw_loads(
    m: &mut Module,
    body: &[u32],
    group_order: &mut Vec<(u32, V, RawBase)>,
    groups: &mut BTreeMap<(u32, V, RawBase), Vec<RawLoadCand>>,
    moved: &mut BTreeMap<u32, (u32, u32)>,
    inserts: &mut Vec<(usize, u32)>,
) -> bool {
    let mut changed = false;
    for key in group_order.drain(..) {
        let Some(mut cands) = groups.remove(&key) else {
            continue;
        };
        if cands.len() < 2 {
            continue;
        }
        let max_end = match key.2 {
            RawBase::Const => 1u64 << 32,
            RawBase::Value(_) => raw_base_bound(m, key.2).min(16),
        };
        cands.retain(|c| c.delta + c.width <= max_end);
        if cands.len() < 2 {
            continue;
        }
        cands.sort_by_key(|c| (c.delta, c.pos));
        let mut run_start_idx = 0usize;
        while run_start_idx < cands.len() {
            let run_start = cands[run_start_idx].delta;
            let mut run_end = run_start + cands[run_start_idx].width;
            let mut run_end_idx = run_start_idx + 1;
            while run_end_idx < cands.len() {
                let next = &cands[run_end_idx];
                let merged_end = run_end.max(next.delta + next.width);
                if next.delta <= run_end && merged_end - run_start <= 16 && merged_end <= max_end {
                    run_end = merged_end;
                    run_end_idx += 1;
                } else {
                    break;
                }
            }
            let run = &cands[run_start_idx..run_end_idx];
            if run.len() >= 2 {
                let mut target = &run[0];
                for c in &run[1..] {
                    if c.pos < target.pos {
                        target = c;
                    }
                }
                let width_dwords = ((run_end - run_start) / 4) as u32;
                let new_offset = match key.2 {
                    RawBase::Const => m.i32(run_start as u32),
                    RawBase::Value(base_v) if run_start == 0 => base_v,
                    RawBase::Value(base_v) => {
                        // The run's own offset when it is made before the
                        // target; otherwise `base + start` just before it.
                        let reusable = match run[0].offset {
                            V::Inst(oi) => !body[target.pos..].contains(&oi),
                            _ => true,
                        };
                        if reusable {
                            run[0].offset
                        } else {
                            let k = m.i32(run_start as u32);
                            let ty = m.int(32);
                            let new_id = m.insts.len() as u32;
                            m.insts.push(Inst {
                                ty,
                                op: Op::Bin(Bin::Add, base_v, k),
                            });
                            inserts.push((target.pos, new_id));
                            V::Inst(new_id)
                        }
                    }
                };
                let new_mask = m.i8(((1u32 << width_dwords) - 1) as u8);
                if let Op::Call(_, target_args) = &mut m.insts[target.inst as usize].op {
                    target_args[2] = new_offset;
                    target_args[4] = new_mask;
                    changed = true;
                    for c in run {
                        let shift = ((c.delta - run_start) / 4) as u32;
                        if c.inst != target.inst || shift != 0 {
                            moved.insert(c.inst, (target.inst, shift));
                        }
                    }
                }
            }
            run_start_idx = run_end_idx;
        }
    }
    changed
}

/// Per raw load: the components its readers extract (`None`: some reader
/// takes the whole result or a status component).
fn raw_load_components(m: &Module) -> Vec<Option<u32>> {
    let mut components = vec![Some(0u32); m.insts.len()];
    for block in &m.blocks {
        for &i in block.phis.iter().chain(&block.body) {
            match &m.insts[i as usize].op {
                Op::Extract(V::Inst(load), component) if *component < 4 => {
                    if let Some(Some(mask)) = components.get_mut(*load as usize) {
                        *mask |= 1 << component;
                    }
                }
                op => for_each_operand(op, |v| {
                    if let V::Inst(i) = v
                        && let Some(c) = components.get_mut(i as usize)
                    {
                        *c = None;
                    }
                }),
            }
        }
        if let Some(Term::CondBr(V::Inst(c), ..)) = block.term
            && let Some(c) = components.get_mut(c as usize)
        {
            *c = None;
        }
    }
    components
}

fn splice_inserts(body: Vec<u32>, mut inserts: Vec<(usize, u32)>) -> Vec<u32> {
    if inserts.is_empty() {
        return body;
    }
    inserts.sort_by_key(|&(pos, id)| (pos, id));
    let mut new_body = Vec::with_capacity(body.len() + inserts.len());
    let mut next = 0;
    for (pos, &inst) in body.iter().enumerate() {
        while next < inserts.len() && inserts[next].0 == pos {
            new_body.push(inserts[next].1);
            next += 1;
        }
        new_body.push(inst);
    }
    new_body.extend(inserts[next..].iter().map(|&(_, id)| id));
    new_body
}

/// Narrows `rawBufferLoad.{f32,i32}` masks to the extracted components:
/// dead trailing components go for every raw and structured view; dead
/// leading ones advance the byte (or element) offset and renumber the
/// extracts only where no wrap is proven.
fn narrow_raw_loads(m: &mut Module) -> bool {
    let components = raw_load_components(m);
    let mut shift_extract = BTreeMap::<u32, u32>::new();
    let mut changed = false;
    for b in 0..m.blocks.len() {
        let mut inserts = Vec::new();
        let body = std::mem::take(&mut m.blocks[b].body);
        for (pos, &i) in body.iter().enumerate() {
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                continue;
            };
            if !is_raw_load(m, *f) {
                continue;
            }
            let [_, _, offset, element, mask, alignment] = args[..] else {
                continue;
            };
            let Some((8, old_mask)) = m.int_k(mask) else {
                continue;
            };
            if !matches!(old_mask, 1 | 3 | 7 | 15) {
                continue;
            }
            let Some(Some(used)) = components.get(i as usize).copied() else {
                continue;
            };
            if used == 0 || (u64::from(used) & !old_mask) != 0 {
                continue;
            }
            let lo = used.trailing_zeros();
            let hi = 31 - used.leading_zeros();
            if lo > 0 {
                let shift_bytes = lo * 4;
                let new_count = hi - lo + 1;
                let new_mask = ((1u32 << new_count) - 1) as u8;
                if is_undef(m, element) {
                    if m.int_k(alignment) == Some((32, 4))
                        && let Some((base, delta)) = decompose_raw_offset(m, offset)
                    {
                        let new_width = u64::from(new_count) * 4;
                        let bound = raw_base_bound(m, base);
                        if delta.saturating_add(u64::from(shift_bytes) + new_width) <= bound {
                            let new_offset = match base {
                                RawBase::Const => m.i32((delta + u64::from(shift_bytes)) as u32),
                                RawBase::Value(_) => {
                                    let ty = m.int(32);
                                    let op = if let Some((inner, k)) = add_const_parts(m, offset)
                                        && let Ok(k32) = u32::try_from(k)
                                        && let Some(sum) = k32.checked_add(shift_bytes)
                                    {
                                        let k = m.i32(sum);
                                        Op::Bin(Bin::Add, inner, k)
                                    } else {
                                        let k = m.i32(shift_bytes);
                                        Op::Bin(Bin::Add, offset, k)
                                    };
                                    let new_id = m.insts.len() as u32;
                                    m.insts.push(Inst { ty, op });
                                    inserts.push((pos, new_id));
                                    V::Inst(new_id)
                                }
                            };
                            let new_mask = m.i8(new_mask);
                            if let Op::Call(_, args) = &mut m.insts[i as usize].op {
                                args[2] = new_offset;
                                args[4] = new_mask;
                                shift_extract.insert(i, lo);
                                changed = true;
                                continue;
                            }
                        }
                    }
                } else if let Some((32, e)) = m.int_k(element)
                    && let Ok(e32) = u32::try_from(e)
                    && let Some(new_e) = e32.checked_add(shift_bytes)
                {
                    let new_align = m.int_k(alignment).and_then(|(bits, al)| {
                        (bits == 32 && al > 4 && !u64::from(shift_bytes).is_multiple_of(al)).then_some(4u32)
                    });
                    let new_element = m.i32(new_e);
                    let new_mask = m.i8(new_mask);
                    let new_align = new_align.map(|a| m.i32(a));
                    if let Op::Call(_, args) = &mut m.insts[i as usize].op {
                        args[3] = new_element;
                        args[4] = new_mask;
                        if let Some(a) = new_align {
                            args[5] = a;
                        }
                        shift_extract.insert(i, lo);
                        changed = true;
                        continue;
                    }
                }
            }
            let trailing_mask = (1u32 << (hi + 1)) - 1;
            if u64::from(trailing_mask) < old_mask {
                let new_mask = m.i8(trailing_mask as u8);
                if let Op::Call(_, args) = &mut m.insts[i as usize].op {
                    args[4] = new_mask;
                    changed = true;
                }
            }
        }
        m.blocks[b].body = splice_inserts(body, inserts);
    }
    if !shift_extract.is_empty() {
        let Module { blocks, insts, .. } = m;
        for blk in blocks.iter() {
            for &i in &blk.body {
                if let Op::Extract(V::Inst(load), component) = &mut insts[i as usize].op
                    && let Some(&shift) = shift_extract.get(load)
                {
                    *component -= shift;
                }
            }
        }
    }
    changed
}

/// Whether instruction `i` may write memory (or order it).
fn writes(m: &Module, effects: &[Effect], i: u32) -> bool {
    match &m.insts[i as usize].op {
        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
        Op::Call(f, _) => effects.get(*f as usize).is_none_or(|e| *e == Effect::Writes),
        _ => false,
    }
}

/// Whether `handle` is an `annotateHandle` of a read-only raw, structured or
/// typed buffer view (kinds 10..=12, no UAV bit).
fn is_srv(m: &Module, handle: V) -> bool {
    let Some(Inst { op: Op::Call(f, args), .. }) = inst_of(m, handle) else {
        return false;
    };
    if m.funcs.get(*f as usize).is_none_or(|f| f.name != "dx.op.annotateHandle") {
        return false;
    }
    let [_, _, V::Const(props)] = args[..] else {
        return false;
    };
    let Some((_, Const::Aggregate(parts))) = m.consts.get(props as usize) else {
        return false;
    };
    parts
        .first()
        .is_some_and(|&kind| matches!(m.int_k(V::Const(kind)), Some((32, 10..=12))))
}

/// [`reuse_raw_loads`] when `LARP_REUSE_OPT` is on.
#[allow(dead_code)]
pub(crate) fn raw_loads(m: &mut Module) -> bool {
    reuse_opt() && reuse_raw_loads(m)
}

/// Narrows raw loads to the components read, then joins adjacent
/// constant-offset or aligned-base raw SRV reads of one view within a block
/// and between writes into sorted `mask = 3/7/15` reads. A raw view bounds
/// each dword individually; status and structured reads keep their rules.
pub(super) fn reuse_raw_loads(m: &mut Module) -> bool {
    if m.blocks.iter().any(|blk| {
        blk.phis.iter().chain(&blk.body).any(|&i| i as usize >= m.insts.len())
    }) {
        return false;
    }
    let mut changed = narrow_raw_loads(m);
    let effects = m.effects();
    let components = raw_load_components(m);
    let mut moved = BTreeMap::new();
    for b in 0..m.blocks.len() {
        let mut group_order = Vec::new();
        let mut groups = BTreeMap::<(u32, V, RawBase), Vec<RawLoadCand>>::new();
        let mut inserts = Vec::new();
        let body = std::mem::take(&mut m.blocks[b].body);
        for (pos, &i) in body.iter().enumerate() {
            if writes(m, &effects, i) {
                changed |= flush_raw_loads(m, &body, &mut group_order, &mut groups, &mut moved, &mut inserts);
                continue;
            }
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                continue;
            };
            if !is_raw_load(m, *f) {
                continue;
            }
            let [_, handle, offset, element, mask, alignment] = args[..] else {
                continue;
            };
            let (Some((8, mask)), Some((32, 4))) = (m.int_k(mask), m.int_k(alignment)) else {
                continue;
            };
            if !is_srv(m, handle)
                || !is_undef(m, element)
                || !matches!(mask, 1 | 3 | 7 | 15)
                || !components
                    .get(i as usize)
                    .copied()
                    .flatten()
                    .is_some_and(|used| used != 0 && u64::from(used) & !mask == 0)
            {
                continue;
            }
            let Some((base, delta)) = decompose_raw_offset(m, offset) else {
                continue;
            };
            if !delta.is_multiple_of(4) {
                continue;
            }
            let width = u64::from(mask.count_ones()) * 4;
            let key = (*f, handle, base);
            let list = groups.entry(key).or_insert_with(|| {
                group_order.push(key);
                Vec::new()
            });
            list.push(RawLoadCand {
                inst: i,
                pos,
                delta,
                width,
                offset,
            });
        }
        changed |= flush_raw_loads(m, &body, &mut group_order, &mut groups, &mut moved, &mut inserts);
        m.blocks[b].body = splice_inserts(body, inserts);
    }
    if !moved.is_empty() {
        let Module { blocks, insts, .. } = m;
        for blk in blocks.iter() {
            for &i in &blk.body {
                if let Op::Extract(V::Inst(load), component) = &mut insts[i as usize].op
                    && let Some(&(base, shift)) = moved.get(load)
                {
                    *load = base;
                    *component += shift;
                }
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Attr;

    fn function(m: &mut Module, name: &str, args: Vec<Ty>, opaque: bool) -> V {
        let t = m.int(32);
        let signature = m.func_ty(t, args);
        m.ptr(signature);
        m.function(name, signature, if opaque { None } else { Some(Attr::ReadNone) }, false)
    }

    fn body_ops<'a>(m: &'a Module, b: usize) -> Vec<&'a Op> {
        m.blocks[b].body.iter().map(|&i| &m.insts[i as usize].op).collect()
    }

    #[test]
    fn descriptor_pair_moves_only_to_a_point_that_must_use_it() {
        for skip in [false, true] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let group = function(&mut m, "dx.op.groupId.i32", vec![i32t; 2], false);
            let create = function(&mut m, "dx.op.createHandleFromHeap", vec![i32t, i32t, i1t, i1t], false);
            let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t; 3], false);
            let sink = function(&mut m, "sink", vec![i32t], true);
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let right_use = m.new_block();
            let end = m.new_block();
            let k = m.i32(0);
            let offset = m.i32(32);
            let no = m.bool(false);
            let condition = m.undef(i1t);
            let base = m.call(entry, group, vec![k, k]);
            m.terminate(entry, Term::CondBr(condition, left, right));
            for b in [left, right_use] {
                let index = m.bin(b, Bin::Add, base, offset);
                let h = m.call(b, create, vec![k, index, no, no]);
                let h = m.call(b, annotate, vec![k, h, k]);
                m.call(b, sink, vec![h]);
                m.terminate(b, Term::Br(end));
            }
            let next = if skip {
                Term::CondBr(condition, right_use, end)
            } else {
                Term::Br(right_use)
            };
            m.terminate(right, next);
            m.terminate(end, Term::Ret);
            assert_eq!(reuse_descriptors(&mut m), !skip);
            // groupId + (add, create, annotate) when moved.
            assert_eq!(m.blocks[entry].body.len(), if skip { 1 } else { 4 });
            // The moved pairs left their blocks; the sinks read the new pair.
            let V::Func(annotate_id) = annotate else { unreachable!() };
            for b in [left, right_use] {
                let calls = body_ops(&m, b)
                    .into_iter()
                    .filter(|op| matches!(op, Op::Call(f, _) if *f == annotate_id))
                    .count();
                assert_eq!(calls, usize::from(skip));
            }
        }
    }

    #[test]
    fn loop_handle_moves_to_entry_only_if_the_first_iteration_uses_it() {
        for may_skip in [false, true] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let create = function(&mut m, "dx.op.createHandleFromHeap", vec![i32t, i32t, i1t, i1t], false);
            let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t; 3], false);
            let sink = function(&mut m, "sink", vec![i32t], true);
            let entry = m.new_block();
            let head = m.new_block();
            let body = m.new_block();
            let exit = m.new_block();
            let code = m.i32(0);
            let slot = m.i32(15);
            let flag = m.bool(false);
            let condition = m.undef(i1t);
            m.terminate(entry, Term::Br(head));
            m.terminate(
                head,
                if may_skip {
                    Term::CondBr(condition, body, exit)
                } else {
                    Term::Br(body)
                },
            );
            let handle = m.call(body, create, vec![code, slot, flag, flag]);
            let annotated = m.call(body, annotate, vec![code, handle, code]);
            m.call(body, sink, vec![annotated]);
            m.terminate(body, Term::CondBr(condition, head, exit));
            m.terminate(exit, Term::Ret);
            assert_eq!(reuse_descriptors(&mut m), !may_skip);
            assert_eq!(m.blocks[entry].body.len(), if may_skip { 0 } else { 2 });
        }
    }

    #[test]
    fn descriptor_with_a_lane_varying_index_or_nonuniform_flag_never_moves() {
        for case in 0..2 {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let tid = function(&mut m, "dx.op.flattenedThreadIdInGroup.i32", vec![i32t], false);
            let group = function(&mut m, "dx.op.groupId.i32", vec![i32t; 2], false);
            let create = function(&mut m, "dx.op.createHandleFromHeap", vec![i32t, i32t, i1t, i1t], false);
            let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t; 3], false);
            let sink = function(&mut m, "sink", vec![i32t], true);
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let end = m.new_block();
            let (k, k96, k94) = (m.i32(0), m.i32(96), m.i32(94));
            let condition = m.undef(i1t);
            // Case 0: the index varies by lane. Case 1: uniform index, but
            // the pair says `NonUniformResourceIndex`.
            let (index, nonuniform) = if case == 0 {
                (m.call(entry, tid, vec![k96]), m.bool(false))
            } else {
                (m.call(entry, group, vec![k94, k]), m.bool(true))
            };
            let no = m.bool(false);
            m.terminate(entry, Term::CondBr(condition, left, right));
            for b in [left, right] {
                let h = m.call(b, create, vec![k, index, no, nonuniform]);
                let h = m.call(b, annotate, vec![k, h, k]);
                m.call(b, sink, vec![h]);
                m.terminate(b, Term::Br(end));
            }
            m.terminate(end, Term::Ret);
            assert!(!reuse_descriptors(&mut m), "case {case}");
            assert_eq!(m.blocks[entry].body.len(), 1);
            assert_eq!(m.blocks[left].body.len(), 3);
            assert_eq!(m.blocks[right].body.len(), 3);
        }
    }

    #[test]
    fn descriptor_past_a_discard_never_moves() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let void = m.void();
        let create = function(&mut m, "dx.op.createHandleFromHeap", vec![i32t, i32t, i1t, i1t], false);
        let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t; 3], false);
        let sink = function(&mut m, "sink", vec![i32t], true);
        let dty = m.func_ty(void, vec![i32t, i1t]);
        m.ptr(dty);
        let discard = m.function("dx.op.discard", dty, None, false);
        let entry = m.new_block();
        let head = m.new_block();
        let exit = m.new_block();
        let (code, slot, k82) = (m.i32(0), m.i32(15), m.i32(82));
        let flag = m.bool(false);
        let condition = m.undef(i1t);
        m.terminate(entry, Term::Br(head));
        m.call(head, discard, vec![k82, condition]);
        let handle = m.call(head, create, vec![code, slot, flag, flag]);
        let annotated = m.call(head, annotate, vec![code, handle, code]);
        m.call(head, sink, vec![annotated]);
        m.terminate(head, Term::CondBr(condition, head, exit));
        m.terminate(exit, Term::Ret);
        assert!(!reuse_descriptors(&mut m));
        assert!(m.blocks[entry].body.is_empty());
    }

    struct RawKit {
        raw: V,
        handle: V,
        k0: V,
        undef: V,
        mask1: V,
        align: V,
    }

    fn raw_kit(m: &mut Module, b: usize, kind: u32) -> RawKit {
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let ret = m.named_struct("test.load", vec![f32t, f32t, f32t, f32t, i32t]);
        let sig = m.func_ty(ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(sig);
        let raw = m.function("dx.op.rawBufferLoad.f32", sig, Some(Attr::ReadOnly), false);
        let property_type = m.named_struct("test.properties", vec![i32t; 2]);
        let annotate = function(m, "dx.op.annotateHandle", vec![i32t, i32t, property_type], false);
        let (k0, k216, kind) = (m.i32(0), m.i32(216), m.i32(kind));
        let props = m.aggregate(property_type, &[kind, k0]);
        let handle = m.call(b, annotate, vec![k216, k0, props]);
        RawKit {
            raw,
            handle,
            k0,
            undef: m.undef(i32t),
            mask1: m.i8(1),
            align: m.i32(4),
        }
    }

    fn extract_of(m: &Module, v: V) -> (V, u32) {
        let V::Inst(id) = v else { panic!("not an instruction") };
        let Op::Extract(base, comp) = m.insts[id as usize].op else {
            panic!("not an extract: {:?}", m.insts[id as usize].op)
        };
        (base, comp)
    }

    fn args_of(m: &Module, v: V) -> Vec<V> {
        let V::Inst(id) = v else { panic!("not an instruction") };
        let Op::Call(_, args) = &m.insts[id as usize].op else { panic!("not a call") };
        args.clone()
    }

    #[test]
    fn raw_components_coalesce_up_to_but_not_across_a_write() {
        let mut m = Module::default();
        let b = m.new_block();
        let kit = raw_kit(&mut m, b, 11);
        let f32t = m.float();
        let fence = function(&mut m, "fence", vec![], true);
        let sink = function(&mut m, "sink", vec![f32t; 3], true);
        let (second, third) = (m.i32(4), m.i32(8));
        let a = m.call(b, kit.raw, vec![kit.k0, kit.handle, kit.k0, kit.undef, kit.mask1, kit.align]);
        let x = m.extract(b, a, 0);
        let c = m.call(b, kit.raw, vec![kit.k0, kit.handle, second, kit.undef, kit.mask1, kit.align]);
        let y = m.extract(b, c, 0);
        m.call(b, fence, vec![]);
        let d = m.call(b, kit.raw, vec![kit.k0, kit.handle, third, kit.undef, kit.mask1, kit.align]);
        let z = m.extract(b, d, 0);
        m.call(b, sink, vec![x, y, z]);
        m.terminate(b, Term::Ret);
        assert!(reuse_raw_loads(&mut m));
        assert_eq!(extract_of(&m, y), (a, 1));
        assert_eq!(m.int_k(args_of(&m, a)[4]), Some((8, 3)));
        // The read after the write keeps its own load.
        assert_eq!(extract_of(&m, z), (d, 0));
        assert_eq!(m.int_k(args_of(&m, d)[4]), Some((8, 1)));
        m.write();
    }

    #[test]
    fn raw_loads_separated_by_a_uav_store_are_never_reused() {
        let mut m = Module::default();
        let b = m.new_block();
        let kit = raw_kit(&mut m, b, 11);
        let (i32t, i8t, f32t, void) = (m.int(32), m.int(8), m.float(), m.void());
        let property_type = m.named_struct("test.properties", vec![i32t; 2]);
        let sty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t]);
        m.ptr(sty);
        let store = m.function("dx.op.rawBufferStore.f32", sty, Some(Attr::NoUnwind), false);
        let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t, i32t, property_type], false);
        let sink = function(&mut m, "sink", vec![f32t; 2], true);
        let (k140, k216, uav) = (m.i32(140), m.i32(216), m.i32(11 | 0x1000));
        let props = m.aggregate(property_type, &[uav, kit.k0]);
        let out = m.call(b, annotate, vec![k216, kit.k0, props]);
        let k4 = m.i32(4);
        let a = m.call(b, kit.raw, vec![kit.k0, kit.handle, kit.k0, kit.undef, kit.mask1, kit.align]);
        let x = m.extract(b, a, 0);
        let fu = m.undef(f32t);
        m.call(b, store, vec![k140, out, kit.k0, kit.undef, x, fu, fu, fu, kit.mask1, kit.align]);
        let c = m.call(b, kit.raw, vec![kit.k0, kit.handle, k4, kit.undef, kit.mask1, kit.align]);
        let y = m.extract(b, c, 0);
        m.call(b, sink, vec![x, y]);
        m.terminate(b, Term::Ret);
        assert!(!reuse_raw_loads(&mut m));
        assert_eq!(extract_of(&m, x), (a, 0));
        assert_eq!(extract_of(&m, y), (c, 0));
        assert_eq!(m.int_k(args_of(&m, a)[4]), Some((8, 1)));
        assert_eq!(m.int_k(args_of(&m, c)[4]), Some((8, 1)));
    }

    #[test]
    fn uav_raw_loads_never_coalesce() {
        let mut m = Module::default();
        let b = m.new_block();
        let kit = raw_kit(&mut m, b, 11 | 0x1000);
        let f32t = m.float();
        let sink = function(&mut m, "sink", vec![f32t; 2], true);
        let k4 = m.i32(4);
        let a = m.call(b, kit.raw, vec![kit.k0, kit.handle, kit.k0, kit.undef, kit.mask1, kit.align]);
        let x = m.extract(b, a, 0);
        let c = m.call(b, kit.raw, vec![kit.k0, kit.handle, k4, kit.undef, kit.mask1, kit.align]);
        let y = m.extract(b, c, 0);
        m.call(b, sink, vec![x, y]);
        m.terminate(b, Term::Ret);
        assert!(!reuse_raw_loads(&mut m));
        assert_eq!(extract_of(&m, y), (c, 0));
    }

    #[test]
    fn raw_loads_sort_and_coalesce_aligned_and_biased_dynamic_offsets() {
        let mut m = Module::default();
        let b = m.new_block();
        let kit = raw_kit(&mut m, b, 11);
        let RawKit { raw, handle, k0, undef: u, mask1, align } = kit;
        let f32t = m.float();
        let input = function(&mut m, "input", vec![], false);
        let fence = function(&mut m, "fence", vec![], true);
        let sink = function(&mut m, "sink", vec![f32t; 4], true);
        let (k4, k8, k12, k28) = (m.i32(4), m.i32(8), m.i32(12), m.i32(28));

        // 1. Out-of-order loads of a 16-byte aligned base (8, 0, 12, 4).
        let idx = m.call(b, input, vec![]);
        let aligned = m.bin(b, Bin::Shl, idx, k4);
        let off8 = m.bin(b, Bin::Add, aligned, k8);
        let l8 = m.call(b, raw, vec![k0, handle, off8, u, mask1, align]);
        let e8 = m.extract(b, l8, 0);
        let l0 = m.call(b, raw, vec![k0, handle, aligned, u, mask1, align]);
        let e0 = m.extract(b, l0, 0);
        let off12 = m.bin(b, Bin::Add, aligned, k12);
        let l12 = m.call(b, raw, vec![k0, handle, off12, u, mask1, align]);
        let e12 = m.extract(b, l12, 0);
        let off4 = m.bin(b, Bin::Add, k4, aligned);
        let l4 = m.call(b, raw, vec![k0, handle, off4, u, mask1, align]);
        let e4 = m.extract(b, l4, 0);
        m.call(b, sink, vec![e0, e4, e8, e12]);

        // 2. `aligned32 + (x & 12)` has 20 bytes of headroom: 0, 4, 8 join;
        //    `aligned16 + (x & 12)` has 4: never joined (+4 may wrap).
        let k5 = m.i32(5);
        let aligned32 = m.bin(b, Bin::Shl, idx, k5);
        let raw_bias = m.call(b, input, vec![]);
        let bias = m.bin(b, Bin::And, raw_bias, k12);
        let biased = m.bin(b, Bin::Add, aligned32, bias);
        let b_off8 = m.bin(b, Bin::Add, biased, k8);
        let bl8 = m.call(b, raw, vec![k0, handle, b_off8, u, mask1, align]);
        let be8 = m.extract(b, bl8, 0);
        let bl0 = m.call(b, raw, vec![k0, handle, biased, u, mask1, align]);
        let be0 = m.extract(b, bl0, 0);
        let b_off4 = m.bin(b, Bin::Add, k4, biased);
        let bl4 = m.call(b, raw, vec![k0, handle, b_off4, u, mask1, align]);
        let be4 = m.extract(b, bl4, 0);
        m.call(b, sink, vec![be0, be4, be8, be0]);

        let wrap_biased = m.bin(b, Bin::Add, aligned, bias);
        let wb_off4 = m.bin(b, Bin::Add, wrap_biased, k4);
        let wbl0 = m.call(b, raw, vec![k0, handle, wrap_biased, u, mask1, align]);
        let wbe0 = m.extract(b, wbl0, 0);
        let wbl4 = m.call(b, raw, vec![k0, handle, wb_off4, u, mask1, align]);
        let wbe4 = m.extract(b, wbl4, 0);
        m.call(b, sink, vec![wbe0, wbe4, wbe0, wbe4]);

        // 3. An unaligned base, or a bias past 12, never joins.
        let unaligned_off = m.bin(b, Bin::Add, idx, k4);
        let ul0 = m.call(b, raw, vec![k0, handle, idx, u, mask1, align]);
        let ue0 = m.extract(b, ul0, 0);
        let ul4 = m.call(b, raw, vec![k0, handle, unaligned_off, u, mask1, align]);
        let ue4 = m.extract(b, ul4, 0);
        let wide_bias = m.bin(b, Bin::And, raw_bias, k28);
        let over_biased = m.bin(b, Bin::Add, aligned, wide_bias);
        let ob4 = m.bin(b, Bin::Add, over_biased, k4);
        let ol0 = m.call(b, raw, vec![k0, handle, over_biased, u, mask1, align]);
        let oe0 = m.extract(b, ol0, 0);
        let ol4 = m.call(b, raw, vec![k0, handle, ob4, u, mask1, align]);
        let oe4 = m.extract(b, ol4, 0);
        m.call(b, sink, vec![ue0, ue4, oe0, oe4]);

        // 4. After a write: delta 4 made after delta 8 gets `aligned + 4`
        //    made before the joined read.
        m.call(b, fence, vec![]);
        let f_off8 = m.bin(b, Bin::Add, aligned, k8);
        let fl8 = m.call(b, raw, vec![k0, handle, f_off8, u, mask1, align]);
        let fe8 = m.extract(b, fl8, 0);
        let f_off4 = m.bin(b, Bin::Add, aligned, k4);
        let fl4 = m.call(b, raw, vec![k0, handle, f_off4, u, mask1, align]);
        let fe4 = m.extract(b, fl4, 0);
        m.call(b, sink, vec![fe4, fe8, fe4, fe8]);
        m.terminate(b, Term::Ret);

        assert!(reuse_raw_loads(&mut m));

        let V::Inst(l8_i) = l8 else { panic!() };
        let V::Inst(bl8_i) = bl8 else { panic!() };
        let V::Inst(wbl4_i) = wbl4 else { panic!() };
        let V::Inst(ul4_i) = ul4 else { panic!() };
        let V::Inst(ol4_i) = ol4 else { panic!() };
        let V::Inst(fl8_i) = fl8 else { panic!() };
        assert_eq!(args_of(&m, l8)[2], aligned);
        assert_eq!(m.int_k(args_of(&m, l8)[4]), Some((8, 15)));
        assert_eq!(args_of(&m, bl8)[2], biased);
        assert_eq!(m.int_k(args_of(&m, bl8)[4]), Some((8, 7)));
        let fl8_args = args_of(&m, fl8);
        assert_eq!(m.int_k(fl8_args[4]), Some((8, 3)));
        assert_ne!(fl8_args[2], f_off4, "the late offset is not read before it is made");
        // The new `aligned + 4` comes before the joined read.
        let V::Inst(new_off) = fl8_args[2] else { panic!() };
        let pos = |id: u32| m.blocks[b].body.iter().position(|&i| i == id).unwrap();
        assert!(pos(new_off) < pos(fl8_i));
        for (ext, base, comp) in [
            (e0, l8_i, 0),
            (e4, l8_i, 1),
            (e8, l8_i, 2),
            (e12, l8_i, 3),
            (be0, bl8_i, 0),
            (be4, bl8_i, 1),
            (be8, bl8_i, 2),
            (wbe4, wbl4_i, 0),
            (ue4, ul4_i, 0),
            (oe4, ol4_i, 0),
            (fe4, fl8_i, 0),
            (fe8, fl8_i, 1),
        ] {
            assert_eq!(extract_of(&m, ext), (V::Inst(base), comp), "extract {ext:?}");
        }
        m.write();
    }

    #[test]
    fn raw_and_structured_loads_narrow_dead_lanes_and_refuse_wraps() {
        let mut m = Module::default();
        let b = m.new_block();
        let kit = raw_kit(&mut m, b, 11);
        let (i32t, f32t) = (m.int(32), m.float());
        let raw = kit.raw;
        let input = function(&mut m, "input", vec![], false);
        let sink_f = function(&mut m, "sink_f", vec![f32t, f32t], true);
        let sink_i = function(&mut m, "sink_i", vec![f32t, i32t], true);
        let prop_ty = m.named_struct("test.properties", vec![i32t; 2]);
        let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t, i32t, prop_ty], false);
        let (k0, k4, k8, k12, k16, k24, k216) =
            (m.i32(0), m.i32(4), m.i32(8), m.i32(12), m.i32(16), m.i32(24), m.i32(216));
        let k_wrap = m.i32(u32::MAX - 7);
        let (mask15, align, u) = (m.i8(15), m.i32(4), m.undef(i32t));
        let (k_uav, k_struct) = (m.i32(11 | 0x1000), m.i32(12 | 0x1000));
        let p_uav = m.aggregate(prop_ty, &[k_uav, k0]);
        let p_struct = m.aggregate(prop_ty, &[k_struct, k16]);
        let h_srv = kit.handle;
        let h_uav = m.call(b, annotate, vec![k216, k0, p_uav]);
        let h_struct = m.call(b, annotate, vec![k216, k0, p_struct]);
        let idx = m.call(b, input, vec![]);
        let aligned = m.bin(b, Bin::Shl, idx, k4);
        let raw_bias = m.call(b, input, vec![]);
        let bias12 = m.bin(b, Bin::And, raw_bias, k12);
        let biased = m.bin(b, Bin::Add, aligned, bias12);

        // 1. Trailing dead lanes (15 -> 3) on a raw UAV at any offset.
        let l_trail = m.call(b, raw, vec![k0, h_uav, idx, u, mask15, align]);
        let t0 = m.extract(b, l_trail, 0);
        let t1 = m.extract(b, l_trail, 1);
        m.call(b, sink_f, vec![t0, t1]);
        // 2. Leading dead lanes at a constant offset that cannot wrap.
        let l_const = m.call(b, raw, vec![k0, h_srv, k16, u, mask15, align]);
        let c2 = m.extract(b, l_const, 2);
        let c3 = m.extract(b, l_const, 3);
        m.call(b, sink_f, vec![c2, c3]);
        // 3. Leading dead lanes at a 16-byte aligned dynamic offset.
        let l_dyn = m.call(b, raw, vec![k0, h_uav, aligned, u, mask15, align]);
        let d2 = m.extract(b, l_dyn, 2);
        let d3 = m.extract(b, l_dyn, 3);
        m.call(b, sink_f, vec![d2, d3]);
        // 4. Structured view: element offset 16 -> 24.
        let l_st = m.call(b, raw, vec![k0, h_struct, idx, k16, mask15, align]);
        let s2 = m.extract(b, l_st, 2);
        let s3 = m.extract(b, l_st, 3);
        m.call(b, sink_f, vec![s2, s3]);
        // 5. 0xFFFF_FFF8 + 8 wraps: left alone.
        let l_wrap = m.call(b, raw, vec![k0, h_srv, k_wrap, u, mask15, align]);
        let w2 = m.extract(b, l_wrap, 2);
        let w3 = m.extract(b, l_wrap, 3);
        m.call(b, sink_f, vec![w2, w3]);
        // 6. Leading advance refused by the wrap, trailing still narrows.
        let l_wrap_trail = m.call(b, raw, vec![k0, h_srv, k_wrap, u, mask15, align]);
        let wt2 = m.extract(b, l_wrap_trail, 2);
        m.call(b, sink_f, vec![wt2, wt2]);
        // 7. Unaligned dynamic offset: no leading advance.
        let l_unaligned = m.call(b, raw, vec![k0, h_srv, idx, u, mask15, align]);
        let u2 = m.extract(b, l_unaligned, 2);
        let u3 = m.extract(b, l_unaligned, 3);
        m.call(b, sink_f, vec![u2, u3]);
        // 8. Biased base: no leading advance (+4 may wrap), trailing 15 -> 3.
        let l_biased = m.call(b, raw, vec![k0, h_srv, biased, u, mask15, align]);
        let b1 = m.extract(b, l_biased, 1);
        m.call(b, sink_f, vec![b1, b1]);
        // 9. The status component is read: untouched.
        let l_status = m.call(b, raw, vec![k0, h_srv, k8, u, mask15, align]);
        let st0 = m.extract(b, l_status, 0);
        let st4 = m.extract(b, l_status, 4);
        m.call(b, sink_i, vec![st0, st4]);
        m.terminate(b, Term::Ret);

        assert!(reuse_raw_loads(&mut m));

        assert_eq!(m.int_k(args_of(&m, l_trail)[4]), Some((8, 3)));
        assert_eq!(args_of(&m, l_const)[2], k24);
        assert_eq!(m.int_k(args_of(&m, l_const)[4]), Some((8, 3)));
        assert_eq!(extract_of(&m, c2), (l_const, 0));
        assert_eq!(extract_of(&m, c3), (l_const, 1));
        let V::Inst(dyn_off) = args_of(&m, l_dyn)[2] else { panic!() };
        assert!(matches!(m.insts[dyn_off as usize].op, Op::Bin(Bin::Add, base, k, ) if base == aligned && k == k8));
        assert_eq!(m.int_k(args_of(&m, l_dyn)[4]), Some((8, 3)));
        assert_eq!(extract_of(&m, d2), (l_dyn, 0));
        assert_eq!(extract_of(&m, d3), (l_dyn, 1));
        assert_eq!(args_of(&m, l_st)[3], k24);
        assert_eq!(m.int_k(args_of(&m, l_st)[4]), Some((8, 3)));
        assert_eq!(extract_of(&m, s2), (l_st, 0));
        assert_eq!(extract_of(&m, s3), (l_st, 1));
        assert_eq!(args_of(&m, l_wrap)[2], k_wrap);
        assert_eq!(m.int_k(args_of(&m, l_wrap)[4]), Some((8, 15)));
        assert_eq!(extract_of(&m, w2), (l_wrap, 2));
        assert_eq!(extract_of(&m, w3), (l_wrap, 3));
        assert_eq!(args_of(&m, l_wrap_trail)[2], k_wrap);
        assert_eq!(m.int_k(args_of(&m, l_wrap_trail)[4]), Some((8, 7)));
        assert_eq!(extract_of(&m, wt2), (l_wrap_trail, 2));
        assert_eq!(args_of(&m, l_unaligned)[2], idx);
        assert_eq!(m.int_k(args_of(&m, l_unaligned)[4]), Some((8, 15)));
        assert_eq!(extract_of(&m, u2), (l_unaligned, 2));
        assert_eq!(args_of(&m, l_biased)[2], biased);
        assert_eq!(m.int_k(args_of(&m, l_biased)[4]), Some((8, 3)));
        assert_eq!(extract_of(&m, b1), (l_biased, 1));
        assert_eq!(m.int_k(args_of(&m, l_status)[4]), Some((8, 15)));
        m.write();
    }

    #[test]
    fn cfg_dominators_and_loops() {
        let mut m = Module::default();
        let i1t = m.int(1);
        let c = m.undef(i1t);
        let [e, h, body, exit] = [m.new_block(), m.new_block(), m.new_block(), m.new_block()];
        m.terminate(e, Term::Br(h));
        m.terminate(h, Term::CondBr(c, body, exit));
        m.terminate(body, Term::Br(h));
        m.terminate(exit, Term::Ret);
        let cfg = Cfg::new(&m);
        assert!(!cfg.malformed);
        assert!(cfg.reducible(&m));
        assert!(cfg.dominates(e, exit) && cfg.dominates(h, body) && !cfg.dominates(body, exit));
        let loops = cfg.loops();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].header, h);
        assert_eq!(loops[0].entries, vec![e]);
        assert!(loops[0].body[body] && !loops[0].body[exit]);

        // A branch to a block that does not exist is malformed, not a panic.
        let mut bad = Module::default();
        let b0 = bad.new_block();
        bad.terminate(b0, Term::Br(7));
        let cfg = Cfg::new(&bad);
        assert!(cfg.malformed);
        assert!(!reuse_descriptors(&mut bad));
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Shape {
        /// `entry -> first -> later -> exit`: the first read dominates.
        Chain,
        /// `entry -> first | later -> exit`: neither dominates.
        Siblings,
        /// [`Self::Chain`] with a crowded block between the two reads.
        Crowded,
    }

    /// Two reads of one table word, each with its own offset arithmetic and
    /// readers, as a `Balanced` program keeps them. Returns the module and
    /// the second read's block.
    fn table_reads(slot: u8, shape: Shape) -> (crate::emit::shader::Shader, usize) {
        use crate::emit::bitcode::pred;
        let mut s = crate::emit::shader::Shader::new(false);
        let e = s.entry;
        let [first, hot, later, exit] = std::array::from_fn(|_| s.m.new_block());
        let z = s.m.i32(0);
        let group = s.op(e, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[z]);
        let sink = s.m.private_global("sink", s.t.i32);
        let read = |s: &mut crate::emit::shader::Shader, b: usize| {
            let handle = s.root_srv_handle(slot);
            let two = s.m.i32(2);
            let at = s.m.bin(b, Bin::Shl, group, two);
            let (none, mask, align) = (s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4));
            let ty = s.t.res_ret;
            let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ty, 139, &[handle, at, none, mask, align]);
            let x = s.m.extract(b, r, 0);
            let w = s.m.cast(b, Cast::Bitcast, x, s.t.i32);
            let k = s.m.i32(268_435_455);
            let index = s.m.bin(b, Bin::And, w, k);
            s.m.store(b, sink, index);
            r
        };
        match shape {
            Shape::Siblings => {
                let c = s.m.cmp(e, pred::EQ, group, z);
                s.m.terminate(e, Term::CondBr(c, first, later));
                s.m.terminate(first, Term::Br(exit));
            }
            Shape::Chain => {
                s.m.terminate(e, Term::Br(first));
                s.m.terminate(first, Term::Br(later));
            }
            Shape::Crowded => {
                s.m.terminate(e, Term::Br(first));
                s.m.terminate(first, Term::Br(hot));
                let mut values = Vec::new();
                for k in 0..64 {
                    let c = s.m.i32(k);
                    values.push(s.m.bin(hot, Bin::Add, group, c));
                }
                for v in values {
                    s.m.store(hot, sink, v);
                }
                s.m.terminate(hot, Term::Br(later));
            }
        }
        read(&mut s, first);
        read(&mut s, later);
        if shape == Shape::Crowded {
            // A read of another word keeps the view live across the window,
            // so joining can only add the first read's lane there.
            let handle = s.root_srv_handle(slot);
            let (none, mask, align) = (s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4));
            let ty = s.t.res_ret;
            let other = s.op(later, "rawBufferLoad.f32", Attr::ReadOnly, ty, 139, &[handle, group, none, mask, align]);
            let x = s.m.extract(later, other, 0);
            let w = s.m.cast(later, Cast::Bitcast, x, s.t.i32);
            s.m.store(later, sink, w);
        }
        s.m.terminate(later, Term::Br(exit));
        s.m.terminate(exit, Term::Ret);
        (s, later)
    }

    fn raw_reads(m: &Module) -> usize {
        let cfg = Cfg::new(m);
        cfg.order
            .iter()
            .flat_map(|&b| &m.blocks[b].body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if is_raw_load(m, f)))
            .count()
    }

    #[test]
    fn a_dominated_table_read_takes_the_first_reads_lanes() {
        use crate::emit::shader::SLOT_TABLES;
        let (mut s, later) = table_reads(SLOT_TABLES, Shape::Chain);
        assert_eq!(raw_reads(&s.m), 2);
        let peak = super::super::opt::pressure::scalar_peak(&s.m);
        assert!(reuse_fixed_reads(&mut s.m));
        assert_eq!(raw_reads(&s.m), 1);
        assert_eq!(s.m.ssa_check(), Ok(()));
        // The dominated block keeps only its store: the read, its offset and
        // the mask it took all join the first block's.
        assert_eq!(s.m.blocks[later].body.len(), 1);
        assert!(super::super::opt::pressure::scalar_peak(&s.m) <= peak);
        assert!(!reuse_fixed_reads(&mut s.m));
    }

    #[test]
    fn table_reads_on_disjoint_paths_or_across_a_crowded_window_stay() {
        use crate::emit::shader::{SLOT_MEMORY, SLOT_TABLES};
        for (slot, shape) in [
            (SLOT_TABLES, Shape::Siblings),
            (SLOT_TABLES, Shape::Crowded),
            // Title memory is not a host table: a store may change it.
            (SLOT_MEMORY, Shape::Chain),
        ] {
            let (mut s, later) = table_reads(slot, shape);
            let (body, reads) = (s.m.blocks[later].body.clone(), raw_reads(&s.m));
            assert!(!reuse_fixed_reads(&mut s.m));
            assert_eq!(s.m.blocks[later].body, body);
            assert_eq!(raw_reads(&s.m), reads);
            assert_eq!(s.m.ssa_check(), Ok(()));
        }
    }

    #[test]
    fn joined_indices_keep_uniform_and_non_uniform_heap_reads_apart() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let create = function(&mut m, "dx.op.createHandleFromHeap", vec![i32t, i32t, i1t, i1t], false);
        let sink = function(&mut m, "sink", vec![i32t], true);
        let [e, later, exit] = std::array::from_fn(|_| m.new_block());
        let seed = m.call(e, sink, vec![]);
        let k = m.i32(15);
        let (code, no, yes) = (m.i32(218), m.bool(false), m.bool(true));
        let a = m.bin(e, Bin::And, seed, k);
        let ha = m.call(e, create, vec![code, a, no, no]);
        m.call(e, sink, vec![ha]);
        m.terminate(e, Term::Br(later));
        let b = m.bin(later, Bin::And, seed, k);
        let hb = m.call(later, create, vec![code, b, no, yes]);
        m.call(later, sink, vec![hb]);
        m.terminate(later, Term::Br(exit));
        m.terminate(exit, Term::Ret);
        merge_dominated_users(&mut m, &BTreeSet::new(), vec![seed]);
        // `b` feeds a non-uniform index, `a` a uniform one: both stay.
        assert!(m.blocks[later].body.iter().any(|&i| V::Inst(i) == b));
        assert_eq!(m.ssa_check(), Ok(()));
    }

    #[test]
    fn extended_bounds_and_disjoint_or_raw_offsets_coalesce() {
        let mut m = Module::default();
        let b = m.new_block();
        let kit = raw_kit(&mut m, b, 11);
        let (i32t, i8t, f32t) = (m.int(32), m.int(8), m.float());
        let input = function(&mut m, "input", vec![], false);
        let tid_fn = function(&mut m, "dx.op.threadIdInGroup.i32", vec![i32t], false);
        let cb_fn = function(&mut m, "dx.op.unaryBits.i32", vec![i32t; 2], false);
        let ter_fn = function(&mut m, "dx.op.tertiary.i32", vec![i32t; 4], false);
        let sink = function(&mut m, "sink", vec![f32t; 2], true);
        let (_k0, k2, k4, k8, k31, k49, k52, k96) = (
            m.i32(0),
            m.i32(2),
            m.i32(4),
            m.i32(8),
            m.i32(31),
            m.i32(49),
            m.i32(52),
            m.i32(96),
        );
        let x = m.call(b, input, vec![]);
        let tid = m.call(b, tid_fn, vec![k96]);
        let cb = m.call(b, cb_fn, vec![k31, x]);
        let ubfe = m.call(b, ter_fn, vec![k52, k4, k2, tid]);
        let umad = m.call(b, ter_fn, vec![k49, ubfe, k4, k8]);
        let shl = m.bin(b, Bin::Shl, cb, k2);
        let u8_undef = m.undef(i8t);
        let small = m.cast(b, Cast::ZExt, u8_undef, i32t);
        let aligned = m.bin(b, Bin::Shl, x, k4);
        assert_eq!(even_low_bits(&m, umad, 6), 2);
        assert_eq!(u32_max_bound(&m, tid, 6), Some(1023));
        assert_eq!(u32_max_bound(&m, cb, 6), Some(32));
        assert_eq!(u32_max_bound(&m, ubfe, 6), Some(15));
        assert_eq!(u32_max_bound(&m, umad, 6), Some(15 * 4 + 8));
        assert_eq!(u32_max_bound(&m, shl, 6), Some(128));
        assert_eq!(u32_max_bound(&m, small, 6), Some(255));

        let off4 = m.bin(b, Bin::Or, aligned, k4);
        let off8 = m.bin(b, Bin::Or, aligned, k8);
        let l4 = m.call(b, kit.raw, vec![kit.k0, kit.handle, off4, kit.undef, kit.mask1, kit.align]);
        let e4 = m.extract(b, l4, 0);
        let l8 = m.call(b, kit.raw, vec![kit.k0, kit.handle, off8, kit.undef, kit.mask1, kit.align]);
        let e8 = m.extract(b, l8, 0);
        m.call(b, sink, vec![e4, e8]);
        m.terminate(b, Term::Ret);
        assert!(reuse_raw_loads(&mut m));
        assert_eq!(extract_of(&m, e4), (l4, 0));
        assert_eq!(extract_of(&m, e8), (l4, 1));
        assert_eq!(m.int_k(args_of(&m, l4)[4]), Some((8, 3)));
    }
}
