//! `LARP_HALF_LANES` (on unless `0`, `off` or `false`): packed `f16x2` joins
//! split into one join per 16-bit lane.
//!
//! The lowering keeps a pair of console halves in one `i32` register: it
//! packs them (`lo | hi << 16`, each half the `legacyF32ToF16` bits or a mask
//! of them) before a control-flow merge and unpacks them after it
//! (`x & 0xFFFF`, `x >> 16`) for `legacyF16ToF32`. Across a phi (or a select)
//! the pack and the unpack are pure ALU and register traffic: here such a join
//! becomes one join per lane, each lane an `i32` whose upper 16 bits are zero,
//! so the incoming packs and the outgoing unpacks go away:
//!
//! ```text
//! a = or (narrow x), (shl (narrow y), 16)        a0 = narrow x ; a1 = narrow y
//! p = phi [a, A], [b, B]                     ->  p0 = phi [a0, A], [b0, B]
//! w0 = legacyF16ToF32 (and p, 0xFFFF)            p1 = phi [a1, A], [b1, B]
//! w1 = legacyF16ToF32 (lshr p, 16)               w0 = legacyF16ToF32 p0 ; w1 = legacyF16ToF32 p1
//! ```
//!
//! Tequila's IR has no `half` type (16-bit floats are integer bits, widened by
//! `legacyF16ToF32`, which reads the low 16 bits only), so the lanes are kept
//! as zero-extended `i32` words rather than LMB's native `half` values. Every
//! rewrite is an exact integer identity: no float is touched, so `-0.0`, NaN
//! payloads and denormal bits pass through unchanged.
//!
//! Only joins whose lanes reach `legacyF16ToF32` are considered (an `i32` join
//! that is not an `f16x2` pair is never split), and only when every lane of
//! every input is known exactly and the original join dies (every use is a lane
//! extract, a split join, or packing that only feeds split joins): otherwise
//! two lane registers would stay live beside the packed one.
//!
//! GPL-3.0-or-later adaptation of larp-more-better v0.6.1
//! `emit/bitcode/opt/half_lanes.rs`, ported to Tequila's `Module` / `Op` IR.

use super::{Bin, Cast, Const, Inst, Module, Op, Term, V, for_each_operand, map_operands};

/// How deep [`lane_of`] follows packing arithmetic.
const LANE_DEPTH: u8 = 8;
/// How deep the packing a join feeds may go and still die with it.
const LANE_USE_DEPTH: u8 = 4;
/// How deep [`zero_high`] asks for an unsigned bound.
const BOUND_DEPTH: u32 = 6;
/// `legacyF16ToF32`: widens the low 16 bits of its operand.
const WIDEN: &str = "dx.op.legacyF16ToF32";
const WIDEN_OPCODE: i64 = 131;
/// `legacyF32ToF16`: the half's bits in the low 16 bits, the rest zero.
const NARROW: &str = "dx.op.legacyF32ToF16";
const NARROW_OPCODE: i64 = 130;

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `LARP_HALF_LANES` forced on or off (tests on this thread only).
#[cfg(test)]
pub(crate) fn with_half_lanes<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&FORCED, Some(on), f)
}

/// `LARP_HALF_LANES`: on unless set to `0`, `off` or `false`.
pub(crate) fn half_lanes_on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_HALF_LANES"))
}

/// What one 16-bit lane of a 32-bit value is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    /// The low 16 bits of a value whose upper 16 bits are known zero.
    Word(V),
    /// A constant.
    Bits(u16),
    /// Lane `.1` of join `.0` (an `i32` phi or select).
    Join(u32, u8),
}

/// What an instruction is to the split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Other,
    /// An `i32` phi or select that may hold a packed pair.
    Join,
    /// An `i32` phi or select whose every input is zero-high (or such a join):
    /// already one lane, as the split leaves them, so never split again.
    Lane,
}

/// [`Kind`] of every instruction: the zero-high joins are the greatest set
/// whose inputs are each zero-high or in the set (a loop-carried lane stays
/// zero-high by induction over the iterations).
fn join_kinds(m: &Module, home: &[Option<usize>], i32t: super::Ty) -> Vec<Kind> {
    let n = home.len();
    let mut kinds: Vec<Kind> = (0..n)
        .map(|i| {
            if home[i].is_some()
                && m.insts[i].ty == i32t
                && matches!(m.insts[i].op, Op::Phi(_) | Op::Select(..))
            {
                Kind::Lane
            } else {
                Kind::Other
            }
        })
        .collect();
    loop {
        let mut changed = false;
        for j in 0..n {
            if kinds[j] != Kind::Lane {
                continue;
            }
            let lane = |v: V| match v {
                V::Inst(q) if kinds.get(q as usize) == Some(&Kind::Lane) => true,
                _ => zero_high(m, v),
            };
            let inputs = join_inputs(m, j as u32);
            if inputs.is_empty() || !inputs.into_iter().all(lane) {
                kinds[j] = Kind::Join;
                changed = true;
            }
        }
        if !changed {
            return kinds;
        }
    }
}

/// How a lane extract reads its join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SinkKind {
    /// `and j, 0xFFFF`: is lane 0.
    Low,
    /// `and j, k` with `k < 0xFFFF`: lane 0, masked.
    Mask,
    /// `lshr j, 16`: is lane 1.
    High,
    /// `trunc j` to 16 bits or fewer: lane 0, truncated.
    Trunc,
    /// `legacyF16ToF32(j)`: widens lane 0.
    Widen,
}

#[derive(Clone, Copy, Debug)]
struct Sink {
    user: u32,
    join: u32,
    lane: u8,
    kind: SinkKind,
}

struct LanePair {
    join: u32,
    lane: u8,
    inputs: Vec<Option<Lane>>,
    blocked: bool,
}

fn is_i32(m: &Module, v: V) -> bool {
    m.int_bits(m.type_of(v)) == Some(32)
}

/// `f(op)` when `v` is the instruction `i` with a call to `name` (`opcode`, one argument).
fn unary_call_arg(m: &Module, i: u32, name: &str, opcode: i64) -> Option<V> {
    let Op::Call(f, args) = &m.insts[i as usize].op else {
        return None;
    };
    let &[code, x] = args.as_slice() else {
        return None;
    };
    (m.funcs[*f as usize].name == name && m.int_value(code) == Some(opcode)).then_some(x)
}

/// The upper 16 bits of `v` are known zero.
fn zero_high(m: &Module, v: V) -> bool {
    let V::Inst(i) = v else {
        return m.int_k(v).is_some_and(|(_, k)| k <= 0xFFFF);
    };
    if unary_call_arg(m, i, NARROW, NARROW_OPCODE).is_some() {
        return true;
    }
    if let Op::Cast(Cast::ZExt, x) = m.insts[i as usize].op
        && m.int_bits(m.type_of(x)).is_some_and(|b| b <= 16)
    {
        return true;
    }
    is_i32(m, v) && m.unsigned_max(v, 32, BOUND_DEPTH) <= 0xFFFF
}

/// Lane `lane` (0: bits 0-15, 1: bits 16-31) of the `i32` value `v`, if known
/// exactly; joins stop the walk as [`Lane::Join`].
fn lane_of(m: &Module, v: V, lane: u8, is_join: &[Kind], depth: u8) -> Option<Lane> {
    match v {
        V::Const(c) => {
            let (ty, k) = &m.consts[c as usize];
            if m.int_bits(*ty) != Some(32) {
                return None;
            }
            match k {
                // `and undef, 0xFFFF` and `lshr undef, 16` may both be 0.
                Const::Undef => Some(Lane::Bits(0)),
                Const::Int(x) => Some(Lane::Bits(((*x as u64) >> (16 * u32::from(lane))) as u16)),
                _ => None,
            }
        }
        V::Inst(i) => {
            if !is_i32(m, v) {
                return None;
            }
            match is_join[i as usize] {
                Kind::Join => return Some(Lane::Join(i, lane)),
                // Already one lane: zero-high by every path.
                Kind::Lane => return Some(if lane == 0 { Lane::Word(v) } else { Lane::Bits(0) }),
                Kind::Other => {}
            }
            if lane == 1 && zero_high(m, v) {
                return Some(Lane::Bits(0));
            }
            if let Some(depth) = depth.checked_sub(1)
                && let Some(l) = lane_through(m, i, lane, is_join, depth)
            {
                return Some(l);
            }
            (lane == 0 && zero_high(m, v)).then_some(Lane::Word(v))
        }
        _ => None,
    }
}

/// [`lane_of`] through the packing instruction `i`.
fn lane_through(m: &Module, i: u32, lane: u8, is_join: &[Kind], depth: u8) -> Option<Lane> {
    let shift16 = |s: V| m.int_k(s) == Some((32, 16));
    match m.insts[i as usize].op {
        Op::Cast(Cast::ZExt, x) => {
            // zext (trunc y to i16): the low half of `y`.
            if lane == 1 {
                return Some(Lane::Bits(0));
            }
            let V::Inst(t) = x else { return None };
            match m.insts[t as usize].op {
                Op::Cast(Cast::Trunc, y) if m.int_bits(m.type_of(x)) == Some(16) => {
                    lane_of(m, y, 0, is_join, depth)
                }
                _ => None,
            }
        }
        Op::Bin(Bin::And, a, b) => {
            let (x, k) = match (m.int_k(a), m.int_k(b)) {
                (_, Some((32, k))) => (a, k),
                (Some((32, k)), _) => (b, k),
                _ => return None,
            };
            match (k >> (16 * u32::from(lane))) & 0xFFFF {
                0 => Some(Lane::Bits(0)),
                0xFFFF => lane_of(m, x, lane, is_join, depth),
                _ => None,
            }
        }
        Op::Bin(Bin::Or | Bin::Xor, a, b) => lane_beside_zero(m, a, b, lane, is_join, depth),
        Op::Bin(Bin::Add, a, b) => {
            // Lane 1 of a sum is the sum of lanes 1 only without a carry
            // out of lane 0, which an operand with lane 0 zero rules out.
            let carry_free = lane == 0
                || [a, b]
                    .into_iter()
                    .any(|x| lane_of(m, x, 0, is_join, depth) == Some(Lane::Bits(0)));
            if carry_free {
                lane_beside_zero(m, a, b, lane, is_join, depth)
            } else {
                None
            }
        }
        Op::Bin(Bin::Shl, x, s) if shift16(s) => {
            if lane == 0 {
                Some(Lane::Bits(0))
            } else {
                lane_of(m, x, 0, is_join, depth)
            }
        }
        Op::Bin(Bin::LShr, x, s) if shift16(s) => {
            if lane == 1 {
                Some(Lane::Bits(0))
            } else {
                lane_of(m, x, 1, is_join, depth)
            }
        }
        _ => None,
    }
}

/// The lane of `a op b` when that lane of one operand is zero (`or`, `xor`
/// and carry-free `add` then give the other's).
fn lane_beside_zero(m: &Module, a: V, b: V, lane: u8, is_join: &[Kind], depth: u8) -> Option<Lane> {
    let zero = Some(Lane::Bits(0));
    let la = lane_of(m, a, lane, is_join, depth);
    if la == zero {
        return lane_of(m, b, lane, is_join, depth);
    }
    if lane_of(m, b, lane, is_join, depth) == zero {
        la
    } else {
        None
    }
}

/// The join `u` extracts a lane of, which lane, and how.
fn sink_of(m: &Module, u: u32, is_join: &[Kind]) -> Option<Sink> {
    let join_of = |v: V| match v {
        V::Inst(j) if is_join[j as usize] == Kind::Join => Some(j),
        _ => None,
    };
    let inst = &m.insts[u as usize];
    let (join, lane, kind) = match inst.op {
        Op::Bin(Bin::And, a, b) => {
            let (j, k) = match (join_of(a), join_of(b)) {
                (Some(j), None) => (j, b),
                (None, Some(j)) => (j, a),
                _ => return None,
            };
            let Some((32, k)) = m.int_k(k) else { return None };
            match k {
                0xFFFF => (j, 0, SinkKind::Low),
                k if k < 0xFFFF => (j, 0, SinkKind::Mask),
                _ => return None,
            }
        }
        Op::Bin(Bin::LShr, a, s) if m.int_k(s) == Some((32, 16)) => (join_of(a)?, 1, SinkKind::High),
        Op::Cast(Cast::Trunc, a) if m.int_bits(inst.ty).is_some_and(|b| b <= 16) => {
            (join_of(a)?, 0, SinkKind::Trunc)
        }
        Op::Call(..) => (join_of(unary_call_arg(m, u, WIDEN, WIDEN_OPCODE)?)?, 0, SinkKind::Widen),
        _ => return None,
    };
    Some(Sink { user: u, join, lane, kind })
}

/// The lane `s` extracts reaches `legacyF16ToF32` (as is, or masked to its low half).
fn feeds_half(m: &Module, s: &Sink, users: &[Vec<u32>]) -> bool {
    if s.kind == SinkKind::Widen {
        return true;
    }
    let widens = |w: u32, x: u32| unary_call_arg(m, w, WIDEN, WIDEN_OPCODE) == Some(V::Inst(x));
    users[s.user as usize].iter().any(|&w| {
        widens(w, s.user)
            || (matches!(m.insts[w as usize].op, Op::Bin(Bin::And, a, b)
                    if (a == V::Inst(s.user) && m.int_k(b) == Some((32, 0xFFFF)))
                        || (b == V::Inst(s.user) && m.int_k(a) == Some((32, 0xFFFF))))
                && users[w as usize].iter().any(|&x| widens(x, w)))
    })
}

fn join_inputs(m: &Module, join: u32) -> Vec<V> {
    match &m.insts[join as usize].op {
        Op::Phi(incoming) => incoming.iter().map(|&(v, _)| v).collect(),
        &Op::Select(_, t, f) => vec![t, f],
        _ => Vec::new(),
    }
}

fn is_lane_plumbing(m: &Module, i: u32) -> bool {
    let inst = &m.insts[i as usize];
    m.int_bits(inst.ty) == Some(32)
        && matches!(
            inst.op,
            Op::Bin(Bin::And | Bin::Or | Bin::Xor | Bin::Add | Bin::Shl | Bin::LShr, ..)
        )
}

struct Uses<'a> {
    users: &'a [Vec<u32>],
    term_use: &'a [bool],
    sink_join: &'a [Option<u32>],
}

/// Packing arithmetic `i` whose every use is a split join (or more such
/// packing): it dies with them.
fn plumbing_dies(m: &Module, i: u32, uses: &Uses<'_>, folded: &[bool], depth: u8) -> bool {
    let Some(depth) = depth.checked_sub(1) else {
        return false;
    };
    !uses.term_use[i as usize]
        && is_lane_plumbing(m, i)
        && uses.users[i as usize]
            .iter()
            .all(|&u| folded[u as usize] || plumbing_dies(m, u, uses, folded, depth))
}

/// Every use of `join` goes once it is split.
fn join_dies(m: &Module, join: u32, uses: &Uses<'_>, folded: &[bool]) -> bool {
    !uses.term_use[join as usize]
        && uses.users[join as usize].iter().all(|&u| {
            folded[u as usize]
                || uses.sink_join[u as usize] == Some(join)
                || plumbing_dies(m, u, uses, folded, LANE_USE_DEPTH)
        })
}

impl Module {
    /// [`Module::split_f16x2_joins`] when `LARP_HALF_LANES` is on.
    #[allow(dead_code)] // wired by the coordinator into the `IDIOMS` passes
    pub(crate) fn run_half_lanes(&mut self) -> bool {
        half_lanes_on() && self.split_f16x2_joins()
    }

    /// Splits each packed `f16x2` `i32` join whose halves reach
    /// `legacyF16ToF32` into one zero-high `i32` join per lane (module doc).
    /// Returns whether anything changed; on any shape it does not know, it
    /// changes nothing.
    #[allow(dead_code)] // wired by the coordinator into the `IDIOMS` passes
    pub(crate) fn split_f16x2_joins(&mut self) -> bool {
        if !self.funcs.iter().any(|f| f.name == WIDEN) {
            return false;
        }
        let Some(i32t) = self.ty_i32 else {
            return false;
        };
        let n = self.insts.len();
        let mut home = vec![None; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Some(slot) = home.get_mut(i as usize) {
                    *slot = Some(b);
                }
            }
        }
        let is_join = join_kinds(self, &home, i32t);
        if !is_join.contains(&Kind::Join) {
            return false;
        }
        let mut users = vec![Vec::new(); n];
        let mut term_use = vec![false; n];
        for blk in &self.blocks {
            for &u in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[u as usize].op, |v| {
                    if let V::Inst(d) = v
                        && let Some(list) = users.get_mut(d as usize)
                    {
                        list.push(u);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(d), ..)) = blk.term
                && let Some(t) = term_use.get_mut(d as usize)
            {
                *t = true;
            }
        }
        for list in &mut users {
            list.dedup();
        }
        let mut sinks = Vec::new();
        let mut sink_join = vec![None; n];
        for blk in &self.blocks {
            for &u in &blk.body {
                if let Some(s) = sink_of(self, u, &is_join) {
                    sink_join[u as usize] = Some(s.join);
                    sinks.push(s);
                }
            }
        }
        let seeds: Vec<Sink> = sinks
            .iter()
            .filter(|s| feeds_half(self, s, &users))
            .copied()
            .collect();
        if seeds.is_empty() {
            return false;
        }

        // Every lane of every join the halves need, and what each input's lane is.
        let mut slot = vec![[None::<usize>; 2]; n];
        let mut pairs: Vec<LanePair> = Vec::new();
        let mut stack: Vec<(u32, u8)> = seeds.iter().map(|s| (s.join, s.lane)).collect();
        while !stack.is_empty() {
            while let Some((join, lane)) = stack.pop() {
                if slot[join as usize][usize::from(lane)].is_some() {
                    continue;
                }
                let inputs: Vec<Option<Lane>> = join_inputs(self, join)
                    .into_iter()
                    .map(|v| lane_of(self, v, lane, &is_join, LANE_DEPTH))
                    .collect();
                for l in inputs.iter().flatten() {
                    if let Lane::Join(q, ql) = *l
                        && slot[q as usize][usize::from(ql)].is_none()
                    {
                        stack.push((q, ql));
                    }
                }
                let blocked = inputs.is_empty() || inputs.iter().any(Option::is_none);
                slot[join as usize][usize::from(lane)] = Some(pairs.len());
                pairs.push(LanePair { join, lane, inputs, blocked });
            }
            // A join taken apart needs every lane its extracts read.
            stack = sinks
                .iter()
                .filter(|s| {
                    let lanes = slot[s.join as usize];
                    lanes.iter().any(Option::is_some) && lanes[usize::from(s.lane)].is_none()
                })
                .map(|s| (s.join, s.lane))
                .collect();
        }

        let uses = Uses { users: &users, term_use: &term_use, sink_join: &sink_join };
        let mut folded = vec![false; n];
        loop {
            let mut changed = false;
            for p in 0..pairs.len() {
                if pairs[p].blocked {
                    continue;
                }
                let needs_blocked = pairs[p].inputs.iter().flatten().any(|l| match *l {
                    Lane::Join(q, ql) => slot[q as usize][usize::from(ql)].is_none_or(|d| pairs[d].blocked),
                    _ => false,
                });
                let sibling_blocked = slot[pairs[p].join as usize]
                    .iter()
                    .flatten()
                    .any(|&s| pairs[s].blocked);
                if needs_blocked || sibling_blocked {
                    pairs[p].blocked = true;
                    changed = true;
                }
            }
            for (j, f) in folded.iter_mut().enumerate() {
                *f = slot[j].iter().any(Option::is_some) && slot[j].iter().flatten().all(|&p| !pairs[p].blocked);
            }
            for j in 0..n {
                if folded[j] && !join_dies(self, j as u32, &uses, &folded) {
                    for p in slot[j].into_iter().flatten() {
                        pairs[p].blocked = true;
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if !seeds.iter().any(|s| folded[s.join as usize]) {
            return false;
        }

        // One zero-high `i32` join per lane, beside the packed one.
        let mut twin = vec![[None::<u32>; 2]; n];
        for p in pairs.iter().filter(|p| folded[p.join as usize]) {
            let Some(b) = home[p.join as usize] else { continue };
            let id = self.insts.len() as u32;
            let (op, list) = match self.insts[p.join as usize].op {
                Op::Phi(_) => (Op::Phi(Vec::new()), &mut self.blocks[b].phis),
                Op::Select(c, ..) => (Op::Select(c, V::Inst(id), V::Inst(id)), &mut self.blocks[b].body),
                _ => continue,
            };
            let Some(at) = list.iter().position(|&x| x == p.join) else { continue };
            list.insert(at + 1, id);
            self.insts.push(Inst { ty: i32t, op });
            twin[p.join as usize][usize::from(p.lane)] = Some(id);
        }
        for p in pairs.iter().filter(|p| folded[p.join as usize]) {
            let Some(id) = twin[p.join as usize][usize::from(p.lane)] else { continue };
            let lanes: Vec<V> = p
                .inputs
                .iter()
                .map(|l| match l.expect("a folded lane is known") {
                    Lane::Word(w) => w,
                    Lane::Bits(bits) => self.i32(u32::from(bits)),
                    Lane::Join(q, ql) => V::Inst(twin[q as usize][usize::from(ql)].expect("a folded twin")),
                })
                .collect();
            let op = match &self.insts[p.join as usize].op {
                Op::Phi(incoming) => Op::Phi(incoming.iter().zip(&lanes).map(|(&(_, b), &v)| (v, b)).collect()),
                &Op::Select(c, ..) => Op::Select(c, lanes[0], lanes[1]),
                _ => unreachable!("a join is a phi or a select"),
            };
            self.insts[id as usize].op = op;
        }

        // The extracts read the lanes.
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut dead_roots: Vec<u32> = Vec::new();
        for s in sinks.iter().filter(|s| folded[s.join as usize]) {
            let Some(lane) = twin[s.join as usize][usize::from(s.lane)] else { continue };
            let lane = V::Inst(lane);
            let join = V::Inst(s.join);
            match s.kind {
                SinkKind::Low | SinkKind::High => {
                    repl[s.user as usize] = Some(lane);
                    dead_roots.push(s.user);
                }
                SinkKind::Mask | SinkKind::Trunc | SinkKind::Widen => {
                    map_operands(&mut self.insts[s.user as usize].op, |v| if v == join { lane } else { v });
                }
            }
        }
        let resolve = |v: V| match v {
            V::Inst(i) => repl.get(i as usize).copied().flatten().unwrap_or(v),
            _ => v,
        };
        for b in 0..self.blocks.len() {
            for k in 0..self.blocks[b].phis.len() + self.blocks[b].body.len() {
                let blk = &self.blocks[b];
                let i = if k < blk.phis.len() { blk.phis[k] } else { blk.body[k - blk.phis.len()] };
                map_operands(&mut self.insts[i as usize].op, resolve);
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(resolve(c), t, f));
            }
        }
        for v in &mut self.class_inputs {
            *v = resolve(*v);
        }
        dead_roots.extend((0..n as u32).filter(|&j| folded[j as usize]));
        drop_unused_packing(self, &dead_roots);
        true
    }
}

/// Takes out of their blocks the packed joins and extracts in `roots`, and
/// the pure arithmetic only they read, once nothing reads them (a mark and
/// sweep, so a dead loop-carried join and its packing go together).
fn drop_unused_packing(m: &mut Module, roots: &[u32]) {
    let n = m.insts.len();
    let pure = |op: &Op| matches!(op, Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Phi(_));
    let mut placed = vec![false; n];
    for blk in &m.blocks {
        for &i in blk.phis.iter().chain(&blk.body) {
            placed[i as usize] = true;
        }
    }
    // Candidates: the roots and the pure operands only reached from them.
    let mut cand = vec![false; n];
    let mut work: Vec<u32> = roots.to_vec();
    while let Some(i) = work.pop() {
        let iu = i as usize;
        if cand[iu] || !placed[iu] || !pure(&m.insts[iu].op) {
            continue;
        }
        cand[iu] = true;
        for_each_operand(&m.insts[iu].op, |v| {
            if let V::Inst(d) = v {
                work.push(d);
            }
        });
    }
    // Anything else placed, the branches and the notes other passes keep, is live.
    let mut live = vec![false; n];
    let mut mark: Vec<u32> = Vec::new();
    for blk in &m.blocks {
        for &i in blk.phis.iter().chain(&blk.body) {
            if !cand[i as usize] {
                mark.push(i);
            }
        }
        if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
            mark.push(c);
        }
    }
    mark.extend(m.class_products.iter().copied());
    mark.extend(m.class_inputs.iter().filter_map(|v| match v {
        V::Inst(i) => Some(*i),
        _ => None,
    }));
    while let Some(i) = mark.pop() {
        let iu = i as usize;
        if iu >= n || live[iu] {
            continue;
        }
        live[iu] = true;
        for_each_operand(&m.insts[iu].op, |v| {
            if let V::Inst(d) = v {
                mark.push(d);
            }
        });
    }
    let gone = |i: &u32| cand[*i as usize] && !live[*i as usize];
    for blk in &mut m.blocks {
        blk.phis.retain(|i| !gone(i));
        blk.body.retain(|i| !gone(i));
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, pred};
    use super::*;

    struct Calls {
        narrow: V,
        widen: V,
    }

    fn calls(m: &mut Module) -> Calls {
        let (i32t, f32t) = (m.int(32), m.float());
        let narrow_ty = m.func_ty(i32t, vec![i32t, f32t]);
        m.ptr(narrow_ty);
        let widen_ty = m.func_ty(f32t, vec![i32t, i32t]);
        m.ptr(widen_ty);
        let void = m.void();
        let store_ty = m.func_ty(void, vec![i32t, f32t]);
        m.ptr(store_ty);
        Calls {
            narrow: m.function(NARROW, narrow_ty, Some(Attr::ReadNone), false),
            widen: m.function(WIDEN, widen_ty, Some(Attr::ReadNone), false),
        }
    }

    fn narrow(m: &mut Module, c: &Calls, b: usize, x: V) -> V {
        let code = m.i32(NARROW_OPCODE as u32);
        m.call(b, c.narrow, vec![code, x])
    }

    fn widen(m: &mut Module, c: &Calls, b: usize, x: V) -> V {
        let code = m.i32(WIDEN_OPCODE as u32);
        m.call(b, c.widen, vec![code, x])
    }

    /// A float read from group memory (a distinct value per instruction).
    fn input(m: &mut Module, b: usize, mem: V) -> V {
        let f32t = m.float();
        let bits = m.load(b, mem);
        m.cast(b, Cast::Bitcast, bits, f32t)
    }

    /// Stores a widened half where the interpreter sees it.
    fn sink(m: &mut Module, b: usize, out: V, x: V) {
        let i32t = m.int(32);
        let bits = m.cast(b, Cast::Bitcast, x, i32t);
        m.store(b, out, bits);
    }

    fn pack(m: &mut Module, b: usize, lo: V, hi: V) -> V {
        let sixteen = m.i32(16);
        let high = m.bin(b, Bin::Shl, hi, sixteen);
        m.bin(b, Bin::Or, lo, high)
    }

    /// `p = phi [pack(narrow a, narrow b), L], [pack(narrow c, 0x3c00), R]`, its
    /// halves widened after the merge. `extra`: one more use of `p` as a whole.
    /// `float_use`: the halves feed integer stores instead of `legacyF16ToF32`.
    fn diamond(extra: bool, float_use: bool) -> (Module, V) {
        let mut m = Module::default();
        let c = calls(&mut m);
        let i32t = m.int(32);
        let mem = m.global("mem", i32t, 3);
        let out = m.global("out", i32t, 3);
        let [entry, left, right, join] = std::array::from_fn(|_| m.new_block());
        let flag = m.load(entry, mem);
        let zero = m.i32(0);
        let cond = m.cmp(entry, pred::NE, flag, zero);
        m.terminate(entry, Term::CondBr(cond, left, right));
        let (a, bb) = (input(&mut m, left, mem), input(&mut m, left, mem));
        let (a, bb) = (narrow(&mut m, &c, left, a), narrow(&mut m, &c, left, bb));
        let l = pack(&mut m, left, a, bb);
        m.terminate(left, Term::Br(join));
        let cc = input(&mut m, right, mem);
        let cc = narrow(&mut m, &c, right, cc);
        let one = m.i32(0x3c00);
        let r = pack(&mut m, right, cc, one);
        m.terminate(right, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(l, left), (r, right)]);
        let (mask, sixteen) = (m.i32(0xFFFF), m.i32(16));
        let lo = m.bin(join, Bin::And, p, mask);
        let hi = m.bin(join, Bin::LShr, p, sixteen);
        if float_use {
            m.store(join, out, lo);
            m.store(join, out, hi);
        } else {
            let (w0, w1) = (widen(&mut m, &c, join, lo), widen(&mut m, &c, join, hi));
            sink(&mut m, join, out, w0);
            sink(&mut m, join, out, w1);
        }
        if extra {
            m.store(join, out, p);
        }
        m.terminate(join, Term::Ret);
        (m, p)
    }

    /// The values stored, in order, running the module with group memory
    /// reading `seed`-derived words (a tiny interpreter for these tests).
    fn run(m: &Module, seed: u32) -> Vec<u32> {
        let mut val = vec![0u64; m.insts.len()];
        let mut out = Vec::new();
        let get = |val: &[u64], v: V| -> u64 {
            match v {
                V::Inst(i) => val[i as usize],
                V::Const(c) => match m.consts[c as usize].1 {
                    Const::Int(x) => x as u64 & 0xFFFF_FFFF,
                    Const::Float(x) => u64::from(x),
                    _ => 0,
                },
                _ => 0,
            }
        };
        let (mut b, mut from, mut loads, mut steps) = (0usize, usize::MAX, 0u32, 0);
        loop {
            steps += 1;
            assert!(steps < 1000, "runaway");
            let phis: Vec<(u32, u64)> = m.blocks[b]
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(inc) = &m.insts[p as usize].op else { unreachable!() };
                    let &(v, _) = inc.iter().find(|x| x.1 == from).expect("an incoming edge");
                    (p, get(&val, v))
                })
                .collect();
            for (p, x) in phis {
                val[p as usize] = x;
            }
            for &i in &m.blocks[b].body {
                let r = match &m.insts[i as usize].op {
                    &Op::Bin(op, a, c) => {
                        let (a, c) = (get(&val, a) as u32, get(&val, c) as u32);
                        u64::from(match op {
                            Bin::Add => a.wrapping_add(c),
                            Bin::Sub => a.wrapping_sub(c),
                            Bin::Mul => a.wrapping_mul(c),
                            Bin::And => a & c,
                            Bin::Or => a | c,
                            Bin::Xor => a ^ c,
                            Bin::Shl => a.wrapping_shl(c),
                            Bin::LShr => a.wrapping_shr(c),
                            op => panic!("{op:?}"),
                        })
                    }
                    &Op::Cast(op, x) => {
                        let x = get(&val, x);
                        match op {
                            Cast::Trunc => x & 0xFFFF,
                            _ => x,
                        }
                    }
                    &Op::Cmp(p, a, c) => {
                        let (a, c) = (get(&val, a), get(&val, c));
                        u64::from(match p {
                            pred::NE => a != c,
                            pred::EQ => a == c,
                            pred::IULT => a < c,
                            p => panic!("{p}"),
                        })
                    }
                    &Op::Select(c, t, f) => {
                        if get(&val, c) != 0 { get(&val, t) } else { get(&val, f) }
                    }
                    Op::Load(_) => {
                        loads += 1;
                        u64::from(seed.wrapping_mul(0x9E37_79B9).wrapping_add(loads.wrapping_mul(0x85EB_CA6B)))
                    }
                    &Op::Store(_, x) => {
                        out.push(get(&val, x) as u32);
                        0
                    }
                    Op::Call(f, args) => {
                        let x = get(&val, args[1]) as u32;
                        match m.funcs[*f as usize].name.as_str() {
                            NARROW => u64::from(x.wrapping_mul(0x2545_F491) >> 16),
                            // The widening reads the low half only.
                            WIDEN => u64::from((x & 0xFFFF).wrapping_mul(0x0001_0003) ^ 0x8000_0000),
                            name => panic!("{name}"),
                        }
                    }
                    op => panic!("{op:?}"),
                };
                val[i as usize] = r;
            }
            match m.blocks[b].term {
                Some(Term::Br(t)) => (from, b) = (b, t),
                Some(Term::CondBr(c, t, f)) => (from, b) = (b, if get(&val, c) != 0 { t } else { f }),
                _ => return out,
            }
        }
    }

    /// Every operand of a placed instruction is placed or not an instruction,
    /// and every phi names exactly its block's predecessors.
    fn assert_well_formed(m: &Module) {
        let mut placed = vec![false; m.insts.len()];
        for blk in &m.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                assert!(!placed[i as usize], "%{i} placed twice");
                placed[i as usize] = true;
            }
        }
        for (b, blk) in m.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&m.insts[i as usize].op, |v| {
                    if let V::Inst(d) = v {
                        assert!(placed[d as usize], "%{i} in block {b} reads unplaced %{d}");
                    }
                });
            }
            for &p in &blk.phis {
                let Op::Phi(inc) = &m.insts[p as usize].op else { panic!("%{p} in phis is no phi") };
                let mut froms: Vec<usize> = inc.iter().map(|x| x.1).collect();
                froms.sort_unstable();
                let mut preds: Vec<usize> = (0..m.blocks.len())
                    .filter(|&q| crate::emit::bitcode::successors(m.blocks[q].term).contains(&b))
                    .collect();
                preds.sort_unstable();
                assert_eq!(froms, preds, "phi %{p}");
            }
        }
    }

    fn phis_in(m: &Module, b: usize) -> usize {
        m.blocks[b].phis.len()
    }

    #[test]
    fn splits_an_f16x2_phi_into_lane_phis() {
        let (original, p) = diamond(false, false);
        let (mut m, _) = diamond(false, false);
        assert!(m.split_f16x2_joins());
        assert_well_formed(&m);
        let V::Inst(p) = p else { unreachable!() };
        assert!(!m.blocks[3].phis.contains(&p), "the packed phi is gone");
        assert_eq!(phis_in(&m, 3), 2);
        for &q in &m.blocks[3].phis {
            assert_eq!(m.insts[q as usize].ty, m.ty_i32.unwrap());
        }
        // The packing in both arms is gone; each widening reads a lane phi.
        for arm in [1, 2] {
            assert!(
                !m.blocks[arm].body.iter().any(|&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Or | Bin::Shl, ..))),
                "packing left in block {arm}"
            );
        }
        let widened: Vec<V> = m.blocks[3]
            .body
            .iter()
            .filter_map(|&i| unary_call_arg(&m, i, WIDEN, WIDEN_OPCODE))
            .collect();
        assert_eq!(widened.len(), 2);
        for w in widened {
            let V::Inst(w) = w else { panic!() };
            assert!(m.blocks[3].phis.contains(&w));
        }
        for seed in 0..64 {
            assert_eq!(run(&original, seed), run(&m, seed), "seed {seed}");
        }
        // Nothing more to do.
        assert!(!m.split_f16x2_joins());
    }

    #[test]
    fn leaves_joins_that_are_not_f16x2_or_do_not_die() {
        for (extra, float_use) in [(false, true), (true, false)] {
            let (mut m, _) = diamond(extra, float_use);
            let before: Vec<(Vec<u32>, Vec<u32>)> = m.blocks.iter().map(|b| (b.phis.clone(), b.body.clone())).collect();
            let insts = m.insts.len();
            assert!(!m.split_f16x2_joins(), "extra {extra} float_use {float_use}");
            assert_eq!(m.insts.len(), insts);
            let after: Vec<(Vec<u32>, Vec<u32>)> = m.blocks.iter().map(|b| (b.phis.clone(), b.body.clone())).collect();
            assert_eq!(before, after);
        }
    }

    #[test]
    fn unknown_lanes_block_the_split() {
        // One arm passes a whole loaded word: its high lane is unknown.
        let mut m = Module::default();
        let c = calls(&mut m);
        let i32t = m.int(32);
        let mem = m.global("mem", i32t, 3);
        let out = m.global("out", i32t, 3);
        let [entry, left, join] = std::array::from_fn(|_| m.new_block());
        let word = m.load(entry, mem);
        let zero = m.i32(0);
        let cond = m.cmp(entry, pred::NE, word, zero);
        m.terminate(entry, Term::CondBr(cond, left, join));
        let a = input(&mut m, left, mem);
        let a = narrow(&mut m, &c, left, a);
        let l = pack(&mut m, left, a, a);
        m.terminate(left, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(l, left), (word, entry)]);
        let sixteen = m.i32(16);
        let hi = m.bin(join, Bin::LShr, p, sixteen);
        let w = widen(&mut m, &c, join, hi);
        sink(&mut m, join, out, w);
        m.terminate(join, Term::Ret);
        let insts = m.insts.len();
        assert!(!m.split_f16x2_joins());
        assert_eq!(m.insts.len(), insts);
        assert_eq!(m.blocks[join].phis, [match p { V::Inst(p) => p, _ => unreachable!() }]);
    }

    #[test]
    fn splits_a_loop_carried_pair_and_its_select() {
        // h = phi [pack(narrow a, narrow b), entry], [next, body]; the body
        // swaps the halves (through a select on the trip count) three times.
        let build = || {
            let mut m = Module::default();
            let c = calls(&mut m);
            let i32t = m.int(32);
            let mem = m.global("mem", i32t, 3);
            let out = m.global("out", i32t, 3);
            let [entry, head, body, exit] = std::array::from_fn(|_| m.new_block());
            let (a, b) = (input(&mut m, entry, mem), input(&mut m, entry, mem));
            let (a, b) = (narrow(&mut m, &c, entry, a), narrow(&mut m, &c, entry, b));
            let init = pack(&mut m, entry, a, b);
            m.terminate(entry, Term::Br(head));
            let h = m.phi(head, i32t);
            let i = m.phi(head, i32t);
            let (three, one, zero) = (m.i32(3), m.i32(1), m.i32(0));
            let more = m.cmp(head, pred::IULT, i, three);
            m.terminate(head, Term::CondBr(more, body, exit));
            let (mask, sixteen) = (m.i32(0xFFFF), m.i32(16));
            let lo = m.bin(body, Bin::And, h, mask);
            let hi = m.bin(body, Bin::LShr, h, sixteen);
            let (w0, w1) = (widen(&mut m, &c, body, lo), widen(&mut m, &c, body, hi));
            let (n0, n1) = (narrow(&mut m, &c, body, w1), narrow(&mut m, &c, body, w0));
            let swapped = pack(&mut m, body, n0, n1);
            let odd = m.bin(body, Bin::And, i, one);
            let is_odd = m.cmp(body, pred::NE, odd, zero);
            let next = m.select(body, is_odd, swapped, h);
            let i1 = m.bin(body, Bin::Add, i, one);
            m.terminate(body, Term::Br(head));
            m.set_phi(h, vec![(init, entry), (next, body)]);
            m.set_phi(i, vec![(zero, entry), (i1, body)]);
            let lo = m.bin(exit, Bin::And, h, mask);
            let hi = m.bin(exit, Bin::LShr, h, sixteen);
            let (w0, w1) = (widen(&mut m, &c, exit, lo), widen(&mut m, &c, exit, hi));
            sink(&mut m, exit, out, w0);
            sink(&mut m, exit, out, w1);
            m.terminate(exit, Term::Ret);
            (m, head)
        };
        let (original, head) = build();
        let (mut m, _) = build();
        assert!(with_half_lanes(true, || m.run_half_lanes()));
        assert_well_formed(&m);
        // The counter phi plus two lane phis; no packed select is left.
        assert_eq!(phis_in(&m, head), 3);
        let selects = m.blocks[2].body.iter().filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..))).count();
        assert_eq!(selects, 2);
        for seed in 0..64 {
            assert_eq!(run(&original, seed), run(&m, seed), "seed {seed}");
        }
    }

    #[test]
    fn switch_off_changes_nothing() {
        let (mut m, _) = diamond(false, false);
        let insts = m.insts.len();
        assert!(!with_half_lanes(false, || m.run_half_lanes()));
        assert_eq!(m.insts.len(), insts);
    }

    #[test]
    fn lane_analysis_is_exact() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let mem = m.global("mem", i32t, 3);
        let b = m.new_block();
        let x = m.load(b, mem);
        let is_join = vec![Kind::Other; 64];
        let k = m.i32(0xABCD_1234);
        assert_eq!(lane_of(&m, k, 0, &is_join, LANE_DEPTH), Some(Lane::Bits(0x1234)));
        assert_eq!(lane_of(&m, k, 1, &is_join, LANE_DEPTH), Some(Lane::Bits(0xABCD)));
        let undef = m.undef(i32t);
        assert_eq!(lane_of(&m, undef, 1, &is_join, LANE_DEPTH), Some(Lane::Bits(0)));
        // A loaded word: neither lane is known.
        assert_eq!(lane_of(&m, x, 0, &is_join, LANE_DEPTH), None);
        assert_eq!(lane_of(&m, x, 1, &is_join, LANE_DEPTH), None);
        let mask = m.i32(0xFFFF);
        let low = m.bin(b, Bin::And, x, mask);
        assert_eq!(lane_of(&m, low, 0, &is_join, LANE_DEPTH), Some(Lane::Word(low)));
        assert_eq!(lane_of(&m, low, 1, &is_join, LANE_DEPTH), Some(Lane::Bits(0)));
        // An add that can carry into lane 1 is not split.
        let sum = m.bin(b, Bin::Add, low, low);
        assert_eq!(lane_of(&m, sum, 1, &is_join, LANE_DEPTH), None);
        // A partial mask of a lane is not that lane.
        let part = m.i32(0x00FF_00FF);
        let partial = m.bin(b, Bin::And, x, part);
        assert_eq!(lane_of(&m, partial, 1, &is_join, LANE_DEPTH), None);
    }
}
