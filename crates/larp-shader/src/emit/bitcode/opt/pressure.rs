//! Adapted from larp-more-better v0.6.1 (GPL-3.0-or-later) for Tequila DXIL,
//! with the v0.6.3 (GPL-3.0-or-later) Wave 4 register-cliff budget: the
//! 40-register step of Ada's and Blackwell's 48-warp SM, and the occupancy
//! test that trial hoisting and wide loads share.
#![allow(dead_code)]
use std::collections::BTreeSet;
use std::ops::Range;

use super::*;

// Tequila stores these launch parameters on Shader, outside Module.
#[derive(Default)]
pub(super) struct OptContext {
    pub host_wave: u32,
    pub total_lds_dwords: u32,
    pub threads: Option<[u32; 3]>,
    pub is_compute: bool,
    pub is_mesh: bool,
}

/// Reserve one live-in dword for each register that must be recovered.
/// Only near-cliff windows are eligible. The cap is a
/// scheduling heuristic, never a prediction of the driver allocation.
pub(super) fn cliff_cap(regs: u8, ctx: &OptContext) -> Option<usize> {
    let target = cliff_target(regs)?;
    // Ada already reaches its 48-warp limit at 40. The 32-register
    // scheduling target is headroom only, never an extra resident group.
    if ctx.is_mesh || ctx.total_lds_dwords != 0 || ctx.host_wave != 32 {
        return None;
    }
    let warps = match ctx.threads {
        Some([x, y, z]) => x.checked_mul(y)?.checked_mul(z)?.div_ceil(32),
        None if !ctx.is_compute => 1,
        _ => return None,
    };
    if warps == 0 || warps > 32 {
        return None;
    }
    // A one-warp CTA can hit the block limit before the register limit.
    // Pixel scheduling has no CTA limit and retains its 32-register headroom.
    let resident = |n: u8| {
        let groups = partition_warps(usize::from(n)) / warps as usize;
        if ctx.is_compute { groups.min(24) } else { groups }
    };
    if (ctx.is_compute || target != 32) && resident(target) <= resident(regs) {
        return None;
    }
    Some(32 - usize::from(regs - target))
}

pub(super) fn cliff_target(regs: u8) -> Option<u8> {
    Some(match regs {
        33..=39 => 32,
        // Ada and Blackwell hold all 48 warps of an SM at 40 registers.
        41..=48 => 40,
        49..=56 => 48,
        57..=64 => 56,
        65..=72 => 64,
        73..=80 => 72,
        81..=90 => 80,
        97..=112 => 96,
        129..=152 => 128,
        169..=192 => 168,
        _ => return None,
    })
}

/// Only consume a validated sm_120 measurement on its own architecture.
/// Else the live SSA estimate is a scheduling hint, never a driver GPR count.
pub(super) fn scheduling_regs(peak: usize, blackwell: bool, measured: Option<u8>) -> Option<u8> {
    if blackwell && measured.is_some() {
        return measured;
    }
    u8::try_from(peak.div_ceil(HALF_REG)).ok()
}

impl Module {
    pub(in crate::emit::bitcode) fn cliff_width(&self, id: u32) -> usize {
        weight(self, self.insts[id as usize].ty)
            .div_ceil(HALF_REG)
            .max(1)
    }
}

pub(in crate::emit::bitcode) const HALF_REG: usize = 2;

// Wave 4 (larp-more-better v0.6.3, GPL-3.0-or-later): occupancy on an
// NVIDIA SM, for motions that must not cross a register cliff.

/// Registers of one NVIDIA SM (Ada and Blackwell) and its most resident warps.
const SM_REGISTERS: usize = 65536;
const SM_WARPS: usize = 48;
/// Per-thread registers are allocated in steps of this many.
const REG_STEP: usize = 8;
/// The most registers a thread may own before the compiler spills.
const MOST_REGS: usize = 255;

/// Whole-SM upper bound, before assigning warps to register partitions.
pub(in crate::emit::bitcode) fn resident_warps(regs: usize) -> usize {
    let per_thread = regs.max(1).next_multiple_of(REG_STEP);
    (SM_REGISTERS / (per_thread * 32)).min(SM_WARPS)
}

/// Each of the four schedulers has its own quarter of the register file.
/// A leftover fraction of a warp in one partition cannot help another.
fn partition_warps(regs: usize) -> usize {
    resident_warps(regs) / 4 * 4
}

/// Whether a peak of `after` half registers keeps the occupancy `before`
/// half registers allowed (LMB v0.6.3 `keeps_occupancy`, with Ada's and
/// Blackwell's 48-warp SM: the 40/48/56/64/80-register cliffs) and stays
/// clear of spilling.
pub(in crate::emit::bitcode) fn keeps_occupancy(before: usize, after: usize) -> bool {
    let (before, after) = (before.div_ceil(HALF_REG), after.div_ceil(HALF_REG));
    after <= before || (after <= MOST_REGS && partition_warps(after) >= partition_warps(before))
}

/// Per block: the peak of [`Pressure`] in half registers (`None`: an empty module).
pub(in crate::emit::bitcode) fn block_register_peaks(m: &Module) -> Option<Vec<usize>> {
    Pressure::analyze_with(m, false, false, false).map(|p| p.peaks)
}

pub(in crate::emit::bitcode) fn widening_peaks(m: &Module) -> Option<Vec<usize>> {
    Pressure::analyze_with(m, true, false, false).map(|p| p.peaks)
}

/// The most SSA values live at once, one per value whatever its type
/// (predicates and aggregates included): the scalar estimate the late
/// passes and the offline audits read beside the half-register peak.
pub(in crate::emit::bitcode) fn scalar_peak(m: &Module) -> Option<usize> {
    Pressure::analyze_with(m, false, true, false).map(|p| p.peak)
}

pub(super) const HOT_WINDOW: usize = 24 * HALF_REG;

#[derive(Clone, Copy)]
pub(super) struct Use {
    pub block: usize,
    pub instruction: Option<u32>,
}

/// The numbers of the bits set in a row of them.
fn set_bits(row: &[u64]) -> impl Iterator<Item = usize> + '_ {
    row.iter().enumerate().flat_map(|(w, &bits)| {
        let next = |bits: u64| (bits != 0).then_some(bits);
        std::iter::successors(next(bits), move |&b| next(b & (b - 1)))
            .map(move |b| w * 64 + b.trailing_zeros() as usize)
    })
}

/// Half-register liveness of reachable SSA values. Point k is just before
/// body[k], with a final point for the terminator. PHIs consume their
/// incoming operands at the predecessor terminator, not at the join.
/// `uses`, `live_in` and `spans` are filled by [`Pressure::new`] only.
pub(super) struct Pressure {
    pub tree: Tree,
    pub defs: Vec<usize>,
    pub uses: Vec<Vec<Use>>,
    pub weights: Vec<usize>,
    pub live_in: Vec<BTreeSet<u32>>,
    pub spans: Vec<Vec<(usize, Range<usize>)>>,
    pub points: Vec<Vec<usize>>,
    pub peaks: Vec<usize>,
    pub peak: usize,
}

impl Pressure {
    pub fn new(m: &Module) -> Option<Self> {
        Self::analyze_with(m, false, false, true)
    }

    /// `units`: weigh every value 1 (see [`scalar_peak`]). `places`: note
    /// where each value is read and lives too, not only the counts.
    fn analyze_with(m: &Module, scalarize_loads: bool, units: bool, places: bool) -> Option<Self> {
        if m.blocks.is_empty() {
            return None;
        }
        let tree = m.dominator_tree();
        // Widening precedes DCE. Count the reads themselves, but not
        // abandoned address arithmetic or unused phi inputs on the slow path.
        let live = scalarize_loads.then(|| m.live_insts(&m.effects(), &m.reached(), true));
        let demanded = |i: u32| live.as_ref().is_none_or(|v| v[i as usize]);
        let n = m.blocks.len();
        let mut defs = vec![usize::MAX; m.insts.len()];
        let noted = |on: bool| if on { m.insts.len() } else { 0 };
        let mut uses = vec![Vec::new(); noted(places || scalarize_loads)];
        for &b in &tree.order {
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                defs[i as usize] = b;
            }
        }

        let mut edge = Vec::new();
        let mut local = Vec::new();
        for &b in &tree.order {
            let block = &m.blocks[b];
            let mut note = |v, at: usize, instruction| {
                if let V::Inst(i) = v {
                    // (without `places` only the readers of loads are asked for)
                    if places || scalarize_loads && matches!(m.insts[i as usize].op, Op::Call(..)) {
                        uses[i as usize].push(Use {
                            block: at,
                            instruction,
                        });
                    }
                    if defs[i as usize] != at {
                        local.push((at, i));
                    }
                }
            };
            for &i in &block.body {
                if demanded(i) {
                    for_each_operand(&m.insts[i as usize].op, |v| note(v, b, Some(i)));
                }
            }
            if let Some(Term::CondBr(v, _, _)) = block.term {
                note(v, b, None);
            }
            for &i in &block.phis {
                if demanded(i)
                    && let Op::Phi(incoming) = &m.insts[i as usize].op
                {
                    for &(v, pred) in incoming {
                        if tree.idom[pred] != usize::MAX {
                            note(v, pred, None);
                            if let V::Inst(source) = v {
                                edge.push((pred, source));
                            }
                        }
                    }
                }
            }
        }
        // Only a value read in another block or on an edge can be live where
        // a block begins or ends. Those are numbered, and a block's set of
        // them is a row of bits: a value can live through many blocks, and
        // trials ask for the peaks of a whole module again and again.
        let mut number = vec![usize::MAX; m.insts.len()];
        let mut crossing = Vec::new();
        for &(_, i) in local.iter().chain(&edge) {
            if number[i as usize] == usize::MAX {
                number[i as usize] = crossing.len();
                crossing.push(i);
            }
        }
        let words = crossing.len().div_ceil(64);
        let row = |b: usize| b * words..(b + 1) * words;
        let place = |b: usize, i: u32| {
            let at = number[i as usize];
            (b * words + at / 64, 1u64 << (at % 64))
        };
        let mut live_in = vec![0u64; n * words];
        let mut live_out = vec![0u64; n * words];
        for (b, i) in local {
            let (w, bit) = place(b, i);
            live_in[w] |= bit;
        }
        for (b, i) in edge {
            let (w, bit) = place(b, i);
            live_out[w] |= bit;
        }
        // By block: all but the values it makes itself.
        let mut others = vec![u64::MAX; n * words];
        for &i in &crossing {
            if defs[i as usize] != usize::MAX {
                let (w, bit) = place(defs[i as usize], i);
                others[w] &= !bit;
            }
        }
        loop {
            let mut changed = false;
            for &b in tree.order.iter().rev() {
                let out = &mut live_out[row(b)];
                for &s in successors(m.blocks[b].term).iter() {
                    for (o, &i) in out.iter_mut().zip(&live_in[row(s)]) {
                        *o |= i;
                    }
                }
                for ((i, &o), &other) in live_in[row(b)].iter_mut().zip(&*out).zip(&others[row(b)]) {
                    let now = *i | (o & other);
                    changed |= now != *i;
                    *i = now;
                }
            }
            if !changed {
                break;
            }
        }

        let mut weights: Vec<_> = m
            .insts
            .iter()
            .map(|i| match &m.types[i.ty.0 as usize] {
                TypeDef::Void | TypeDef::Func(..) if units => 0,
                _ if units => 1,
                _ => weight(m, i.ty),
            })
            .collect();
        // DXIL ResRet is four payload fields plus status even for Load1.
        // For local payload-only extracts, charge each demanded scalar from
        // the call through its last use, instead of keeping all five fields
        // live until the last extract and double-counting earlier extracts.
        let mut issued = Vec::new();
        if scalarize_loads {
            issued.resize(m.insts.len(), None);
            for &b in &tree.order {
                for (pos, &id) in m.blocks[b].body.iter().enumerate() {
                    let Op::Call(f, _) = m.insts[id as usize].op else {
                        continue;
                    };
                    let name = m.funcs[f as usize].name.as_str();
                    if !matches!(
                        name,
                        "dx.op.rawBufferLoad.i32"
                            | "dx.op.rawBufferLoad.f32"
                            | "dx.op.cbufferLoadLegacy.i32"
                            | "dx.op.cbufferLoadLegacy.f32"
                    ) {
                        continue;
                    }
                    let readers = &uses[id as usize];
                    if readers.iter().all(|u| u.block == b && u.instruction.is_some_and(|i| {
                        matches!(m.insts[i as usize].op, Op::Extract(V::Inst(src), 0..=3) if src == id)
                    })) {
                        weights[id as usize] = 0;
                        for u in readers {
                            issued[u.instruction.unwrap() as usize] = Some(pos + 1);
                        }
                    }
                }
            }
        }
        let mut spans = vec![Vec::new(); noted(places)];
        let mut peaks = vec![0; n];
        let mut points = vec![Vec::new(); n];
        let mut ends = vec![0; m.insts.len()];
        let mut touched = Vec::new();
        for &b in &tree.order {
            let block = &m.blocks[b];
            let last = block.body.len() + 1;
            let mut delta = vec![0isize; last + 1];
            let mut note = |v, end: usize| {
                if let V::Inst(i) = v {
                    let i = i as usize;
                    if ends[i] == 0 {
                        touched.push(i);
                    }
                    ends[i] = end.max(ends[i]);
                }
            };
            for at in set_bits(&live_out[row(b)]) {
                note(V::Inst(crossing[at]), last);
            }
            if let Some(Term::CondBr(v, _, _)) = block.term {
                note(v, last);
            }
            for (at, &i) in block.body.iter().enumerate() {
                if demanded(i) {
                    for_each_operand(&m.insts[i as usize].op, |v| note(v, at + 1));
                }
            }
            let mut span = |i: usize, start: usize| {
                let end = std::mem::take(&mut ends[i]);
                if start < end {
                    let w = weights[i] as isize;
                    delta[start] += w;
                    delta[end] -= w;
                    if places {
                        spans[i].push((b, start..end));
                    }
                }
            };
            for (at, &i) in block.body.iter().enumerate() {
                let start = if scalarize_loads {
                    issued[i as usize].unwrap_or(at + 1)
                } else {
                    at + 1
                };
                span(i as usize, start);
            }
            for i in touched.drain(..) {
                span(i, 0);
            }
            let mut sum = 0;
            points[b] = delta[..last]
                .iter()
                .map(|d| {
                    sum += d;
                    sum as usize
                })
                .collect();
            peaks[b] = *points[b].iter().max().unwrap();
        }
        let peak = *peaks.iter().max().unwrap();
        let members = |b: usize| set_bits(&live_in[row(b)]).map(|at| crossing[at]).collect();
        let live_in = if places { (0..n).map(members).collect() } else { Vec::new() };
        Some(Self {
            tree,
            defs,
            uses,
            weights,
            live_in,
            spans,
            points,
            peaks,
            peak,
        })
    }
}

pub(super) fn weight(m: &Module, ty: Ty) -> usize {
    match &m.types[ty.0 as usize] {
        TypeDef::Void | TypeDef::Int(1) | TypeDef::Func(..) => 0,
        TypeDef::Int(2..=16) => 1,
        TypeDef::Double | TypeDef::Int(33..) | TypeDef::Ptr(..) => 4,
        TypeDef::Float | TypeDef::Int(..) => HALF_REG,
        TypeDef::Struct(Some(name), _) if name == "dx.types.Handle" => HALF_REG,
        TypeDef::Struct(_, fields) => fields.iter().map(|&t| weight(m, t)).sum(),
        TypeDef::Array(n, element) | TypeDef::Vector(n, element) => {
            *n as usize * weight(m, *element)
        }
    }
}

pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    while b != usize::MAX && idom[b] != usize::MAX {
        if a == b {
            return true;
        }
        if idom[b] == b {
            break;
        }
        b = idom[b];
    }
    false
}

pub(super) fn natural_loops(tree: &Tree) -> Vec<Vec<bool>> {
    let mut loops = Vec::new();
    for &header in &tree.order {
        let mut work: Vec<_> = tree.preds[header]
            .iter()
            .copied()
            .filter(|&b| dominates(&tree.idom, header, b))
            .collect();
        if work.is_empty() {
            continue;
        }
        let mut body = vec![false; tree.preds.len()];
        body[header] = true;
        while let Some(b) = work.pop() {
            if !std::mem::replace(&mut body[b], true) {
                work.extend(&tree.preds[b]);
            }
        }
        loops.push(body);
    }
    loops
}

pub(super) fn post_dominators(m: &Module, tree: &Tree) -> Vec<usize> {
    let exit = m.blocks.len();
    let mut reverse = tree.preds.clone();
    reverse.push(Vec::new());
    for &b in &tree.order {
        if successors(m.blocks[b].term).is_empty() {
            reverse[exit].push(b);
        }
    }
    let mut seen = vec![false; exit + 1];
    let mut order = reverse_postorder(&reverse, exit, &mut seen);
    reverse[exit].extend(tree.order.iter().copied().filter(|&b| !seen[b]));
    if order.len() <= tree.order.len() {
        seen.fill(false);
        order = reverse_postorder(&reverse, exit, &mut seen);
    }
    let mut preds: Vec<Vec<_>> = m
        .blocks
        .iter()
        .map(|b| successors(b.term).iter().copied().collect())
        .collect();
    preds.push(Vec::new());
    for &b in &reverse[exit] {
        preds[b].push(exit);
    }
    immediate_dominators(&order, &preds)
}

fn reverse_postorder(succ: &[Vec<usize>], root: usize, seen: &mut [bool]) -> Vec<usize> {
    let mut stack = vec![(root, 0)];
    let mut order = Vec::new();
    seen[root] = true;
    while let Some((b, next)) = stack.last_mut() {
        if let Some(&s) = succ[*b].get(*next) {
            *next += 1;
            if !std::mem::replace(&mut seen[s], true) {
                stack.push((s, 0));
            }
        } else {
            order.push(*b);
            stack.pop();
        }
    }
    order.reverse();
    order
}

fn immediate_dominators(order: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
    let mut number = vec![usize::MAX; preds.len()];
    for (rank, &b) in order.iter().enumerate() {
        number[b] = rank;
    }
    let mut idom = vec![usize::MAX; preds.len()];
    idom[order[0]] = order[0];
    loop {
        let mut changed = false;
        for &b in &order[1..] {
            let mut predecessors = preds[b].iter().copied().filter(|&p| idom[p] != usize::MAX);
            let mut common = predecessors.next().unwrap();
            for mut other in predecessors {
                while common != other {
                    if number[common] > number[other] {
                        common = idom[common];
                    } else {
                        other = idom[other];
                    }
                }
            }
            changed |= std::mem::replace(&mut idom[b], common) != common;
        }
        if !changed {
            return idom;
        }
    }
}

pub(super) fn binding_space(m: &Module, handle: V) -> Option<u32> {
    let (_, space, class) = m.singleton_binding(handle)?;
    (class == 2).then_some(space as u32)
}

pub(super) fn pure_alu(m: &Module, op: &Op) -> bool {
    match op {
        Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => true,
        Op::Call(f, args) => {
            let f = &m.funcs[*f as usize];
            f.attr == Some(Attr::ReadNone)
                // Derivatives also use dx.op.unary, but depend on their quad.
                && !(f.name.starts_with("dx.op.unary.") && args.first()
                    .and_then(|&op| m.int_k(op)).is_none_or(|(_, k)| (83..=86).contains(&k)))
                && [
                    "unary.",
                    "unaryBits.",
                    "binary.",
                    "tertiary.",
                    "isSpecialFloat.",
                    "dot",
                ]
                .iter()
                .any(|prefix| {
                    f.name
                        .strip_prefix("dx.op.")
                        .is_some_and(|n| n.starts_with(prefix))
                })
        }
        _ => false,
    }
}

#[test]
fn ada_only_budgets_cliffs_that_fit_more_groups() {
    let mut ctx = OptContext {
        host_wave: 32,
        ..OptContext::default()
    };
    for r in [91, 96, 113, 128, 153, 168, 193, 248, 255] {
        assert_eq!(cliff_cap(r, &ctx), None);
    }
    for r in [
        33, 39, 41, 48, 49, 56, 57, 64, 65, 72, 73, 80, 81, 88, 89, 90, 97, 112, 129, 152, 169, 192,
    ] {
        assert!(cliff_cap(r, &ctx).is_some());
    }
    assert_eq!(cliff_cap(48, &ctx), Some(24));
    assert_eq!(cliff_cap(40, &ctx), None);
    ctx.is_compute = true;
    ctx.threads = Some([16, 16, 1]);
    assert_eq!(cliff_cap(169, &ctx), None);
    assert_eq!(cliff_cap(97, &ctx), None);
    assert_eq!(cliff_cap(129, &ctx), Some(31));
    ctx.total_lds_dwords = 1;
    assert_eq!(cliff_cap(129, &ctx), None);
    ctx.total_lds_dwords = 0;
    ctx.host_wave = 64;
    assert_eq!(cliff_cap(129, &ctx), None);
}

#[test]
fn ada_partitions_and_complete_compute_groups_gate_sink_trials() {
    for (regs, warps) in [(40, 48), (48, 40), (56, 36), (64, 32), (72, 28), (80, 24), (96, 20)] {
        assert_eq!(partition_warps(regs), warps);
        assert!(!keeps_occupancy(regs * HALF_REG, regs * HALF_REG + 1));
    }
    // 88 and 96 both fit five warps per scheduler.
    assert!(keeps_occupancy(88 * HALF_REG, 96 * HALF_REG));
    let mut ctx = OptContext { host_wave: 32, is_compute: true, threads: Some([32, 1, 1]), ..Default::default() };
    for regs in [33, 41, 49, 57, 65, 73] {
        assert_eq!(cliff_cap(regs, &ctx), None);
    }
    assert_eq!(cliff_cap(81, &ctx), Some(31));
    ctx.threads = Some([128, 1, 1]);
    for regs in [49, 57, 65, 73, 81] {
        assert_eq!(cliff_cap(regs, &ctx), Some(31));
    }
    ctx.threads = Some([256, 1, 1]);
    for regs in [57, 73] {
        assert_eq!(cliff_cap(regs, &ctx), None);
    }
}

#[test]
fn scheduling_cliffs_respect_architecture_and_group_limits() {
    assert_eq!(scheduling_regs(97, false, Some(134)), Some(49));
    assert_eq!(scheduling_regs(97, true, Some(134)), Some(134));
    assert_eq!(scheduling_regs(512, false, None), None);
    let mut ctx = OptContext {
        host_wave: 32,
        is_compute: true,
        ..Default::default()
    };
    assert_eq!(cliff_cap(65, &ctx), None);
    ctx.threads = Some([256, 1, 1]);
    assert_eq!(cliff_cap(65, &ctx), Some(31));
    ctx.threads = Some([512, 1, 1]);
    assert_eq!(cliff_cap(49, &ctx), None);
    ctx.is_mesh = true;
    assert_eq!(cliff_cap(65, &ctx), None);
}

#[test]
fn weights_are_half_registers_and_handles_are_scalar() {
    let mut m = Module::default();
    let bit = m.int(1);
    let short = m.int(16);
    let word = m.int(32);
    let wide = m.double();
    let lanes = m.vector(3, short);
    let pair = m.array(2, wide);
    let record = m.named_struct("Record", vec![bit, word, lanes, pair]);
    let handle = m.named_struct("dx.types.Handle", vec![wide]);
    assert_eq!(weight(&m, record), HALF_REG + 3 + 8);
    assert_eq!(weight(&m, handle), HALF_REG);
    assert!(Pressure::new(&m).is_none());
}

#[test]
fn phi_uses_end_on_the_corresponding_edge() {
    let mut m = Module::default();
    let [root, left, right, join, dead] = std::array::from_fn(|_| m.new_block());
    let ty = m.int(32);
    let one = m.i32(1);
    let seed = m.bin(root, Bin::Add, one, one);
    let c = m.cmp(root, pred::NE, seed, one);
    m.terminate(root, Term::CondBr(c, left, right));
    let x = m.bin(left, Bin::Add, seed, one);
    let y = m.bin(right, Bin::Sub, one, one);
    m.terminate(left, Term::Br(join));
    m.terminate(right, Term::Br(join));
    let merged = m.phi(join, ty);
    m.set_phi(merged, vec![(x, left), (y, right)]);
    let sink = m.private_global("out", ty);
    m.store(join, sink, merged);
    m.terminate(join, Term::Ret);
    m.terminate(dead, Term::Ret);
    let p = Pressure::new(&m).unwrap();
    let V::Inst(seed) = seed else { unreachable!() };
    let V::Inst(x) = x else { unreachable!() };
    assert_eq!(p.points[root], [0, 2, 2]);
    assert_eq!(p.points[left], [2, 2]);
    assert_eq!(p.points[right], [0, 2]);
    assert_eq!(p.points[join], [2, 0]);
    assert_eq!(p.peak, HALF_REG);
    assert_eq!(p.live_in[left], BTreeSet::from([seed]));
    assert!(p.live_in[right].is_empty() && p.live_in[join].is_empty());
    assert_eq!(p.spans[x as usize], [(left, 1..2)]);
    assert_eq!(p.uses[x as usize][0].block, left);
    assert!(p.uses[x as usize][0].instruction.is_none());
    assert!(p.points[dead].is_empty());
}

#[test]
fn scalar_peak_counts_predicates_the_register_peak_leaves_out() {
    let mut m = Module::default();
    let [root, next] = std::array::from_fn(|_| m.new_block());
    let ty = m.int(32);
    let one = m.i32(1);
    let x = m.bin(root, Bin::Add, one, one);
    let c = m.cmp(root, pred::NE, x, one);
    m.terminate(root, Term::Br(next));
    let picked = m.select(next, c, x, one);
    let sink = m.private_global("out", ty);
    m.store(next, sink, picked);
    m.terminate(next, Term::Ret);
    // `x` and `c` cross into `next`: one register, two values.
    assert_eq!(Pressure::new(&m).unwrap().peak, HALF_REG);
    assert_eq!(scalar_peak(&m), Some(2));
}

/// Of random programs, with loops and joins: a value is live wherever a walk
/// back from one of its reads passes on the way to the block that makes it.
#[test]
fn liveness_is_what_a_walk_back_from_each_read_finds() {
    for seed in 1..=200 {
        let m = super::pr3145_tests::random_program(seed);
        let p = Pressure::new(&m).unwrap();
        let reached = |b: usize| p.tree.idom[b] != usize::MAX;
        // (value, block, point): the last point the read needs it at.
        let mut reads = Vec::new();
        for b in (0..m.blocks.len()).filter(|&b| reached(b)) {
            let block = &m.blocks[b];
            let mut read = |v, b, point| {
                if let V::Inst(i) = v {
                    reads.push((i, b, point));
                }
            };
            for (at, &i) in block.body.iter().enumerate() {
                for_each_operand(&m.insts[i as usize].op, |v| read(v, b, at));
            }
            if let Some(Term::CondBr(v, _, _)) = block.term {
                read(v, b, block.body.len());
            }
            for &i in &block.phis {
                let Op::Phi(incoming) = &m.insts[i as usize].op else { unreachable!() };
                for &(v, from) in incoming.iter().filter(|(_, from)| reached(*from)) {
                    read(v, from, m.blocks[from].body.len());
                }
            }
        }
        let mut live_in = vec![BTreeSet::new(); m.blocks.len()];
        let mut live_out = live_in.clone();
        for &(i, b, _) in &reads {
            let mut work = vec![b];
            while let Some(b) = work.pop() {
                if p.defs[i as usize] != b && live_in[b].insert(i) {
                    for &above in &p.tree.preds[b] {
                        live_out[above].insert(i);
                        work.push(above);
                    }
                }
            }
        }
        assert_eq!(p.live_in, live_in, "seed {seed}");
        let (mut most, mut values) = (0, 0);
        for &b in &p.tree.order {
            let body = &m.blocks[b].body;
            for point in 0..=body.len() {
                let mut live = live_out[b].clone();
                live.extend(reads.iter().filter(|r| r.1 == b && r.2 >= point).map(|r| r.0));
                live.retain(|i| !body[point..].contains(i));
                let sum: usize = live.iter().map(|&i| weight(&m, m.insts[i as usize].ty)).sum();
                assert_eq!(p.points[b][point], sum, "seed {seed}, block {b}, point {point}");
                (most, values) = (most.max(sum), values.max(live.len()));
            }
        }
        assert_eq!(p.peak, most);
        // The counts alone are the same without the places.
        assert_eq!(block_register_peaks(&m), Some(p.peaks));
        assert_eq!(scalar_peak(&m), Some(values));
    }
}
