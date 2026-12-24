//! Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.
//! D2 lifting passes over a DXIL module (`LARP_D2_OPT`, default on; `0`,
//! `off` or `false` turns them off):
//!
//! - [`pass_barrier`] (D2-1): barrier necessity. Fence bits of a memory
//!   class no path writes before the barrier go; a barrier with nothing to
//!   order in the whole program goes; barriers merge when nothing but pure
//!   arithmetic stands between them; a barrier that every path reaches
//!   right after an equal or stronger barrier, with no memory access of its
//!   classes in between, goes.
//! - [`pass_ldsrange`] (D2-2): unsigned range analysis (thread ids, lane
//!   index, guards of dominating branches) that folds integer compares and
//!   `UMin`/`UMax` clamps it proves, such as the bounds checks of LDS
//!   indices.
//! - [`pass_wavesplit`] (D2-3): wave operations on wave-uniform operands
//!   become their operand (`waveReadLaneFirst`, `waveReadLaneAt`,
//!   `waveAnyTrue`, `waveActiveBit` AND/OR, integer `waveActiveOp`
//!   MIN/MAX); ballots fold where the active mask is known; the
//!   Wave64-on-Wave32 cross-half LDS exchange of a group-uniform value is
//!   dropped where nothing else in the program could lean on its barriers.
//!
//! GPL-3.0-or-later adaptation of `emit/bitcode/d2.rs` (D2-1 `BARRIER`, D2-2
//! `LDSRANGE`, D2-3 `WAVESPLIT`) from the larp-more-better v0.6.1 sibling
//! fork, rewritten for Tequila's IR. Adapted from larp-more-better v0.6.3, GPL-3.0-or-later.
//! D2-4 uses the shared uniform analysis and tune table in the all-stage
//! load pass. For barrier and exchange removal we additionally require:
//!
//! - an `undef` is never uniform (a lane may see any value);
//! - a value made in a loop the lanes may leave apart is not uniform where
//!   it is read outside that loop (temporal divergence);
//! - an irreducible CFG, or an analysis that does not settle, makes
//!   everything divergent;
//! - a load from a per-invocation (`private`) global is never a constant.
//!
//! The memory model is stricter than the fork's too: the address space of a
//! pointer comes from its type (a store through a `select` of LDS pointers is
//! an LDS store), an unknown pointer is both LDS and UAV memory, an unknown
//! reading call reads UAV memory, an unknown writing call does everything,
//! and a barrier with a mode that is not a constant of the four DXIL bits is
//! never touched. Path-based fence stripping applies only where no divergent
//! branch precedes the barrier (all threads reach the same barrier). The
//! fork's single-wave `SYNC` -> fence downgrade is not ported: D3D12 does not
//! promise that the lanes of a wave run in lockstep (NVIDIA's independent
//! thread scheduling does not), so a cross-lane LDS hand-off keeps its sync.
//!
//! Every analysis iterates in block order or over sorted containers, and
//! every pass leaves a module it cannot read (a branch to a block that does
//! not exist, an instruction id past the end) unchanged.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use super::opt::{Effect, map_operands, pressure};
use super::reuse::{Cfg, int_bits, is_host_table_handle, u32_max_bound};
use super::uniform_analysis::{Scope, UniformAnalysis};
use super::{Attr, Bin, Cast, Const, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred, successors};
use crate::emit::by_hash::{current_tune, tune_table::D2DeschoistMode};

// `dx.op.barrier` (opcode 80) mode bits.
const BARRIER_SYNC: u32 = 1;
const BARRIER_UAV_GLOBAL: u32 = 2;
const BARRIER_UAV_GROUP: u32 = 4;
const BARRIER_TGSM: u32 = 8;
const BARRIER_UAV: u32 = BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP;
const BARRIER_ALL: u32 = BARRIER_SYNC | BARRIER_UAV | BARRIER_TGSM;

// DXIL opcodes matched together with their names.
const DXOP_COUNTBITS: u64 = 31;
const DXOP_UMAX: u64 = 39;
const DXOP_UMIN: u64 = 40;
const DXOP_IMAD: u64 = 48;
const DXOP_UMAD: u64 = 49;
const DXOP_UBFE: u64 = 52;
const DXOP_CBUFFER_LOAD_LEGACY: u64 = 59;
const DXOP_GET_DIMENSIONS: u64 = 72;
const DXOP_GROUP_ID: u64 = 94;
const DXOP_THREAD_ID_IN_GROUP: u64 = 95;
const DXOP_FLATTENED_TID: u64 = 96;
const DXOP_WAVE_LANE_INDEX: u64 = 111;
const DXOP_WAVE_LANE_COUNT: u64 = 112;
const DXOP_WAVE_ANY_TRUE: u64 = 113;
const DXOP_WAVE_ALL_TRUE: u64 = 114;
const DXOP_WAVE_ACTIVE_BALLOT: u64 = 116;
const DXOP_WAVE_READ_LANE_AT: u64 = 117;
const DXOP_WAVE_READ_LANE_FIRST: u64 = 118;
const DXOP_WAVE_ACTIVE_OP: u64 = 119;
const DXOP_WAVE_ACTIVE_BIT: u64 = 120;
const DXOP_RAW_BUFFER_LOAD: u64 = 139;
const DXOP_ANNOTATE_HANDLE: u64 = 216;
const DXOP_CREATE_HANDLE_BINDING: u64 = 217;
const DXOP_CREATE_HANDLE_HEAP: u64 = 218;

/// Tequila performs descriptor placement during the shared LICM walk, before
/// the compute-only D2 passes. Resolve this for every stage (LMB v0.6.3,
/// GPL-3.0-or-later), independently of the process-wide D2 switch.
pub(super) fn deschoist_mode() -> Option<D2DeschoistMode> {
    current_tune().and_then(|tv| tv.d2_deschoist)
}

/// `LARP_D2_OPT` (default on; `0`, `off` or `false` turns it off).
pub(crate) fn d2_opt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_D2_OPT"))
}

/// What the D2 passes know of the program beyond its instructions. Every
/// field may be left at its default ("unknown"), which only costs
/// opportunities.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct OptContext {
    /// A compute program (thread groups, no outputs).
    pub is_compute: bool,
    /// A mesh or amplification program (thread groups with outputs).
    pub is_mesh: bool,
    /// The thread group the HOST dispatches (after any widening of the
    /// console's group), when known.
    pub threads: Option<[u32; 3]>,
    /// The wave size the emitted DXIL declares (`WaveSize`), which the
    /// driver then runs exactly.
    pub wave_size: Option<u32>,
    /// The host's `WaveLaneCountMin` (0: unknown).
    pub host_wave_min: u32,
    /// The host's `WaveLaneCountMax` (0: unknown).
    pub host_wave_max: u32,
}

impl OptContext {
    fn threads_total(&self) -> u64 {
        self.threads
            .map_or(0, |t| u64::from(t[0]) * u64::from(t[1]) * u64::from(t[2]))
    }

    /// Lanes every wave has at least (D3D12's minimum when unknown).
    fn min_wave(&self) -> u64 {
        u64::from(self.wave_size.unwrap_or(if self.host_wave_min != 0 { self.host_wave_min } else { 4 }))
    }

    /// Lanes no wave passes (D3D12's maximum when unknown).
    fn max_wave(&self) -> u64 {
        u64::from(self.wave_size.unwrap_or(if self.host_wave_max != 0 { self.host_wave_max } else { 128 }))
    }

    /// The wave size, when it is one known number.
    fn exact_wave(&self) -> Option<u32> {
        self.wave_size.or((self.host_wave_min != 0 && self.host_wave_min == self.host_wave_max).then_some(self.host_wave_min))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum HeapIndex {
    Exact(V),
    Masked(V, u32),
    Shifted(V, u32),
}

impl Module {
    /// Separate descriptor sites can recreate the very same slot mask or
    /// byte-to-slot shift. Match only a single operation on an identical
    /// SSA input. Never look through the load producing that input.
    pub(crate) fn heap_index_key(&self, index: V) -> HeapIndex {
        if let Some(Inst { op: Op::Bin(op @ (Bin::And | Bin::LShr), src @ V::Inst(_), k), .. }) = inst_of(self, index)
            && let Some((32, word)) = self.int_k(*k)
            && (matches!(op, Bin::And) || word < 32)
        {
            return if matches!(op, Bin::And) {
                HeapIndex::Masked(*src, word as u32)
            } else {
                HeapIndex::Shifted(*src, word as u32)
            };
        }
        HeapIndex::Exact(index)
    }

    /// A short proof for addresses while the CFG (including phi inputs) is
    /// still under construction. Only follow the integer operations used
    /// for table offsets and shifted buffer addresses. Saturate the *bound*
    /// on overflow, including for left shifts that would discard high bits.
    pub(crate) fn address_max(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        let Some(inst) = inst_of(self, v) else { return u32::MAX };
        if depth == 0 || int_bits(self, inst.ty) != Some(32) {
            return u32::MAX;
        }
        let upper = |x| self.address_max(x, depth - 1);
        match &inst.op {
            Op::Bin(Bin::And, a, b) => upper(*a).min(upper(*b)),
            Op::Bin(Bin::Add, a, b) => upper(*a).saturating_add(upper(*b)),
            Op::Bin(Bin::Mul, a, b) => upper(*a).saturating_mul(upper(*b)),
            Op::Bin(op @ (Bin::LShr | Bin::Shl), a, b) => match self.int_k(*b) {
                Some((32, k)) if k < 32 => match op {
                    Bin::LShr => upper(*a) >> k,
                    _ => upper(*a).saturating_mul(1 << k),
                },
                _ => u32::MAX,
            },
            Op::Select(_, a, b) => upper(*a).max(upper(*b)),
            Op::Call(f, args) if dx_name(self, *f) == "binary.i32" && args.len() == 3 => {
                match call_opcode(self, args) {
                    Some(DXOP_UMIN) => upper(args[1]).min(upper(args[2])),
                    Some(DXOP_UMAX) => upper(args[1]).max(upper(args[2])),
                    _ => u32::MAX,
                }
            }
            _ => u32::MAX,
        }
    }

    /// Two nearby conditional samples can use the same per-lane texture.
    /// The general descriptor hoist only considers uniform indices. Here
    /// keep NonUniformResourceIndex and move only the four readnone ops
    /// for an explicitly heap-bounded index. Never speculate a resource
    /// read, a first-lane operation, or the computation of the source word.
    pub(crate) fn share_texture_handles(&mut self, heap_limit: u32) -> bool {
        if heap_limit == 0 || !self.func_ids.contains_key("dx.op.createHandleFromHeap") {
            return false;
        }
        let cfg = Cfg::new(self);
        if cfg.malformed {
            return false;
        }
        let mut seen = BTreeMap::new();
        let mut pairs = Vec::new();
        for &b in &cfg.order {
            for &i in &self.blocks[b].body {
                let Some((key, chain)) = bounded_texture(self, i, heap_limit) else { continue };
                if !chain.iter().all(|&j| cfg.owner[j as usize] == b) {
                    continue;
                }
                let Some((prev, first)) = seen.remove(&key) else {
                    seen.insert(key, (b, chain));
                    continue;
                };
                let mut parent = prev;
                while !cfg.dominates(parent, b) {
                    parent = cfg.idom[parent];
                }
                // A short span only. Reject a loop back edge or a source
                // that isn't already live at the common dominator.
                let span = &cfg.order[cfg.rank[parent]..=cfg.rank[b]];
                let tail = if parent == prev {
                    self.blocks[prev].body.iter().rev().take_while(|&&j| j != first[0]).count()
                } else {
                    0
                };
                if span.len() > 6 || !cfg.available(key.0, parent)
                    || tail + span.iter().skip(1).map(|&s| self.blocks[s].body.len()).sum::<usize>() > 64
                    || span.iter().any(|s| self.whole_quad.contains(s))
                    || span.iter().any(|&s| cfg.preds[s].iter().any(|&p| cfg.rank[p] >= cfg.rank[s]))
                {
                    continue;
                }
                pairs.push((parent, prev, first, chain));
            }
        }
        !pairs.is_empty() && cfg.reducible(self) && pressure_neutral(self, |m| {
            let mut repl = vec![None; m.insts.len()];
            let mut moved = BTreeSet::new();
            for (parent, prev, first, other) in pairs {
                // Chains with shared intermediates need a different move.
                if first.iter().chain(&other).any(|i| moved.contains(i)) {
                    continue;
                }
                moved.extend(first);
                moved.extend(other);
                if parent != prev {
                    m.blocks[prev].body.retain(|i| !first.contains(i));
                    m.blocks[parent].body.extend(first);
                }
                for (a, b) in first.into_iter().zip(other) {
                    if a != b {
                        repl[b as usize] = Some(V::Inst(a));
                    }
                }
            }
            apply_rewrites(m, &repl, &[]);
        })
    }

    /// Runs [`pass_wavesplit`], [`pass_ldsrange`] and [`pass_barrier`] when
    /// `LARP_D2_OPT` is on. Replaced instructions leave the blocks; their
    /// dead operands are left to dead-code elimination. Run it after the
    /// exchange passes that keep instruction ids (`coalesce_exchanges`,
    /// `ping_pong_exchanges`), which it may delete barriers of.
    #[allow(dead_code)]
    pub(crate) fn run_d2_passes(&mut self, ctx: &OptContext) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        if d2_opt() {
            changed |= pass_wavesplit(self, ctx);
            changed |= pass_ldsrange(self, ctx);
            changed |= pass_barrier(self, ctx);
        }
        // Only here are the final host group dimensions and wave size known.
        if ctx.is_compute && !ctx.is_mesh && ctx.exact_wave() == Some(32) {
            changed |= self.compute_cliff_relief(ctx.threads);
        }
        changed
    }
}

// ---------------------------------------------------------------------------
// D2-4. Adapted from larp-more-better v0.6.3, GPL-3.0-or-later.
// ---------------------------------------------------------------------------

/// Keyed by the source SSA word, mask, unsigned limit and exact annotation.
fn bounded_texture(m: &Module, i: u32, heap_limit: u32) -> Option<((V, V, V, V), [u32; 4])> {
    let call = |v, name: &str, opcode| {
        let Op::Call(f, args) = &inst_of(m, v)?.op else { return None };
        (dx_name(m, *f) == name && m.funcs[*f as usize].attr == Some(Attr::ReadNone)
            && call_opcode(m, args) == Some(opcode)).then_some(args.as_slice())
    };
    let h = V::Inst(i);
    let &[_, V::Inst(create), props] = call(h, "annotateHandle", DXOP_ANNOTATE_HANDLE)? else { return None };
    if !matches!(handle_annotation(m, h)?, (1..=9, _)) {
        return None;
    }
    let &[_, V::Inst(clamp), sampler, nu] = call(V::Inst(create), "createHandleFromHeap", DXOP_CREATE_HANDLE_HEAP)? else { return None };
    if m.int_k(sampler) != Some((1, 0)) || m.int_k(nu) != Some((1, 1)) {
        return None;
    }
    let &[_, V::Inst(and), limit] = call(V::Inst(clamp), "binary.i32", DXOP_UMIN)? else { return None };
    let Op::Bin(Bin::And, src @ V::Inst(_), mask) = inst_of(m, V::Inst(and))?.op else { return None };
    if !matches!(m.int_k(limit), Some((32, k)) if k <= u64::from(heap_limit))
        || !matches!(m.int_k(mask), Some((32, _)))
    {
        return None;
    }
    Some(((src, mask, limit, props), [and, clamp, create, i]))
}

// Recheck the whole batch. A loop live-in estimate alone misses values kept
// live through the preheader and overlapping ranges in nested loops.
fn pressure_neutral(m: &mut Module, apply: impl FnOnce(&mut Module)) -> bool {
    let (Some(before), Some(scalars)) = (pressure::widening_peaks(m), pressure::scalar_peak(m))
    else {
        return false;
    };
    let peak = before.iter().copied().max().unwrap_or(0);
    m.checked_rewrite(|m| {
        apply(m);
        m.ssa_check().is_ok()
            && pressure::widening_peaks(m).is_some_and(|after| {
                after
                    .iter()
                    .enumerate()
                    .all(|(b, &p)| p <= before.get(b).copied().unwrap_or(peak))
            })
            && pressure::scalar_peak(m).is_some_and(|p| p <= scalars)
    })
}

/// Skip the t253 read on the in-heap arm. The select becomes a phi with
/// the same ID. All users, including successors' phis, keep their values.
pub(super) fn guard_in_heap_shifts(m: &mut Module) -> bool {
    if deschoist_mode() == Some(D2DeschoistMode::Off)
        || !m
            .blocks
            .iter()
            .any(|blk| blk.body.iter().any(|&i| m.is_shift_word(i)))
    {
        return false;
    }
    let cfg = Cfg::new(m);
    if cfg.malformed || !cfg.reducible(m) {
        return false;
    }
    let mut uses = vec![0u32; m.insts.len()];
    let mut count = |v| {
        if let V::Inst(i) = v {
            uses[i as usize] += 1;
        }
    };
    for block in &m.blocks {
        for &i in block.phis.iter().chain(&block.body) {
            for_each_operand(&m.insts[i as usize].op, &mut count);
        }
        if let Some(Term::CondBr(c, ..)) = block.term {
            count(c);
        }
    }
    let mut uniform = None;
    let mut plans = Vec::new();
    for &b in &cfg.order {
        if m.whole_quad.contains(&b) {
            continue;
        }
        let local = |i: u32| uses[i as usize] == 1 && cfg.owner[i as usize] == b;
        // Split from the end so earlier selects remain in the original block.
        for &i in m.blocks[b].body.iter().rev() {
            let Op::Select(cond @ V::Inst(_), fast, shift @ V::Inst(top)) = m.insts[i as usize].op
            else {
                continue;
            };
            if !local(top) {
                continue;
            }
            let ext = match m.insts[top as usize].op {
                Op::Cast(Cast::Bitcast, V::Inst(e)) if local(e) => e,
                _ => top,
            };
            let Op::Extract(V::Inst(load), 0) = m.insts[ext as usize].op else {
                continue;
            };
            if !local(load)
                || !m.is_shift_word(load)
                || !uniform
                    .get_or_insert_with(|| UniformAnalysis::new(m, Scope::tables()))
                    .is_wave_at(cond, b)
            {
                continue;
            }
            let mut slow = BTreeSet::from([load, ext, top]);
            let mut work = vec![load];
            while let Some(id) = work.pop() {
                for_each_operand(&m.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && local(u)
                        && matches!(m.insts[u as usize].op, Op::Bin(..) | Op::Cast(..))
                        && slow.insert(u)
                    {
                        work.push(u);
                    }
                });
            }
            plans.push((b, i, cond, fast, shift, slow));
            if plans.len() == 64 {
                break;
            }
        }
        if plans.len() == 64 {
            break;
        }
    }
    !plans.is_empty()
        && pressure_neutral(m, |m| {
            for (b, sel, cond, fast, shift, moved) in plans {
                // A later select may already have sunk an earlier load, so its
                // old position is stale even though the select ID is unchanged.
                let pos = m.blocks[b].body.iter().position(|&i| i == sel).unwrap();
                let slow = m.new_block();
                let join = m.new_block();
                m.blocks[join].body = m.blocks[b].body.split_off(pos + 1);
                m.blocks[b].body.pop();
                m.blocks[slow].body = m.blocks[b]
                    .body
                    .iter()
                    .copied()
                    .filter(|i| moved.contains(i))
                    .collect();
                m.blocks[b].body.retain(|i| !moved.contains(i));
                m.blocks[join].term = m.blocks[b].term.take();
                for &succ in successors(m.blocks[join].term).iter() {
                    for &phi in &m.blocks[succ].phis {
                        if let Op::Phi(incoming) = &mut m.insts[phi as usize].op {
                            for (_, from) in incoming {
                                if *from == b {
                                    *from = join;
                                }
                            }
                        }
                    }
                }
                m.terminate(b, Term::CondBr(cond, join, slow));
                m.terminate(slow, Term::Br(join));
                m.set_phi(V::Inst(sel), vec![(fast, b), (shift, slow)]);
                m.blocks[join].phis.push(sel);
            }
        })
}

// ---------------------------------------------------------------------------
// Structural helpers.
// ---------------------------------------------------------------------------

fn inst_of(m: &Module, v: V) -> Option<&Inst> {
    let V::Inst(i) = v else { return None };
    m.insts.get(i as usize)
}

fn ty_of(m: &Module, v: V) -> Option<Ty> {
    match v {
        V::Inst(i) => m.insts.get(i as usize).map(|inst| inst.ty),
        V::Const(c) => m.consts.get(c as usize).map(|c| c.0),
        V::Global(g) => m.globals.get(g as usize).map(|g| g.ptr),
        V::Func(_) => None,
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// The name of function `f` without `dx.op.`.
fn dx_name(m: &Module, f: u32) -> &str {
    let name = m.funcs.get(f as usize).map_or("", |func| func.name.as_str());
    name.strip_prefix("dx.op.").unwrap_or(name)
}

fn call_opcode(m: &Module, args: &[V]) -> Option<u64> {
    m.int_k(*args.first()?).map(|(_, k)| k)
}

fn is_undef(m: &Module, v: V) -> bool {
    matches!(v, V::Const(c) if matches!(m.consts.get(c as usize), Some((_, Const::Undef))))
}

/// A constant every lane sees the same: not `undef`, nor an aggregate
/// holding one.
fn const_uniform(m: &Module, c: u32, depth: u32) -> bool {
    match m.consts.get(c as usize).map(|c| &c.1) {
        Some(Const::Int(_) | Const::Float(_)) => true,
        Some(Const::Aggregate(fields)) => depth != 0 && fields.iter().all(|&f| const_uniform(m, f, depth - 1)),
        Some(Const::Undef) | None => false,
    }
}

/// The mode of a `dx.op.barrier` with a constant mode of the four DXIL bits.
pub(super) fn barrier_mode(m: &Module, i: u32) -> Option<u32> {
    let Op::Call(f, args) = &m.insts.get(i as usize)?.op else {
        return None;
    };
    if m.funcs.get(*f as usize)?.name != "dx.op.barrier" || args.len() != 2 {
        return None;
    }
    if m.int_k(args[0]) != Some((32, 80)) {
        return None;
    }
    let (32, mode) = m.int_k(args[1])? else { return None };
    (mode != 0 && mode & !u64::from(BARRIER_ALL) == 0).then_some(mode as u32)
}

fn is_barrier_call(m: &Module, f: u32) -> bool {
    m.funcs.get(f as usize).is_some_and(|func| func.name == "dx.op.barrier")
}

fn set_barrier_mode(m: &mut Module, i: u32, mode: u32) {
    let k = m.i32(mode);
    if let Op::Call(_, args) = &mut m.insts[i as usize].op
        && args.len() == 2
    {
        args[1] = k;
    }
}

/// `(kind, components)` of an `annotateHandle`.
fn handle_annotation(m: &Module, h: V) -> Option<(i64, i64)> {
    let Op::Call(f, args) = &inst_of(m, h)?.op else {
        return None;
    };
    if m.funcs.get(*f as usize)?.name != "dx.op.annotateHandle" {
        return None;
    }
    let V::Const(props) = *args.get(2)? else {
        return None;
    };
    let (_, Const::Aggregate(fields)) = m.consts.get(props as usize)? else {
        return None;
    };
    match (&m.consts.get(*fields.first()? as usize)?.1, &m.consts.get(*fields.get(1)? as usize)?.1) {
        (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
        _ => None,
    }
}

/// A UAV, or a handle whose annotation is unknown.
fn is_uav_handle(m: &Module, h: V) -> bool {
    handle_annotation(m, h).is_none_or(|(kind, _)| kind & 0x1000 != 0)
}

pub(super) fn is_raw_srv(m: &Module, h: V) -> bool {
    handle_annotation(m, h) == Some((11, 0))
}

pub(super) fn is_lds_address(m: &Module, ptr: V) -> bool {
    ptr_space(m, ptr) == Some(3)
}

fn is_rov_handle(m: &Module, h: V) -> bool {
    handle_annotation(m, h).is_some_and(|(kind, _)| kind & 0x2000 != 0)
}

fn base_global(m: &Module, mut ptr: V) -> Option<u32> {
    for _ in 0..8 {
        match ptr {
            V::Global(g) => return Some(g),
            V::Inst(_) => match &inst_of(m, ptr)?.op {
                Op::Gep(_, base, _) => ptr = *base,
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

fn ptr_space(m: &Module, ptr: V) -> Option<u32> {
    match m.types.get(ty_of(m, ptr)?.0 as usize)? {
        TypeDef::Ptr(_, space) => Some(*space),
        _ => None,
    }
}

/// The memory a pointer may name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PtrKind {
    /// Group shared memory.
    lds: bool,
    /// Memory another thread may write (not a constant table).
    shared_other: bool,
}

fn ptr_kind(m: &Module, ptr: V) -> PtrKind {
    let space = ptr_space(m, ptr);
    let global = base_global(m, ptr).and_then(|g| m.globals.get(g as usize));
    let lds = space.is_none_or(|s| s == 3) || global.is_some_and(|g| g.space == 3);
    let constant_table = !lds && global.is_some_and(|g| g.init.is_some() && !g.private);
    PtrKind {
        lds,
        shared_other: space != Some(3) && !constant_table,
    }
}

/// A pointer into an LDS array global, provably.
fn is_lds_global(m: &Module, v: V) -> bool {
    matches!(v, V::Global(g) if m.globals.get(g as usize).is_some_and(|g| g.space == 3 && g.init.is_none()))
}

/// A load from a constant table (an initialised, never written global).
fn is_const_table_ptr(m: &Module, ptr: V) -> bool {
    let k = ptr_kind(m, ptr);
    !k.lds && !k.shared_other
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct InstMemEffect {
    lds_read: bool,
    lds_write: bool,
    uav_read: bool,
    uav_write: bool,
    atomic: bool,
    rov: bool,
    other_write: bool,
}

impl InstMemEffect {
    fn everything() -> Self {
        Self {
            lds_read: true,
            lds_write: true,
            uav_read: true,
            uav_write: true,
            atomic: true,
            rov: true,
            other_write: true,
        }
    }

    fn lds(self) -> bool {
        self.lds_read || self.lds_write
    }
}

fn inst_mem_effect(m: &Module, i: u32, effects: &[Effect]) -> InstMemEffect {
    let mut e = InstMemEffect::default();
    let Some(inst) = m.insts.get(i as usize) else {
        return InstMemEffect::everything();
    };
    match &inst.op {
        Op::Load(p) => {
            let k = ptr_kind(m, *p);
            e.lds_read = k.lds;
            e.uav_read = k.shared_other;
        }
        Op::Store(p, _) => {
            let k = ptr_kind(m, *p);
            e.lds_write = k.lds;
            e.uav_write = k.shared_other || !k.lds;
        }
        Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => {
            let k = ptr_kind(m, *p);
            e.atomic = true;
            e.lds_read = k.lds;
            e.lds_write = k.lds;
            e.uav_read = k.shared_other || !k.lds;
            e.uav_write = e.uav_read;
        }
        Op::Call(f, args) => {
            let full = m.funcs.get(*f as usize).map_or("", |func| func.name.as_str());
            let effect = effects.get(*f as usize).copied().unwrap_or(Effect::Writes);
            if full == "dx.op.barrier" {
                return if barrier_mode(m, i).is_some() { e } else { InstMemEffect::everything() };
            }
            if !full.starts_with("dx.op.") {
                // Not a DXIL operation: assume the worst of what it may do.
                return match effect {
                    Effect::Pure | Effect::Lanes => e,
                    Effect::Reads => InstMemEffect {
                        lds_read: true,
                        uav_read: true,
                        ..e
                    },
                    Effect::Writes => InstMemEffect::everything(),
                };
            }
            let name = dx_name(m, *f);
            let rov = args.get(1).is_some_and(|&h| is_rov_handle(m, h));
            if name.starts_with("atomic") {
                e.atomic = true;
                e.uav_read = true;
                e.uav_write = true;
                e.rov = rov;
                return e;
            }
            if name.starts_with("rawBufferStore")
                || name.starts_with("bufferStore")
                || name.starts_with("textureStore")
            {
                e.uav_write = true;
                e.rov = rov;
                return e;
            }
            if name.starts_with("rawBufferLoad")
                || name.starts_with("bufferLoad")
                || name.starts_with("textureLoad")
                || name.starts_with("sample")
                || name.starts_with("textureGather")
            {
                match args.get(1) {
                    Some(&h) => {
                        e.rov = rov;
                        e.uav_read = rov || is_uav_handle(m, h);
                    }
                    None => e.uav_read = true,
                }
                return e;
            }
            if name.starts_with("storeOutput")
                || name.starts_with("emit")
                || name.starts_with("cut")
                || name == "discard"
                || name == "setMeshOutputCounts"
            {
                e.other_write = true;
                return e;
            }
            match effect {
                Effect::Writes => {
                    e.uav_write = true;
                    e.uav_read = true;
                    e.other_write = true;
                }
                Effect::Reads => e.uav_read = true,
                Effect::Pure | Effect::Lanes => {}
            }
        }
        _ => {}
    }
    e
}

/// The earlier, stage-independent cleanup must preserve the same UAV
/// read/atomic hazards as D2. It has no group uniformity information.
pub(super) fn needs_uav_fence(m: &Module, effects: &[Effect]) -> bool {
    m.blocks.iter().flat_map(|b| &b.body).any(|&id| {
        let e = inst_mem_effect(m, id, effects);
        e.uav_read || e.atomic || e.rov
    })
}

#[derive(Default, Debug)]
struct MemSummary {
    has_lds_write: bool,
    has_uav_read: bool,
    has_uav_write: bool,
    has_rovs: bool,
    has_atomics: bool,
    has_other_writes: bool,
}

fn mem_summary(m: &Module, cfg: &Cfg, effects: &[Effect]) -> MemSummary {
    let mut s = MemSummary::default();
    for &b in &cfg.order {
        for &i in &m.blocks[b].body {
            let e = inst_mem_effect(m, i, effects);
            s.has_lds_write |= e.lds_write;
            s.has_uav_read |= e.uav_read;
            s.has_uav_write |= e.uav_write;
            s.has_rovs |= e.rov;
            s.has_atomics |= e.atomic;
            s.has_other_writes |= e.other_write;
        }
    }
    s
}

/// Immediate post-dominators of the reached blocks, with a virtual exit at
/// index `blocks.len()` (also the post-dominator of blocks that never
/// return).
fn post_dominators(m: &Module, cfg: &Cfg) -> Vec<usize> {
    let n = m.blocks.len();
    let vexit = n;
    let mut rsuccs: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    let mut rpreds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for &b in &cfg.order {
        match m.blocks[b].term {
            Some(Term::Ret) | None => {
                rsuccs[vexit].push(b);
                rpreds[b].push(vexit);
            }
            Some(Term::Br(t)) => {
                rsuccs[t].push(b);
                rpreds[b].push(t);
            }
            Some(Term::CondBr(_, t, f)) => {
                rsuccs[t].push(b);
                rpreds[b].push(t);
                if f != t {
                    rsuccs[f].push(b);
                    rpreds[b].push(f);
                }
            }
        }
    }
    let mut seen = vec![false; n + 1];
    let mut post = Vec::new();
    let mut stack = vec![(vexit, 0usize)];
    seen[vexit] = true;
    while let Some(top) = stack.last_mut() {
        let (u, k) = *top;
        top.1 += 1;
        match rsuccs[u].get(k) {
            Some(&v) if !seen[v] => {
                seen[v] = true;
                stack.push((v, 0));
            }
            Some(_) => {}
            None => {
                post.push(u);
                stack.pop();
            }
        }
    }
    post.reverse();
    let mut rpo = vec![usize::MAX; n + 1];
    for (i, &u) in post.iter().enumerate() {
        rpo[u] = i;
    }
    let mut ipdom = vec![usize::MAX; n + 1];
    ipdom[vexit] = vexit;
    let mut changed = true;
    while changed {
        changed = false;
        for &u in &post[1..] {
            let mut new = usize::MAX;
            for &p in &rpreds[u] {
                if ipdom[p] == usize::MAX {
                    continue;
                }
                if new == usize::MAX {
                    new = p;
                    continue;
                }
                let (mut x, mut y) = (p, new);
                while x != y {
                    while rpo[x] > rpo[y] {
                        x = ipdom[x];
                    }
                    while rpo[y] > rpo[x] {
                        y = ipdom[y];
                    }
                }
                new = x;
            }
            if new != usize::MAX && ipdom[u] != new {
                ipdom[u] = new;
                changed = true;
            }
        }
    }
    for d in ipdom.iter_mut().take(n) {
        if *d == usize::MAX {
            *d = vexit;
        }
    }
    ipdom
}

fn resolve(repl: &[Option<V>], mut v: V) -> V {
    for _ in 0..=repl.len() {
        match v {
            V::Inst(i) => match repl.get(i as usize).copied().flatten() {
                Some(r) => v = r,
                None => break,
            },
            _ => break,
        }
    }
    v
}

/// Removes the instructions flagged in `removed` or replaced in `repl`, and
/// rewrites every operand and branch condition.
fn apply_rewrites(m: &mut Module, repl: &[Option<V>], removed: &[bool]) {
    let gone = |i: u32| {
        repl.get(i as usize).is_some_and(Option::is_some) || removed.get(i as usize).copied().unwrap_or(false)
    };
    for blk in &mut m.blocks {
        blk.phis.retain(|&p| !gone(p));
        blk.body.retain(|&i| !gone(i));
        if let Some(Term::CondBr(c, t, f)) = blk.term {
            blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
        }
    }
    let Module { blocks, insts, .. } = m;
    for blk in blocks.iter() {
        for &i in blk.phis.iter().chain(&blk.body) {
            if let Some(inst) = insts.get_mut(i as usize) {
                map_operands(&mut inst.op, |v| resolve(repl, v));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Uniformity.
// ---------------------------------------------------------------------------

/// What [`uniformity`] proved: values the same in every lane of the group
/// (`group`) or of the wave (`wave`) that computes them, and the blocks
/// that only part of them may reach.
struct Uniformity {
    val_group: Vec<bool>,
    val_wave: Vec<bool>,
    /// Inside the region of a divergent branch (before its join).
    block_div_group: Vec<bool>,
    block_div_wave: Vec<bool>,
    /// After a divergent branch at all (lanes may have left for good).
    block_ever_div_group: Vec<bool>,
    block_ever_div_wave: Vec<bool>,
    owner: Vec<usize>,
    loop_body: Vec<Vec<bool>>,
    loops_of: Vec<Vec<usize>>,
    /// Loops the lanes may go round or leave apart.
    loop_div_group: Vec<bool>,
    loop_div_wave: Vec<bool>,
}

impl Uniformity {
    fn make_conservative(&mut self) {
        self.val_group.fill(false);
        self.val_wave.fill(false);
        for div in [
            &mut self.block_div_group,
            &mut self.block_div_wave,
            &mut self.block_ever_div_group,
            &mut self.block_ever_div_wave,
            &mut self.loop_div_group,
            &mut self.loop_div_wave,
        ] {
            div.fill(true);
        }
    }

    /// Whether a value made in block `made` is, read in block `read`, the
    /// value each lane made at the same time: not when `made` is in a loop
    /// the lanes may leave apart and `read` is outside it.
    fn together(&self, made: usize, read: usize, group: bool) -> bool {
        if made == usize::MAX || made >= self.loops_of.len() || read >= self.loops_of.len() {
            return false;
        }
        let div = if group { &self.loop_div_group } else { &self.loop_div_wave };
        made == read || !self.loops_of[made].iter().any(|&l| div[l] && !self.loop_body[l][read])
    }

    fn at(&self, m: &Module, vals: &[bool], v: V, read: usize, group: bool) -> bool {
        match v {
            V::Const(c) => const_uniform(m, c, 8),
            V::Global(_) | V::Func(_) => true,
            V::Inst(i) => {
                vals.get(i as usize).copied().unwrap_or(false)
                    && self.together(self.owner.get(i as usize).copied().unwrap_or(usize::MAX), read, group)
            }
        }
    }

    fn group_at(&self, m: &Module, v: V, read: usize) -> bool {
        self.at(m, &self.val_group, v, read, true)
    }

    fn wave_at(&self, m: &Module, v: V, read: usize) -> bool {
        self.at(m, &self.val_wave, v, read, false)
    }
}

/// Marks the blocks after the branch of `d` until `stop` (its join) as
/// divergent, and every block reachable after it as ever divergent.
fn mark_region(m: &Module, div: &mut [bool], ever: &mut [bool], d: usize, stop: usize) {
    let n = m.blocks.len();
    let mut seen = vec![false; n];
    let mut stack: Vec<usize> = successors(m.blocks[d].term).to_vec();
    while let Some(u) = stack.pop() {
        if u == stop || u >= n || seen[u] {
            continue;
        }
        seen[u] = true;
        div[u] = true;
        stack.extend(successors(m.blocks[u].term).iter().copied());
    }
    let mut stack: Vec<usize> = successors(m.blocks[d].term).to_vec();
    while let Some(u) = stack.pop() {
        if u >= n || ever[u] {
            continue;
        }
        ever[u] = true;
        stack.extend(successors(m.blocks[u].term).iter().copied());
    }
}

fn uniformity(m: &Module, cfg: &Cfg, ctx: &OptContext) -> Uniformity {
    let nb = m.blocks.len();
    let ni = m.insts.len();
    let loops = cfg.loops();
    let mut loops_of = vec![Vec::new(); nb];
    for (l, lp) in loops.iter().enumerate() {
        for (b, &inside) in lp.body.iter().enumerate() {
            if inside {
                loops_of[b].push(l);
            }
        }
    }
    let mut u = Uniformity {
        val_group: vec![false; ni],
        val_wave: vec![false; ni],
        block_div_group: vec![false; nb],
        block_div_wave: vec![false; nb],
        block_ever_div_group: vec![false; nb],
        block_ever_div_wave: vec![false; nb],
        owner: cfg.owner.clone(),
        loop_body: loops.iter().map(|l| l.body.clone()).collect(),
        loops_of,
        loop_div_group: vec![false; loops.len()],
        loop_div_wave: vec![false; loops.len()],
    };
    if cfg.malformed || nb == 0 || !cfg.reducible(m) {
        u.make_conservative();
        return u;
    }
    let ipdom = post_dominators(m, cfg);
    let total = ctx.threads_total();
    let single_wave_group = ctx.is_compute && total > 0 && total <= ctx.min_wave();

    let mut settled = false;
    for _ in 0..8 {
        let mut next_g = vec![false; ni];
        let mut next_w = vec![false; ni];
        // Values, in reverse postorder (a few rounds for loops).
        for _ in 0..4 {
            let mut val_changed = false;
            for &b in &cfg.order {
                for &p in &m.blocks[b].phis {
                    let Op::Phi(inc) = &m.insts[p as usize].op else {
                        continue;
                    };
                    let g0 = !inc.is_empty()
                        && !u.block_div_group[b]
                        && inc.iter().all(|&(v, from)| {
                            from < nb && !u.block_div_group[from] && u.at(m, &next_g, v, from, true)
                        });
                    let w0 = g0
                        || (!inc.is_empty()
                            && !u.block_div_wave[b]
                            && inc.iter().all(|&(v, from)| {
                                from < nb && !u.block_div_wave[from] && u.at(m, &next_w, v, from, false)
                            }));
                    let g = g0 || (single_wave_group && w0);
                    let p = p as usize;
                    if next_g[p] != g || next_w[p] != w0 {
                        next_g[p] = g;
                        next_w[p] = w0;
                        val_changed = true;
                    }
                }
                for &i in &m.blocks[b].body {
                    let (g, w) = inst_uniformity(
                        m,
                        i,
                        |v| u.at(m, &next_g, v, b, true),
                        |v| u.at(m, &next_w, v, b, false),
                        single_wave_group,
                    );
                    let i = i as usize;
                    if next_g[i] != g || next_w[i] != w {
                        next_g[i] = g;
                        next_w[i] = w;
                        val_changed = true;
                    }
                }
            }
            if !val_changed {
                break;
            }
        }

        // Blocks under a divergent branch.
        let mut div_g = vec![false; nb];
        let mut div_w = vec![false; nb];
        let mut ever_g = vec![false; nb];
        let mut ever_w = vec![false; nb];
        for &d in &cfg.order {
            let Some(Term::CondBr(c, t, f)) = m.blocks[d].term else {
                continue;
            };
            if t == f {
                continue;
            }
            let stop = ipdom[d];
            if !u.at(m, &next_g, c, d, true) {
                mark_region(m, &mut div_g, &mut ever_g, d, stop);
            }
            if !u.at(m, &next_w, c, d, false) {
                mark_region(m, &mut div_w, &mut ever_w, d, stop);
            }
        }
        // A loop with a divergent exit or latch is divergent as a whole.
        let mut loop_g = vec![false; loops.len()];
        let mut loop_w = vec![false; loops.len()];
        for (l, lp) in loops.iter().enumerate() {
            for b in (0..nb).filter(|&b| lp.body[b]) {
                let Some(Term::CondBr(c, t, f)) = m.blocks[b].term else {
                    continue;
                };
                let exits_or_latches = t >= nb
                    || f >= nb
                    || !lp.body[t]
                    || !lp.body[f]
                    || lp.latches.contains(&b);
                if exits_or_latches {
                    loop_g[l] |= !u.at(m, &next_g, c, b, true) || div_g[b];
                    loop_w[l] |= !u.at(m, &next_w, c, b, false) || div_w[b];
                }
            }
            for (div, ever, flag) in [(&mut div_g, &mut ever_g, loop_g[l]), (&mut div_w, &mut ever_w, loop_w[l])] {
                if flag {
                    for b in (0..nb).filter(|&b| lp.body[b]) {
                        div[b] = true;
                        ever[b] = true;
                    }
                }
            }
        }

        let same = div_g == u.block_div_group
            && div_w == u.block_div_wave
            && next_g == u.val_group
            && next_w == u.val_wave
            && loop_g == u.loop_div_group
            && loop_w == u.loop_div_wave;
        u.val_group = next_g;
        u.val_wave = next_w;
        u.block_div_group = div_g;
        u.block_div_wave = div_w;
        u.block_ever_div_group = ever_g;
        u.block_ever_div_wave = ever_w;
        u.loop_div_group = loop_g;
        u.loop_div_wave = loop_w;
        if same {
            settled = true;
            break;
        }
    }
    if !settled {
        u.make_conservative();
    }
    u
}

/// `(group, wave)` uniformity of body instruction `i` from that of its
/// operands.
fn inst_uniformity(
    m: &Module,
    i: u32,
    is_g: impl Fn(V) -> bool,
    is_w: impl Fn(V) -> bool,
    single_wave_group: bool,
) -> (bool, bool) {
    let all = |op: &Op, is: &dyn Fn(V) -> bool| {
        let mut ok = true;
        for_each_operand(op, |v| ok &= is(v));
        ok
    };
    let op = &m.insts[i as usize].op;
    let (ug, uw) = match op {
        Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => {
            (all(op, &is_g), all(op, &is_w))
        }
        Op::Load(p) if is_const_table_ptr(m, *p) => (is_g(*p), is_w(*p)),
        Op::Call(f, args) => {
            let name = dx_name(m, *f);
            let opcode = call_opcode(m, args);
            let read_none = m.funcs.get(*f as usize).is_some_and(|func| func.attr == Some(Attr::ReadNone));
            let element_ok = |is: &dyn Fn(V) -> bool| args.get(3).is_none_or(|&e| is_undef(m, e) || is(e));
            if (name.starts_with("groupId") && opcode == Some(DXOP_GROUP_ID))
                || (name == "waveGetLaneCount" && opcode == Some(DXOP_WAVE_LANE_COUNT))
            {
                (true, true)
            } else if (name.starts_with("cbufferLoadLegacy")
                && args.len() == 3
                && opcode == Some(DXOP_CBUFFER_LOAD_LEGACY))
                || (name == "getDimensions" && opcode == Some(DXOP_GET_DIMENSIONS))
                || (name == "createHandleFromBinding" && opcode == Some(DXOP_CREATE_HANDLE_BINDING))
                || (name == "createHandleFromHeap" && opcode == Some(DXOP_CREATE_HANDLE_HEAP))
                || (name == "annotateHandle" && opcode == Some(DXOP_ANNOTATE_HANDLE))
                || ((name.starts_with("unary")
                    || name.starts_with("binary")
                    || name.starts_with("tertiary")
                    || name.starts_with("quaternary")
                    || name.starts_with("legacyF")
                    || name.starts_with("dot")
                    || name == "makeDouble.f64"
                    || name == "splitDouble.f64"
                    || name.starts_with("isSpecialFloat"))
                    && read_none)
            {
                (all(op, &is_g), all(op, &is_w))
            } else if name.starts_with("rawBufferLoad")
                && args.len() >= 3
                && opcode == Some(DXOP_RAW_BUFFER_LOAD)
                && !is_uav_handle(m, args[1])
            {
                // A read-only view at a uniform address reads one value in
                // one wave instruction; only the host's tables stay the same
                // for the whole group.
                let g_ok = is_host_table_handle(m, args[1]) && is_g(args[1]) && is_g(args[2]) && element_ok(&is_g);
                let w_ok = is_w(args[1]) && is_w(args[2]) && element_ok(&is_w);
                (g_ok, w_ok)
            } else if (name.starts_with("waveReadLaneFirst")
                && args.len() == 2
                && opcode == Some(DXOP_WAVE_READ_LANE_FIRST))
                || (name == "waveActiveBallot" && opcode == Some(DXOP_WAVE_ACTIVE_BALLOT))
                || (name == "waveAnyTrue" && opcode == Some(DXOP_WAVE_ANY_TRUE))
                || (name == "waveAllTrue" && opcode == Some(DXOP_WAVE_ALL_TRUE))
                || (name.starts_with("waveActiveOp") && opcode == Some(DXOP_WAVE_ACTIVE_OP))
                || (name.starts_with("waveActiveBit") && opcode == Some(DXOP_WAVE_ACTIVE_BIT))
            {
                // The same in the active lanes of a wave, not across waves.
                (false, true)
            } else if name.starts_with("waveReadLaneAt") && args.len() == 3 && opcode == Some(DXOP_WAVE_READ_LANE_AT) {
                (false, is_w(args[2]))
            } else {
                (false, false)
            }
        }
        _ => (false, false),
    };
    (ug || (single_wave_group && uw), uw || ug)
}

// ---------------------------------------------------------------------------
// D2-1: barriers.
// ---------------------------------------------------------------------------

/// Removes or narrows group barriers that order nothing (see the module
/// documentation). Never touches a barrier when a cross-lane write -> read
/// or read -> write of its memory class may be reached across it.
pub(crate) fn pass_barrier(m: &mut Module, ctx: &OptContext) -> bool {
    if (!ctx.is_compute && !ctx.is_mesh) || m.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::new(m);
    if cfg.malformed
        || !cfg
            .order
            .iter()
            .any(|&b| m.blocks[b].body.iter().any(|&i| barrier_mode(m, i).is_some()))
    {
        return false;
    }
    let effects = m.effects();
    let summary = mem_summary(m, &cfg, &effects);
    let unif = uniformity(m, &cfg, ctx);
    let nb = m.blocks.len();
    let mut removed = vec![false; m.insts.len()];
    let mut changed = false;

    // Whether a UAV (or atomic/ROV) or LDS write can run on some path from
    // the entry before each block. Back edges carry a loop's writes to its
    // header, so a barrier in a loop that writes keeps its fence.
    let mut uav_in = vec![false; nb];
    let mut uav_out = vec![false; nb];
    let mut lds_in = vec![false; nb];
    let mut lds_out = vec![false; nb];
    // The transfer only generates bits. Summarize each block once even
    // when nested back edges take multiple sweeps to reach a fixed point.
    let mut writes = vec![(false, false); nb];
    for &b in &cfg.order {
        for &i in &m.blocks[b].body {
            let e = inst_mem_effect(m, i, &effects);
            writes[b].0 |= e.uav_write || e.atomic || e.rov;
            writes[b].1 |= e.lds_write;
        }
    }
    let mut settled = false;
    for _ in 0..2 * nb + 2 {
        let mut df_changed = false;
        for &b in &cfg.order {
            let new_uav_in = cfg.preds[b].iter().any(|&p| uav_out[p]);
            let new_lds_in = cfg.preds[b].iter().any(|&p| lds_out[p]);
            let cur_uav = new_uav_in || writes[b].0;
            let cur_lds = new_lds_in || writes[b].1;
            if (new_uav_in, cur_uav, new_lds_in, cur_lds) != (uav_in[b], uav_out[b], lds_in[b], lds_out[b]) {
                uav_in[b] = new_uav_in;
                uav_out[b] = cur_uav;
                lds_in[b] = new_lds_in;
                lds_out[b] = cur_lds;
                df_changed = true;
            }
        }
        if !df_changed {
            settled = true;
            break;
        }
    }
    if !settled {
        uav_in.fill(true);
        lds_in.fill(true);
    }

    // Step 1: fence bits by memory class, and barriers with nothing to order.
    for &b in &cfg.order {
        let body = m.blocks[b].body.clone();
        let (mut cur_uav, mut cur_lds) = (uav_in[b], lds_in[b]);
        // Every thread reaches this very barrier (no divergent branch
        // before it), so the paths to it are the paths of all threads.
        let together = !unif.block_ever_div_group[b];
        for i in body {
            let Some(orig) = barrier_mode(m, i) else {
                let e = inst_mem_effect(m, i, &effects);
                cur_uav |= e.uav_write || e.atomic || e.rov;
                cur_lds |= e.lds_write;
                continue;
            };
            let mut mode = orig;
            if !summary.has_lds_write || (!cur_lds && together) {
                mode &= !BARRIER_TGSM;
            }
            if (!summary.has_uav_write || (!cur_uav && together))
                && !summary.has_uav_read
                && !summary.has_rovs
                && !summary.has_atomics
            {
                mode &= !BARRIER_UAV;
            }
            // No thread can see another's data at all.
            if ctx.is_compute
                && !summary.has_lds_write
                && !summary.has_uav_write
                && !summary.has_rovs
                && !summary.has_atomics
                && !summary.has_other_writes
                && !unif.block_div_group[b]
            {
                mode &= !BARRIER_SYNC;
            }
            // DXIL rejects a sync without a fence: keep what the barrier was.
            if mode == BARRIER_SYNC {
                mode = orig;
            }
            if mode == 0 {
                removed[i as usize] = true;
                changed = true;
            } else if mode != orig {
                set_barrier_mode(m, i, mode);
                changed = true;
            }
        }
    }

    // Step 2: barriers with only pure arithmetic between them merge into
    // the first. As in v0.6.3 D2-5, a memory-only fence can also pass
    // operations that touch neither fenced class. Never move a sync that way.
    for &b in &cfg.order {
        let body = m.blocks[b].body.clone();
        let mut prev: Option<(u32, u32)> = None;
        let mut dirty = 0;
        for i in body {
            if removed[i as usize] {
                continue;
            }
            if let Some(mode) = barrier_mode(m, i) {
                if let Some((prev_i, prev_mode)) = prev
                    && (prev_mode | mode) & dirty == 0
                {
                    let combined = prev_mode | mode;
                    if combined != prev_mode {
                        set_barrier_mode(m, prev_i, combined);
                    }
                    removed[i as usize] = true;
                    prev = Some((prev_i, combined));
                    changed = true;
                } else {
                    prev = Some((i, mode));
                    dirty = 0;
                }
                continue;
            }
            let pure = match &m.insts[i as usize].op {
                Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
                Op::Load(p) => is_const_table_ptr(m, *p),
                Op::Call(f, _) => effects.get(*f as usize) == Some(&Effect::Pure) && !is_barrier_call(m, *f),
                _ => false,
            };
            if !pure && prev.is_some() {
                let e = inst_mem_effect(m, i, &effects);
                if e.atomic || e.rov || e.other_write {
                    prev = None;
                } else {
                    dirty |= BARRIER_SYNC;
                    if e.lds_read || e.lds_write {
                        dirty |= BARRIER_TGSM;
                    }
                    if e.uav_read || e.uav_write {
                        dirty |= BARRIER_UAV;
                    }
                }
            }
        }
    }

    // Step 3: the barrier bits every path has met since its last access of
    // their memory. A barrier whose bits all hold already orders nothing new.
    // Back edges kill what a loop body accesses.
    let step = |avail: u32, i: u32, removed: &[bool]| -> u32 {
        if removed[i as usize] {
            return avail;
        }
        if let Some(mode) = barrier_mode(m, i) {
            return avail | mode;
        }
        let e = inst_mem_effect(m, i, &effects);
        if e.atomic || e.rov || e.other_write {
            return 0;
        }
        let mut next = avail;
        if e.lds_read || e.lds_write {
            next &= !(BARRIER_SYNC | BARRIER_TGSM);
        }
        if e.uav_read || e.uav_write {
            next &= !(BARRIER_SYNC | BARRIER_UAV);
        }
        // Anything else that is not plain arithmetic (an unknown barrier).
        if let Op::Call(f, _) = &m.insts[i as usize].op
            && is_barrier_call(m, *f)
        {
            return 0;
        }
        next
    };
    let mut avail_in = vec![0u32; nb];
    let mut avail_out = vec![BARRIER_ALL; nb];
    avail_out[0] = 0;
    let mut settled = false;
    for _ in 0..4 * nb + 4 {
        let mut df_changed = false;
        for &b in &cfg.order {
            let new_in = if b == 0 || cfg.preds[b].is_empty() {
                0
            } else {
                cfg.preds[b].iter().fold(BARRIER_ALL, |acc, &p| acc & avail_out[p])
            };
            let mut cur = new_in;
            for &i in &m.blocks[b].body {
                cur = step(cur, i, &removed);
            }
            if new_in != avail_in[b] || cur != avail_out[b] {
                avail_in[b] = new_in;
                avail_out[b] = cur;
                df_changed = true;
            }
        }
        if !df_changed {
            settled = true;
            break;
        }
    }
    if settled {
        let mut drop = Vec::new();
        for &b in &cfg.order {
            if unif.block_div_group[b] {
                continue;
            }
            // Wave 11D: before the entry's first access no thread has touched
            // any memory, so every bit holds there: a guest's leading
            // `s_barrier` orders nothing. (A later barrier that only that one
            // stands before had no access before it either.)
            let mut cur = if b == 0 && cfg.preds[0].is_empty() { BARRIER_ALL } else { avail_in[b] };
            for &i in &m.blocks[b].body {
                if removed[i as usize] {
                    continue;
                }
                if let Some(mode) = barrier_mode(m, i) {
                    if mode & !cur == 0 {
                        drop.push(i);
                        continue;
                    }
                    cur |= mode;
                } else {
                    cur = step(cur, i, &removed);
                }
            }
        }
        for i in drop {
            removed[i as usize] = true;
            changed = true;
        }
    }

    if changed {
        let repl = vec![None; m.insts.len()];
        apply_rewrites(m, &repl, &removed);
    }
    changed
}

// ---------------------------------------------------------------------------
// D2-2: unsigned ranges.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct URange {
    bits: u32,
    lo: u64,
    hi: u64,
    known_zeros: u64,
    known_ones: u64,
}

impl URange {
    fn full(bits: u32) -> Self {
        Self {
            bits,
            lo: 0,
            hi: mask(bits),
            known_zeros: 0,
            known_ones: 0,
        }
    }

    fn constant(bits: u32, k: u64) -> Self {
        let m = mask(bits);
        let k = k & m;
        Self {
            bits,
            lo: k,
            hi: k,
            known_zeros: m & !k,
            known_ones: k,
        }
    }

    fn interval(bits: u32, lo: u64, hi: u64) -> Self {
        let m = mask(bits);
        let lo = lo.min(m);
        let hi = hi.min(m).max(lo);
        Self {
            bits,
            lo,
            hi,
            known_zeros: known_zeros_from_hi(bits, hi),
            known_ones: if lo == hi { lo } else { 0 },
        }
    }

    fn union(self, other: Self) -> Self {
        let hi = self.hi.max(other.hi);
        Self {
            bits: self.bits,
            lo: self.lo.min(other.lo),
            hi,
            known_zeros: (self.known_zeros & other.known_zeros) | known_zeros_from_hi(self.bits, hi),
            known_ones: self.known_ones & other.known_ones,
        }
    }

    fn intersect(self, other: Self) -> Option<Self> {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        if lo > hi {
            return None;
        }
        let m = mask(self.bits);
        Some(Self {
            bits: self.bits,
            lo,
            hi,
            known_zeros: (self.known_zeros | other.known_zeros | known_zeros_from_hi(self.bits, hi)) & m,
            known_ones: (self.known_ones | other.known_ones) & m,
        })
    }
}

/// The high bits a value no greater than `hi` has clear.
fn known_zeros_from_hi(bits: u32, hi: u64) -> u64 {
    let m = mask(bits);
    if hi == 0 {
        return m;
    }
    m & !(u64::MAX >> hi.leading_zeros())
}

fn invert_ucmp(p: u8) -> u8 {
    match p {
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        _ => p,
    }
}

fn swap_ucmp(p: u8) -> u8 {
    match p {
        pred::IUGT => pred::IULT,
        pred::IULT => pred::IUGT,
        pred::IUGE => pred::IULE,
        pred::IULE => pred::IUGE,
        _ => p,
    }
}

fn eval_ucmp_range(p: u8, a: URange, b: URange) -> Option<bool> {
    let decide = |yes: bool, no: bool| if yes { Some(true) } else if no { Some(false) } else { None };
    match p {
        pred::IULT => decide(a.hi < b.lo, a.lo >= b.hi),
        pred::IULE => decide(a.hi <= b.lo, a.lo > b.hi),
        pred::IUGT => decide(a.lo > b.hi, a.hi <= b.lo),
        pred::IUGE => decide(a.lo >= b.hi, a.hi < b.lo),
        pred::EQ => decide(
            a.lo == a.hi && b.lo == b.hi && a.lo == b.lo,
            a.hi < b.lo || b.hi < a.lo,
        ),
        pred::NE => eval_ucmp_range(pred::EQ, a, b).map(|e| !e),
        _ => None,
    }
}

fn range_of(m: &Module, v: V, ranges: &BTreeMap<V, URange>) -> Option<URange> {
    if let Some((bits, k)) = m.int_k(v) {
        return Some(URange::constant(bits, k));
    }
    ranges.get(&v).copied()
}

/// Narrows the ranges of the values a branch condition tests, for the
/// blocks only the edge where it is `holds` reaches.
fn refine_from_cond(
    m: &Module,
    cond: V,
    holds: bool,
    ranges: &mut BTreeMap<V, URange>,
    undo: &mut Vec<(V, Option<URange>)>,
    depth: u32,
) {
    if depth == 0 {
        return;
    }
    let Some(inst) = inst_of(m, cond) else { return };
    match inst.op {
        Op::Bin(Bin::And, a, b) if holds => {
            refine_from_cond(m, a, true, ranges, undo, depth - 1);
            refine_from_cond(m, b, true, ranges, undo, depth - 1);
        }
        Op::Bin(Bin::Or, a, b) if !holds => {
            refine_from_cond(m, a, false, ranges, undo, depth - 1);
            refine_from_cond(m, b, false, ranges, undo, depth - 1);
        }
        Op::Cmp(p, a, b) if (pred::EQ..=pred::IULE).contains(&p) => {
            let p = if holds { p } else { invert_ucmp(p) };
            let (var, bits, k, p) = match (m.int_k(a), m.int_k(b)) {
                (None, Some((bits, k))) => (a, bits, k, p),
                (Some((bits, k)), None) => (b, bits, k, swap_ucmp(p)),
                _ => return,
            };
            if !matches!(var, V::Inst(_)) {
                return;
            }
            let cur = range_of(m, var, ranges).unwrap_or_else(|| URange::full(bits));
            let refined = match p {
                pred::IULT if k > 0 => cur.intersect(URange::interval(bits, 0, k - 1)),
                pred::IULE => cur.intersect(URange::interval(bits, 0, k)),
                pred::IUGE => cur.intersect(URange::interval(bits, k, mask(bits))),
                pred::IUGT if k < mask(bits) => cur.intersect(URange::interval(bits, k + 1, mask(bits))),
                pred::EQ => cur.intersect(URange::constant(bits, k)),
                _ => None,
            };
            if let Some(nr) = refined
                && nr != cur
            {
                let prev = ranges.insert(var, nr);
                undo.push((var, prev));
            }
        }
        _ => {}
    }
}

fn compute_inst_range(
    m: &Module,
    i: u32,
    bits: u32,
    repl: &[Option<V>],
    ranges: &BTreeMap<V, URange>,
    ctx: &OptContext,
) -> URange {
    let full = URange::full(bits);
    let get = |v: V| -> URange {
        let v = resolve(repl, v);
        range_of(m, v, ranges).unwrap_or_else(|| {
            URange::full(ty_of(m, v).and_then(|t| int_bits(m, t)).unwrap_or(bits))
        })
    };
    let mk = mask(bits);
    match &m.insts[i as usize].op {
        Op::Bin(op, a, b) => {
            let (ra, rb) = (get(*a), get(*b));
            match op {
                Bin::Add if u128::from(ra.hi) + u128::from(rb.hi) <= u128::from(mk) => {
                    URange::interval(bits, ra.lo + rb.lo, ra.hi + rb.hi)
                }
                Bin::Sub if ra.lo >= rb.hi => URange::interval(bits, ra.lo - rb.hi, ra.hi - rb.lo),
                Bin::Mul if u128::from(ra.hi) * u128::from(rb.hi) <= u128::from(mk) => {
                    URange::interval(bits, ra.lo * rb.lo, ra.hi * rb.hi)
                }
                Bin::And => {
                    let kz = (ra.known_zeros | rb.known_zeros) & mk;
                    let ko = ra.known_ones & rb.known_ones & mk;
                    let hi = ra.hi.min(rb.hi).min(mk & !kz);
                    URange {
                        bits,
                        lo: ko.min(hi),
                        hi,
                        known_zeros: kz | known_zeros_from_hi(bits, hi),
                        known_ones: ko,
                    }
                }
                Bin::Xor => {
                    // Swizzled LDS indices: equal bits cancel, opposite bits survive.
                    let kz = (ra.known_zeros & rb.known_zeros) | (ra.known_ones & rb.known_ones);
                    let ko = (ra.known_ones & rb.known_zeros) | (ra.known_zeros & rb.known_ones);
                    URange { bits, lo: ko, hi: mk & !kz, known_zeros: kz, known_ones: ko }
                }
                Bin::Or => {
                    if (mk & !ra.known_zeros) & (mk & !rb.known_zeros) == 0 {
                        // No bit can be set in both: the sum.
                        URange {
                            bits,
                            lo: ra.lo.saturating_add(rb.lo).min(mk),
                            hi: ra.hi.saturating_add(rb.hi).min(mk),
                            known_zeros: ra.known_zeros & rb.known_zeros & mk,
                            known_ones: (ra.known_ones | rb.known_ones) & mk,
                        }
                    } else {
                        let kz = ra.known_zeros & rb.known_zeros & mk;
                        let ko = (ra.known_ones | rb.known_ones) & mk;
                        let hi = mk & !kz;
                        URange {
                            bits,
                            lo: ra.lo.max(rb.lo).max(ko).min(hi),
                            hi,
                            known_zeros: kz,
                            known_ones: ko,
                        }
                    }
                }
                Bin::Shl if rb.lo == rb.hi && rb.lo < u64::from(bits) => {
                    let s = rb.lo as u32;
                    let low_zeros = if s == 0 { 0 } else { (1u64 << s) - 1 };
                    if (u128::from(ra.hi) << s) <= u128::from(mk) {
                        let (lo, hi) = (ra.lo << s, ra.hi << s);
                        URange {
                            bits,
                            lo,
                            hi,
                            known_zeros: ((ra.known_zeros << s) | low_zeros | known_zeros_from_hi(bits, hi)) & mk,
                            known_ones: (ra.known_ones << s) & mk,
                        }
                    } else {
                        URange {
                            bits,
                            lo: 0,
                            hi: mk & !low_zeros,
                            known_zeros: ((ra.known_zeros << s) | low_zeros) & mk,
                            known_ones: (ra.known_ones << s) & mk,
                        }
                    }
                }
                Bin::LShr if rb.lo == rb.hi && rb.lo < u64::from(bits) => {
                    let s = rb.lo as u32;
                    let hi = ra.hi >> s;
                    URange {
                        bits,
                        lo: ra.lo >> s,
                        hi,
                        known_zeros: ((ra.known_zeros >> s) | (mk & !(mk >> s)) | known_zeros_from_hi(bits, hi)) & mk,
                        known_ones: (ra.known_ones >> s) & mk,
                    }
                }
                Bin::LShr => URange::interval(bits, 0, ra.hi),
                Bin::UDiv if rb.lo >= 1 => URange::interval(bits, ra.lo / rb.hi, ra.hi / rb.lo),
                Bin::URem if rb.lo >= 1 => URange::interval(bits, 0, ra.hi.min(rb.hi - 1)),
                _ => full,
            }
        }
        Op::Cast(Cast::ZExt, x) => {
            let rx = get(*x);
            URange::interval(bits, rx.lo, rx.hi)
        }
        Op::Cast(Cast::Trunc, x) => {
            let rx = get(*x);
            if rx.hi <= mk { URange::interval(bits, rx.lo, rx.hi) } else { full }
        }
        Op::Select(c, t, f) => {
            let (mut rt, mut rf) = (get(*t), get(*f));
            // A bounds clamp `select (x < K), x, fallback` bounds its `x`.
            let c = resolve(repl, *c);
            let (t_r, f_r) = (resolve(repl, *t), resolve(repl, *f));
            if let Some(Inst { op: Op::Cmp(p, ca, cb), .. }) = inst_of(m, c)
                && (pred::IUGT..=pred::IULE).contains(p)
                && let Some((_, k)) = m.int_k(*cb)
            {
                let ca = resolve(repl, *ca);
                if ca == t_r {
                    if *p == pred::IULT && k > 0 {
                        rt.hi = rt.hi.min(k - 1);
                    } else if *p == pred::IULE {
                        rt.hi = rt.hi.min(k);
                    }
                    rt.lo = rt.lo.min(rt.hi);
                }
                if ca == f_r {
                    if *p == pred::IUGE && k > 0 {
                        rf.hi = rf.hi.min(k - 1);
                    } else if *p == pred::IUGT {
                        rf.hi = rf.hi.min(k);
                    }
                    rf.lo = rf.lo.min(rf.hi);
                }
            }
            rt.union(rf)
        }
        Op::Call(f, args) => {
            let name = dx_name(m, *f);
            let opcode = call_opcode(m, args);
            let total = ctx.threads_total();
            if name == "flattenedThreadIdInGroup.i32" && opcode == Some(DXOP_FLATTENED_TID) && total >= 1 {
                return URange::interval(bits, 0, (total - 1).min(mk));
            }
            if name == "threadIdInGroup.i32"
                && opcode == Some(DXOP_THREAD_ID_IN_GROUP)
                && let Some(t) = ctx.threads
                && let Some((_, comp)) = args.get(1).and_then(|&v| m.int_k(v))
                && comp < 3
                && t[comp as usize] >= 1
            {
                return URange::interval(bits, 0, (u64::from(t[comp as usize]) - 1).min(mk));
            }
            if name == "waveGetLaneIndex" && opcode == Some(DXOP_WAVE_LANE_INDEX) {
                return URange::interval(bits, 0, ctx.max_wave().saturating_sub(1).min(mk));
            }
            if name == "waveGetLaneCount" && args.len() == 1 && opcode == Some(DXOP_WAVE_LANE_COUNT)
                && ctx.min_wave() <= ctx.max_wave() && ctx.max_wave() <= mk
            {
                return URange::interval(bits, ctx.min_wave(), ctx.max_wave());
            }
            if name == "binary.i32" && args.len() == 3 {
                let (ra, rb) = (get(args[1]), get(args[2]));
                if opcode == Some(DXOP_UMIN) {
                    return URange::interval(bits, ra.lo.min(rb.lo), ra.hi.min(rb.hi));
                }
                if opcode == Some(DXOP_UMAX) {
                    return URange::interval(bits, ra.lo.max(rb.lo), ra.hi.max(rb.hi));
                }
            }
            if name == "unaryBits.i32" && args.len() == 2 && opcode == Some(DXOP_COUNTBITS) {
                return URange::interval(bits, 0, 32);
            }
            if name == "tertiary.i32" && bits == 32 && args.len() == 4 {
                match opcode {
                    // IMad and UMad have identical low bits. Only use an
                    // interval if even the largest unsigned sum fits.
                    Some(DXOP_IMAD | DXOP_UMAD) => {
                        let (a, b, c) = (get(args[1]), get(args[2]), get(args[3]));
                        let hi = u128::from(a.hi) * u128::from(b.hi) + u128::from(c.hi);
                        if hi <= u128::from(mk) {
                            return URange::interval(bits, a.lo * b.lo + c.lo, hi as u64);
                        }
                    }
                    Some(DXOP_UBFE) => {
                        if let Some((32, w)) = m.int_k(args[1]) {
                            let width = w & 31;
                            return URange::interval(bits, 0, (1 << width) - 1);
                        }
                    }
                    _ => {}
                }
            }
            full
        }
        _ => full,
    }
}

/// `FIXED_LDS_STORES` (adapted from larp-more-better v0.7.0, GPL-3.0-or-later): the range of
/// a counted loop's induction phi `p` in header `header` — `p = phi [first, pre], [next, latch]`
/// with `next = p + step` and the latch leaving exactly when `next == end` (constants,
/// `step > 0`, `end > first`, `end - first` a multiple of `step`): `p` runs
/// `first..=end - step` and never wraps.
fn counted_range(m: &Module, p: u32, header: usize, bits: u32) -> Option<URange> {
    let Op::Phi(inc) = &m.insts[p as usize].op else {
        return None;
    };
    let &[x, y] = &inc[..] else {
        return None;
    };
    [(x, y), (y, x)]
        .into_iter()
        .find_map(|((start, _), (next, latch))| {
            let (_, first) = m.int_k(start)?;
            let V::Inst(n) = next else {
                return None;
            };
            let Op::Bin(Bin::Add, a, k) = m.insts[n as usize].op else {
                return None;
            };
            let step = if a == V::Inst(p) {
                m.int_k(k)?.1
            } else if k == V::Inst(p) {
                m.int_k(a)?.1
            } else {
                return None;
            };
            let Some(Term::CondBr(V::Inst(c), taken, not_taken)) = m.blocks.get(latch)?.term else {
                return None;
            };
            let Op::Cmp(pr, l, r) = m.insts[c as usize].op else {
                return None;
            };
            let (_, end) = m.int_k(r)?;
            let leaves_when = match pr {
                pred::EQ => true,
                pred::NE => false,
                _ => return None,
            };
            let (leaves, stays) = if leaves_when {
                (taken, not_taken)
            } else {
                (not_taken, taken)
            };
            let counts = l == next
                && stays == header
                && leaves != header
                && step > 0
                && end > first
                && end <= mask(bits)
                && (end - first).is_multiple_of(step);
            counts.then(|| URange::interval(bits, first, end - step))
        })
}

/// Folds integer compares and `UMin`/`UMax` clamps that unsigned ranges
/// prove (thread ids, lane index, dominating guards).
pub(crate) fn pass_ldsrange(m: &mut Module, ctx: &OptContext) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::new(m);
    if cfg.malformed {
        return false;
    }
    let n_insts = m.insts.len();
    let mut repl: Vec<Option<V>> = vec![None; n_insts];
    let mut changed = false;
    let mut ranges = BTreeMap::<V, URange>::new();
    let yes = m.bool(true);
    let no = m.bool(false);

    enum Step {
        Enter(usize),
        Leave(Vec<(V, Option<URange>)>),
    }
    let mut steps = vec![Step::Enter(0)];
    while let Some(step) = steps.pop() {
        let b = match step {
            Step::Enter(b) => b,
            Step::Leave(undo) => {
                for (v, old) in undo.into_iter().rev() {
                    match old {
                        Some(r) => ranges.insert(v, r),
                        None => ranges.remove(&v),
                    };
                }
                continue;
            }
        };
        let mut undo: Vec<(V, Option<URange>)> = Vec::new();
        // A block only one conditional edge reaches knows its condition.
        if let [p] = cfg.preds[b][..]
            && let Some(Term::CondBr(c, t, f)) = m.blocks[p].term
            && t != f
        {
            refine_from_cond(m, c, b == t, &mut ranges, &mut undo, 4);
        }
        // Join known incoming ranges. A loop phi with a later back edge
        // has full width unless its latch proves an exact counted range.
        for &p in &m.blocks[b].phis {
            let Some(bits) = int_bits(m, m.insts[p as usize].ty) else {
                continue;
            };
            let Op::Phi(inc) = &m.insts[p as usize].op else {
                continue;
            };
            let mut acc: Option<URange> = None;
            let mut known = !inc.is_empty();
            for &(v, _) in inc {
                match range_of(m, resolve(&repl, v), &ranges) {
                    Some(r) if r.bits == bits => acc = Some(acc.map_or(r, |a| a.union(r))),
                    _ => {
                        known = false;
                        break;
                    }
                }
            }
            let r = if known {
                acc.unwrap_or_else(|| URange::full(bits))
            } else if super::pass::fixed_lds_stores_enabled() {
                counted_range(m, p, b, bits).unwrap_or_else(|| URange::full(bits))
            } else {
                URange::full(bits)
            };
            undo.push((V::Inst(p), ranges.insert(V::Inst(p), r)));
        }
        for &i in &m.blocks[b].body {
            let inst = &m.insts[i as usize];
            match &inst.op {
                Op::Cmp(p, a, b_val) if (pred::EQ..=pred::IULE).contains(p) => {
                    let (a, b_val) = (resolve(&repl, *a), resolve(&repl, *b_val));
                    if let (Some(ra), Some(rb)) = (range_of(m, a, &ranges), range_of(m, b_val, &ranges))
                        && ra.bits == rb.bits
                        && let Some(holds) = eval_ucmp_range(*p, ra, rb)
                    {
                        repl[i as usize] = Some(if holds { yes } else { no });
                        changed = true;
                        continue;
                    }
                }
                Op::Call(f, args) if dx_name(m, *f) == "binary.i32" && args.len() == 3 => {
                    let opcode = call_opcode(m, args);
                    let (a, b_val) = (resolve(&repl, args[1]), resolve(&repl, args[2]));
                    if let (Some(ra), Some(rb)) = (range_of(m, a, &ranges), range_of(m, b_val, &ranges)) {
                        let pick = match opcode {
                            Some(DXOP_UMIN) if ra.hi <= rb.lo => Some(a),
                            Some(DXOP_UMIN) if rb.hi <= ra.lo => Some(b_val),
                            Some(DXOP_UMAX) if ra.lo >= rb.hi => Some(a),
                            Some(DXOP_UMAX) if rb.lo >= ra.hi => Some(b_val),
                            _ => None,
                        };
                        if let Some(v) = pick {
                            repl[i as usize] = Some(v);
                            changed = true;
                            continue;
                        }
                    }
                }
                _ => {}
            }
            if let Some(bits) = int_bits(m, inst.ty) {
                let r = compute_inst_range(m, i, bits, &repl, &ranges, ctx);
                undo.push((V::Inst(i), ranges.insert(V::Inst(i), r)));
            }
        }
        steps.push(Step::Leave(undo));
        for &c in cfg.children[b].iter().rev() {
            steps.push(Step::Enter(c));
        }
    }
    if changed {
        let removed = vec![false; n_insts];
        apply_rewrites(m, &repl, &removed);
    }
    changed
}

// ---------------------------------------------------------------------------
// D2-3: wave operations on uniform values, split-wave exchanges.
// ---------------------------------------------------------------------------

/// A Wave64-on-Wave32 cross-half exchange as `lower.rs` emits it:
/// `store lds[pair + half], mine; barrier(9); lo = lds[pair];
/// hi = lds[pair + 1]; barrier(9)`, with `half` at most 1.
struct Exchange {
    block: usize,
    store: u32,
    mine: V,
    bar1: u32,
    lo: u32,
    hi: u32,
    bar2: u32,
}

/// The element index of `gep lds, 0, index` into an LDS array global.
fn lds_index(m: &Module, ptr: V) -> Option<V> {
    let Op::Gep(_, base, idx) = &inst_of(m, ptr)?.op else {
        return None;
    };
    (is_lds_global(m, *base) && idx.len() == 2 && m.int_k(idx[0]).is_some_and(|(_, k)| k == 0)).then(|| idx[1])
}

fn add_operands(m: &Module, v: V) -> Option<(V, V)> {
    let inst = inst_of(m, v)?;
    match inst.op {
        Op::Bin(Bin::Add, a, b) if int_bits(m, inst.ty) == Some(32) => Some((a, b)),
        _ => None,
    }
}

/// Whether `idx` is `base + 1` (also as `(x + k) + 1` folded to `x + (k + 1)`).
fn is_plus_one(m: &Module, idx: V, base: V) -> bool {
    let Some((a, b)) = add_operands(m, idx) else {
        return false;
    };
    let one = |v: V| m.int_k(v) == Some((32, 1));
    if (a == base && one(b)) || (b == base && one(a)) {
        return true;
    }
    let split = |x: V, y: V| match (m.int_k(x), m.int_k(y)) {
        (None, Some((32, k))) => Some((x, k)),
        (Some((32, k)), None) => Some((y, k)),
        _ => None,
    };
    if let Some((ba, bb)) = add_operands(m, base)
        && let (Some((iv, ik)), Some((bv, bk))) = (split(a, b), split(ba, bb))
    {
        return iv == bv && ik == (bk + 1) & 0xffff_ffff;
    }
    false
}

fn match_exchanges(m: &Module, cfg: &Cfg) -> Vec<Exchange> {
    let mut sites = Vec::new();
    for &b in &cfg.order {
        let body = &m.blocks[b].body;
        let mut pos = 0usize;
        while pos < body.len() {
            let st = body[pos];
            let Op::Store(st_ptr, mine) = m.insts[st as usize].op else {
                pos += 1;
                continue;
            };
            let Some((x, y)) = lds_index(m, st_ptr).and_then(|i| add_operands(m, i)) else {
                pos += 1;
                continue;
            };
            let (mut bar1, mut bar2) = (None, None);
            let mut loads: Vec<(u32, V)> = Vec::new();
            let mut ok = true;
            let mut k = pos + 1;
            while k < body.len() && k <= pos + 24 {
                let cur = body[k];
                if let Some(mode) = barrier_mode(m, cur) {
                    if mode != BARRIER_SYNC | BARRIER_TGSM {
                        ok = false;
                    } else if bar1.is_none() {
                        bar1 = Some(cur);
                    } else if loads.len() == 2 {
                        bar2 = Some(cur);
                    } else {
                        ok = false;
                    }
                    if !ok || bar2.is_some() {
                        break;
                    }
                } else {
                    match &m.insts[cur as usize].op {
                        Op::Load(lp) if bar1.is_some() && loads.len() < 2 => match lds_index(m, *lp) {
                            Some(li) => loads.push((cur, li)),
                            None => {
                                ok = false;
                                break;
                            }
                        },
                        // Address math of the loads.
                        Op::Gep(..) | Op::Bin(Bin::Add, ..) => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                k += 1;
            }
            if ok
                && let (Some(bar1), Some(bar2)) = (bar1, bar2)
                && let [l0, l1] = loads[..]
            {
                let pick = |pair: V, half: V| -> Option<(u32, u32)> {
                    if u32_max_bound(m, half, 8)? > 1 {
                        return None;
                    }
                    if l0.1 == pair && is_plus_one(m, l1.1, pair) {
                        Some((l0.0, l1.0))
                    } else if l1.1 == pair && is_plus_one(m, l0.1, pair) {
                        Some((l1.0, l0.0))
                    } else {
                        None
                    }
                };
                let ty_ok = |load: u32| ty_of(m, mine) == Some(m.insts[load as usize].ty);
                if let Some((lo, hi)) = pick(x, y).or_else(|| pick(y, x))
                    && ty_ok(lo)
                    && ty_ok(hi)
                {
                    sites.push(Exchange {
                        block: b,
                        store: st,
                        mine,
                        bar1,
                        lo,
                        hi,
                        bar2,
                    });
                    pos = k + 1;
                    continue;
                }
            }
            pos += 1;
        }
    }
    sites
}

/// Specialises wave operations on wave-uniform operands, folds ballots
/// where the active mask is known, and drops cross-half LDS exchanges of
/// group-uniform values where nothing else could lean on their barriers.
pub(crate) fn pass_wavesplit(m: &mut Module, ctx: &OptContext) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::new(m);
    if cfg.malformed {
        return false;
    }
    let unif = uniformity(m, &cfg, ctx);
    let n_insts = m.insts.len();
    let mut repl: Vec<Option<V>> = vec![None; n_insts];
    let mut removed = vec![false; n_insts];
    let mut changed = false;

    let total = ctx.threads_total();
    // The ballot of every lane, where every wave is full.
    let full_wave_dwords: Option<(u32, u32)> = match ctx.exact_wave() {
        _ if !ctx.is_compute || total == 0 => None,
        Some(32) if total.is_multiple_of(32) => Some((u32::MAX, 0)),
        Some(64) if total.is_multiple_of(64) => Some((u32::MAX, u32::MAX)),
        _ => None,
    };

    // Step 1: wave operations of a wave-uniform operand.
    let mut ballot_zero: Vec<u32> = Vec::new();
    let mut ballot_full: BTreeMap<u32, (V, u32, u32)> = BTreeMap::new();
    let mut ballot_from_live: BTreeMap<u32, (V, V)> = BTreeMap::new();
    for &b in &cfg.order {
        let mut live_true_ballot: Option<V> = None;
        for &i in &m.blocks[b].body.clone() {
            let op = m.insts[i as usize].op.clone();
            match op {
                Op::Call(f, args) => {
                    let name = dx_name(m, f);
                    let opcode = call_opcode(m, &args);
                    let integer = |v: V| ty_of(m, v).and_then(|t| int_bits(m, t)).is_some();
                    if (name.starts_with("waveReadLaneFirst")
                        && args.len() == 2
                        && opcode == Some(DXOP_WAVE_READ_LANE_FIRST))
                        || (name.starts_with("waveReadLaneAt")
                            && args.len() == 3
                            && opcode == Some(DXOP_WAVE_READ_LANE_AT))
                        || (name == "waveAnyTrue" && args.len() == 2 && opcode == Some(DXOP_WAVE_ANY_TRUE))
                        || (name == "waveAllTrue" && args.len() == 2 && opcode == Some(DXOP_WAVE_ALL_TRUE))
                        || (name.starts_with("waveActiveBit")
                            && args.len() == 3
                            && opcode == Some(DXOP_WAVE_ACTIVE_BIT)
                            && matches!(m.int_k(args[2]), Some((_, 0 | 1))))
                        // MIN/MAX of integers only: a float MIN/MAX may flush
                        // a denormal or quiet a NaN the operand keeps.
                        || (name.starts_with("waveActiveOp")
                            && args.len() == 4
                            && opcode == Some(DXOP_WAVE_ACTIVE_OP)
                            && matches!(m.int_k(args[2]), Some((_, 2 | 3)))
                            && integer(args[1]))
                    {
                        let x = resolve(&repl, args[1]);
                        // A lane reading itself is active by construction,
                        // even under a divergent predicate. Restrict this
                        // identity to group shaders (no pixel helpers).
                        let own_lane = (ctx.is_compute || ctx.is_mesh)
                            && opcode == Some(DXOP_WAVE_READ_LANE_AT)
                            && matches!(inst_of(m, resolve(&repl, args[2])),
                                Some(Inst { op: Op::Call(f, a), .. })
                                    if dx_name(m, *f) == "waveGetLaneIndex" && a.len() == 1
                                        && call_opcode(m, a) == Some(DXOP_WAVE_LANE_INDEX));
                        if (own_lane || unif.wave_at(m, x, b)) && ty_of(m, x) == Some(m.insts[i as usize].ty) {
                            repl[i as usize] = Some(x);
                            changed = true;
                        }
                    } else if name == "waveActiveBallot" && args.len() == 2 && opcode == Some(DXOP_WAVE_ACTIVE_BALLOT) {
                        let p = resolve(&repl, args[1]);
                        if m.int_k(p).is_some_and(|(_, k)| k == 0) {
                            ballot_zero.push(i);
                        } else if unif.wave_at(m, p, b) {
                            if !unif.block_ever_div_wave[b]
                                && let Some((d0, d1)) = full_wave_dwords
                            {
                                ballot_full.insert(i, (p, d0, d1));
                            } else if m.int_k(p).is_some_and(|(_, k)| k != 0) {
                                live_true_ballot = Some(V::Inst(i));
                            } else if let Some(live) = live_true_ballot {
                                ballot_from_live.insert(i, (p, live));
                            }
                        }
                    }
                }
                Op::Extract(agg, lane) => {
                    let V::Inst(bi) = resolve(&repl, agg) else { continue };
                    if ballot_zero.contains(&bi) {
                        repl[i as usize] = Some(m.i32(0));
                        changed = true;
                    } else if let Some(&(p, d0, d1)) = ballot_full.get(&bi) {
                        let word = match lane {
                            0 => d0,
                            1 => d1,
                            _ => 0,
                        };
                        if word == 0 {
                            repl[i as usize] = Some(m.i32(0));
                        } else if m.int_k(p).is_some_and(|(_, k)| k != 0) {
                            repl[i as usize] = Some(m.i32(word));
                        } else {
                            let (k, z) = (m.i32(word), m.i32(0));
                            m.insts[i as usize].op = Op::Select(p, k, z);
                        }
                        changed = true;
                    }
                }
                _ => {}
            }
        }
    }
    // `ballot(p)` of a uniform `p` after a `ballot(true)` of the same block:
    // each extract becomes `p ? extract(ballot(true)) : 0`.
    if !ballot_from_live.is_empty() {
        for b in cfg.order.clone() {
            let old = std::mem::take(&mut m.blocks[b].body);
            let mut body = Vec::with_capacity(old.len());
            for i in old {
                if let Op::Extract(agg, lane) = m.insts[i as usize].op
                    && let V::Inst(bi) = resolve(&repl, agg)
                    && let Some(&(p, live)) = ballot_from_live.get(&bi)
                {
                    let ty = m.insts[i as usize].ty;
                    let ext = m.insts.len() as u32;
                    m.insts.push(Inst {
                        ty,
                        op: Op::Extract(live, lane),
                    });
                    repl.push(None);
                    removed.push(false);
                    let z = m.i32(0);
                    m.insts[i as usize].op = Op::Select(p, V::Inst(ext), z);
                    body.push(ext);
                    changed = true;
                }
                body.push(i);
            }
            m.blocks[b].body = body;
        }
    }

    // Step 2: a cross-half exchange of a group-uniform value gives that
    // value for both halves. Only where every console wave has both halves
    // (group a multiple of 64), every thread arrives (no divergent branch
    // before), and no other LDS access, atomic or UAV write -> read exists
    // anywhere: then nothing but the exchange itself leans on its barriers.
    if ctx.is_compute && total > 0 && total.is_multiple_of(64) {
        let effects = m.effects();
        let summary = mem_summary(m, &cfg, &effects);
        let sites = match_exchanges(m, &cfg);
        let mut members: Vec<u32> = sites.iter().flat_map(|s| [s.store, s.lo, s.hi]).collect();
        members.sort_unstable();
        let only_exchanges = cfg.order.iter().all(|&b| {
            m.blocks[b].body.iter().all(|&i| {
                !inst_mem_effect(m, i, &effects).lds() || members.binary_search(&i).is_ok()
            })
        });
        if only_exchanges
            && !summary.has_atomics
            && !summary.has_rovs
            && !(summary.has_uav_write && summary.has_uav_read)
        {
            for s in &sites {
                let mine = resolve(&repl, s.mine);
                if unif.block_ever_div_group[s.block] || !unif.group_at(m, mine, s.block) {
                    continue;
                }
                repl[s.lo as usize] = Some(mine);
                repl[s.hi as usize] = Some(mine);
                removed[s.store as usize] = true;
                removed[s.bar1 as usize] = true;
                removed[s.bar2 as usize] = true;
                changed = true;
            }
        }
    }

    if changed {
        apply_rewrites(m, &repl, &removed);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Rmw;

    fn ctx(threads: [u32; 3]) -> OptContext {
        OptContext {
            is_compute: true,
            is_mesh: false,
            threads: Some(threads),
            wave_size: None,
            host_wave_min: 32,
            host_wave_max: 32,
        }
    }

    fn base_module() -> (Module, usize) {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        (m, b)
    }

    struct Kit {
        lds: V,
        bar: V,
        op80: V,
        tid: V,
        op96: V,
        gid: V,
        op94: V,
        uav_store: V,
        uav_load: V,
        uav: V,
    }

    /// LDS of 128 dwords, a barrier, thread and group ids, a UAV handle,
    /// typed UAV loads and raw UAV stores.
    fn kit(m: &mut Module, entry: usize) -> Kit {
        let i32t = m.int(32);
        let i8t = m.int(8);
        let void = m.void();
        let arr = m.array(128, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let tty = m.func_ty(i32t, vec![i32t]);
        m.ptr(tty);
        let tid = m.function("dx.op.flattenedThreadIdInGroup.i32", tty, Some(Attr::ReadNone), false);
        let gty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gty);
        let gid = m.function("dx.op.groupId.i32", gty, Some(Attr::ReadNone), false);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let aty = m.func_ty(i32t, vec![i32t, i32t, props]);
        m.ptr(aty);
        let annotate = m.function("dx.op.annotateHandle", aty, Some(Attr::ReadNone), false);
        let (k216, k0, kind) = (m.i32(216), m.i32(0), m.i32(11 | 0x1000));
        let p = m.aggregate(props, &[kind, k0]);
        let uav = m.call(entry, annotate, vec![k216, k0, p]);
        let sty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(sty);
        let uav_store = m.function("dx.op.rawBufferStore.i32", sty, Some(Attr::NoUnwind), false);
        let lty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(lty);
        let uav_load = m.function("dx.op.bufferLoad.i32", lty, Some(Attr::ReadOnly), false);
        Kit {
            lds,
            bar,
            op80: m.i32(80),
            tid,
            op96: m.i32(96),
            gid,
            op94: m.i32(94),
            uav_store,
            uav_load,
            uav,
        }
    }

    impl Kit {
        fn barrier(&self, m: &mut Module, b: usize, mode: u32) -> V {
            let mode = m.i32(mode);
            m.call(b, self.bar, vec![self.op80, mode])
        }
        fn tid(&self, m: &mut Module, b: usize) -> V {
            m.call(b, self.tid, vec![self.op96])
        }
        fn gid(&self, m: &mut Module, b: usize) -> V {
            let k0 = m.i32(0);
            m.call(b, self.gid, vec![self.op94, k0])
        }
        fn lds_at(&self, m: &mut Module, b: usize, index: V) -> V {
            m.element(b, self.lds, index)
        }
        fn store_out(&self, m: &mut Module, b: usize, at: V, value: V) {
            let i32t = m.int(32);
            let (op, u, mask, align) = (m.i32(140), m.undef(i32t), m.i8(1), m.i32(4));
            m.call(b, self.uav_store, vec![op, self.uav, at, u, value, value, value, value, mask, align]);
        }
        fn load_uav(&self, m: &mut Module, b: usize, at: V) -> V {
            let op = m.i32(68);
            m.call(b, self.uav_load, vec![op, self.uav, at])
        }
    }

    fn modes(m: &Module) -> Vec<u32> {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter_map(|&i| barrier_mode(m, i))
            .collect()
    }

    const SYNC_TGSM: u32 = BARRIER_SYNC | BARRIER_TGSM;

    #[test]
    fn barrier_merges_back_to_back_and_keeps_lds_dataflow() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let (zero, one) = (m.i32(0), m.i32(1));
        let p0 = k.lds_at(&mut m, b, zero);
        m.store(b, p0, one);
        k.barrier(&mut m, b, SYNC_TGSM);
        k.barrier(&mut m, b, SYNC_TGSM);
        let v = m.load(b, p0);
        // Read -> barrier -> write: the next store must not overtake a
        // slower lane's read.
        k.barrier(&mut m, b, SYNC_TGSM);
        m.store(b, p0, v);
        m.terminate(b, Term::Ret);
        assert!(pass_barrier(&mut m, &ctx([64, 1, 1])));
        assert_eq!(modes(&m), [SYNC_TGSM, SYNC_TGSM]);
        m.write();
    }

    #[test]
    fn barrier_between_an_lds_write_and_a_read_in_another_block_stays() {
        let (mut m, entry) = base_module();
        let k = kit(&mut m, entry);
        let next = m.new_block();
        let one = m.i32(1);
        let tid = k.tid(&mut m, entry);
        let p = k.lds_at(&mut m, entry, tid);
        m.store(entry, p, tid);
        m.terminate(entry, Term::Br(next));
        k.barrier(&mut m, next, SYNC_TGSM);
        let neighbour = m.bin(next, Bin::Add, tid, one);
        let q = k.lds_at(&mut m, next, neighbour);
        let v = m.load(next, q);
        k.store_out(&mut m, next, tid, v);
        m.terminate(next, Term::Ret);
        assert!(!pass_barrier(&mut m, &ctx([64, 1, 1])));
        assert_eq!(modes(&m), [SYNC_TGSM]);
    }

    #[test]
    fn barrier_in_a_single_wave_group_keeps_its_sync() {
        // A 32-thread group on 32-lane waves: lanes of a wave need not run
        // in lockstep, so the hand-off keeps its sync.
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let (zero, one) = (m.i32(0), m.i32(1));
        let p0 = k.lds_at(&mut m, b, zero);
        m.store(b, p0, one);
        k.barrier(&mut m, b, SYNC_TGSM);
        let v = m.load(b, p0);
        m.store(b, p0, v);
        m.terminate(b, Term::Ret);
        let mut c = ctx([32, 1, 1]);
        c.wave_size = Some(32);
        assert!(!pass_barrier(&mut m, &c));
        assert_eq!(modes(&m), [SYNC_TGSM]);
    }

    fn modes_around_uav(mode: u32, write_first: bool) -> Vec<u32> {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let (zero, one) = (m.i32(0), m.i32(1));
        let p0 = k.lds_at(&mut m, b, zero);
        m.store(b, p0, one);
        if write_first {
            k.store_out(&mut m, b, zero, one);
        }
        k.barrier(&mut m, b, mode);
        let seen = k.load_uav(&mut m, b, zero);
        let p1 = k.lds_at(&mut m, b, one);
        m.store(b, p1, seen);
        m.terminate(b, Term::Ret);
        pass_barrier(&mut m, &ctx([64, 1, 1]));
        m.write();
        modes(&m)
    }

    #[test]
    fn early_cleanup_preserves_uav_reads_and_never_creates_bare_sync() {
        for mode in [BARRIER_SYNC | BARRIER_UAV_GLOBAL, BARRIER_TGSM | BARRIER_UAV_GLOBAL] {
            let (mut m, b) = base_module();
            let k = kit(&mut m, b);
            let zero = m.i32(0);
            k.barrier(&mut m, b, mode);
            let value = k.load_uav(&mut m, b, zero);
            k.store_out(&mut m, b, zero, value);
            m.terminate(b, Term::Ret);
            m.optimise(super::super::opt::DEAD);
            assert_eq!(modes(&m), [mode]);
        }
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let mode = BARRIER_SYNC | BARRIER_UAV_GROUP;
        k.barrier(&mut m, b, mode);
        m.terminate(b, Term::Ret);
        m.optimise(super::super::opt::DEAD);
        assert_eq!(modes(&m), [mode]);
    }

    #[test]
    fn memory_fences_merge_only_across_unrelated_accesses() {
        for same_class in [false, true] {
            let (mut m, b) = base_module();
            let k = kit(&mut m, b);
            let zero = m.i32(0);
            let ptr = k.lds_at(&mut m, b, zero);
            k.store_out(&mut m, b, zero, zero);
            k.barrier(&mut m, b, BARRIER_UAV_GLOBAL);
            if same_class {
                k.load_uav(&mut m, b, zero);
            } else {
                m.store(b, ptr, zero);
            }
            k.barrier(&mut m, b, BARRIER_UAV_GROUP);
            m.terminate(b, Term::Ret);
            pass_barrier(&mut m, &ctx([64, 1, 1]));
            if same_class {
                assert_eq!(modes(&m), [BARRIER_UAV_GLOBAL, BARRIER_UAV_GROUP]);
            } else {
                assert_eq!(modes(&m), [BARRIER_UAV]);
            }
        }
    }

    #[test]
    fn barrier_keeps_its_uav_fence_before_uav_reads() {
        let mode = SYNC_TGSM | BARRIER_UAV_GLOBAL;
        // Without any UAV write the fence still orders reads: kept as it was.
        assert_eq!(modes_around_uav(mode, false), [mode]);
        // A UAV write -> barrier -> UAV read hazard: kept.
        assert_eq!(modes_around_uav(mode, true), [mode]);
        assert_eq!(modes_around_uav(BARRIER_SYNC | BARRIER_UAV_GLOBAL, true), [BARRIER_SYNC | BARRIER_UAV_GLOBAL]);
    }

    #[test]
    fn barrier_with_nothing_to_order_goes() {
        // No thread writes anything any other thread could read.
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let zero = m.i32(0);
        // A read before the barrier keeps it from leading the program.
        k.load_uav(&mut m, b, zero);
        k.barrier(&mut m, b, SYNC_TGSM | BARRIER_UAV_GLOBAL);
        k.load_uav(&mut m, b, zero);
        m.terminate(b, Term::Ret);
        assert!(pass_barrier(&mut m, &ctx([64, 1, 1])));
        // The UAV fence alone stays (a fence without a sync is valid).
        assert_eq!(modes(&m), [BARRIER_UAV_GLOBAL]);

        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let zero = m.i32(0);
        k.barrier(&mut m, b, SYNC_TGSM);
        let p = k.lds_at(&mut m, b, zero);
        m.load(b, p);
        m.terminate(b, Term::Ret);
        assert!(pass_barrier(&mut m, &ctx([64, 1, 1])));
        assert!(modes(&m).is_empty());
    }

    #[test]
    fn a_barrier_no_access_precedes_goes_and_later_ones_stay() {
        // A guest's leading s_barrier: nothing before it, an LDS exchange after.
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let zero = m.i32(0);
        k.barrier(&mut m, b, SYNC_TGSM | BARRIER_UAV_GLOBAL);
        let tid = k.tid(&mut m, b);
        let p = k.lds_at(&mut m, b, tid);
        m.store(b, p, tid);
        k.barrier(&mut m, b, SYNC_TGSM);
        let q = k.lds_at(&mut m, b, zero);
        let v = m.load(b, q);
        k.store_out(&mut m, b, tid, v);
        m.terminate(b, Term::Ret);
        assert!(pass_barrier(&mut m, &ctx([64, 1, 1])));
        assert_eq!(modes(&m), [SYNC_TGSM]);
        m.write();

        // A read before it is ordered against later writes (write after read).
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let zero = m.i32(0);
        let q = k.lds_at(&mut m, b, zero);
        let v = m.load(b, q);
        k.barrier(&mut m, b, SYNC_TGSM);
        let tid = k.tid(&mut m, b);
        let p = k.lds_at(&mut m, b, tid);
        m.store(b, p, v);
        m.terminate(b, Term::Ret);
        pass_barrier(&mut m, &ctx([64, 1, 1]));
        assert_eq!(modes(&m), [SYNC_TGSM]);
    }

    #[test]
    fn a_barrier_a_loop_brings_lds_traffic_back_to_stays() {
        // Nothing precedes it on the first trip; the back edge carries LDS traffic.
        let (mut m, entry) = base_module();
        let k = kit(&mut m, entry);
        let (exit, zero) = (m.new_block(), m.i32(0));
        let body = m.new_block();
        m.terminate(entry, Term::Br(body));
        k.barrier(&mut m, body, SYNC_TGSM);
        let tid = k.tid(&mut m, body);
        let p = k.lds_at(&mut m, body, tid);
        m.store(body, p, tid);
        let q = k.lds_at(&mut m, body, zero);
        let v = m.load(body, q);
        let again = m.cmp(body, pred::EQ, v, zero);
        m.terminate(body, Term::CondBr(again, body, exit));
        m.terminate(exit, Term::Ret);
        pass_barrier(&mut m, &ctx([64, 1, 1]));
        assert_eq!(modes(&m), [SYNC_TGSM]);
    }

    #[test]
    fn barrier_with_an_lds_atomic_on_either_side_stays() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let (zero, one) = (m.i32(0), m.i32(1));
        let p0 = k.lds_at(&mut m, b, zero);
        // A first store keeps the first barrier from leading the program.
        m.store(b, p0, zero);
        k.barrier(&mut m, b, SYNC_TGSM);
        m.atomic(b, Rmw::Add, p0, one);
        k.barrier(&mut m, b, SYNC_TGSM);
        let v = m.load(b, p0);
        k.store_out(&mut m, b, zero, v);
        m.terminate(b, Term::Ret);
        pass_barrier(&mut m, &ctx([64, 1, 1]));
        assert_eq!(modes(&m), [SYNC_TGSM, SYNC_TGSM]);
    }

    fn dominated_barrier_modes(lds_store_on_one_path: bool) -> Vec<u32> {
        let (mut m, entry) = base_module();
        let k = kit(&mut m, entry);
        let [left, right, join] = [m.new_block(), m.new_block(), m.new_block()];
        let (zero, one) = (m.i32(0), m.i32(1));
        let tid = k.tid(&mut m, entry);
        let p = k.lds_at(&mut m, entry, tid);
        m.store(entry, p, tid);
        k.barrier(&mut m, entry, SYNC_TGSM);
        let gid = k.gid(&mut m, entry);
        let uniform = m.cmp(entry, pred::EQ, gid, zero);
        m.terminate(entry, Term::CondBr(uniform, left, right));
        if lds_store_on_one_path {
            m.store(left, p, one);
        }
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        k.barrier(&mut m, join, SYNC_TGSM);
        let q = k.lds_at(&mut m, join, zero);
        let v = m.load(join, q);
        k.store_out(&mut m, join, tid, v);
        m.terminate(join, Term::Ret);
        pass_barrier(&mut m, &ctx([64, 1, 1]));
        m.write();
        modes(&m)
    }

    #[test]
    fn barrier_every_path_meets_right_after_another_goes() {
        assert_eq!(dominated_barrier_modes(false), [SYNC_TGSM]);
        assert_eq!(dominated_barrier_modes(true), [SYNC_TGSM, SYNC_TGSM]);
    }

    #[test]
    fn barrier_passes_leave_non_group_programs_and_malformed_modules_alone() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        k.barrier(&mut m, b, SYNC_TGSM);
        m.terminate(b, Term::Ret);
        let pixel = OptContext::default();
        assert!(!pass_barrier(&mut m, &pixel));
        assert_eq!(modes(&m), [SYNC_TGSM]);

        let (mut bad, b) = base_module();
        let k = kit(&mut bad, b);
        k.barrier(&mut bad, b, SYNC_TGSM);
        bad.terminate(b, Term::Br(42));
        assert!(!pass_barrier(&mut bad, &ctx([64, 1, 1])));
        assert!(!pass_ldsrange(&mut bad, &ctx([64, 1, 1])));
        assert!(!pass_wavesplit(&mut bad, &ctx([64, 1, 1])));
        assert_eq!(modes(&bad), [SYNC_TGSM]);
    }

    #[test]
    fn stores_through_a_select_of_lds_pointers_are_lds_stores() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let (zero, one) = (m.i32(0), m.i32(1));
        let tid = k.tid(&mut m, b);
        let p0 = k.lds_at(&mut m, b, zero);
        let p1 = k.lds_at(&mut m, b, one);
        let c = m.cmp(b, pred::EQ, tid, zero);
        let p = m.select(b, c, p0, p1);
        m.store(b, p, tid);
        m.terminate(b, Term::Ret);
        let st = *m.blocks[b].body.last().unwrap();
        let effects = m.effects();
        let e = inst_mem_effect(&m, st, &effects);
        assert!(e.lds_write && !e.uav_write);
    }

    #[test]
    fn ldsrange_folds_a_proven_bounds_check_and_keeps_a_dynamic_one() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let tid = k.tid(&mut m, b);
        let (zero, two, limit, last) = (m.i32(0), m.i32(2), m.i32(64), m.i32(63));
        // tid < 64: (tid << 2) >> 2 < 64.
        let byte_off = m.bin(b, Bin::Shl, tid, two);
        let idx = m.bin(b, Bin::LShr, byte_off, two);
        let inside = m.cmp(b, pred::IULT, idx, limit);
        let clamped = m.select(b, inside, idx, last);
        let p = k.lds_at(&mut m, b, clamped);
        let loaded = m.load(b, p);
        // A value read from memory: unknown.
        let dyn_idx = k.load_uav(&mut m, b, zero);
        let dyn_in = m.cmp(b, pred::IULT, dyn_idx, limit);
        let dyn_clamped = m.select(b, dyn_in, dyn_idx, last);
        let p2 = k.lds_at(&mut m, b, dyn_clamped);
        m.store(b, p2, loaded);
        m.terminate(b, Term::Ret);
        assert!(pass_ldsrange(&mut m, &ctx([64, 1, 1])));
        let cmps = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cmp(..)))
            .count();
        assert_eq!(cmps, 1);
        let yes = m.bool(true);
        let V::Inst(ci) = clamped else { unreachable!() };
        assert!(matches!(m.insts[ci as usize].op, Op::Select(c, ..) if c == yes));
        let V::Inst(di) = dyn_clamped else { unreachable!() };
        assert!(matches!(m.insts[di as usize].op, Op::Select(c, ..) if c == dyn_in));
        m.write();
    }

    // --- Wave 13D: FIXED_LDS_STORES (larp-more-better v0.7.0, GPL-3.0-or-later) ---

    /// A loop `iv = 0, 2, ..` that leaves when `iv + 2 == end`, clamping `iv + 3` to the
    /// 128 LDS dwords: whether the clamp's test folds to true.
    fn counted_clamp_folds(end: u32, counted: bool) -> bool {
        let (mut m, pre) = base_module();
        let k = kit(&mut m, pre);
        let i32t = m.int(32);
        let head = m.new_block();
        let exit = m.new_block();
        m.terminate(pre, Term::Br(head));
        let iv = m.phi(head, i32t);
        let (zero, two, three, limit, last) =
            (m.i32(0), m.i32(2), m.i32(3), m.i32(128), m.i32(127));
        let idx = m.bin(head, Bin::Add, iv, three);
        let inside = m.cmp(head, pred::IULT, idx, limit);
        let clamped = m.select(head, inside, idx, last);
        let p = k.lds_at(&mut m, head, clamped);
        m.store(head, p, zero);
        let next = m.bin(head, Bin::Add, iv, two);
        m.set_phi(iv, vec![(zero, pre), (next, head)]);
        let end = m.i32(end);
        let done = m.cmp(head, pred::EQ, next, end);
        m.terminate(head, Term::CondBr(done, exit, head));
        m.terminate(exit, Term::Ret);
        super::super::pass::with_fixed_lds_stores(counted, || {
            pass_ldsrange(&mut m, &ctx([64, 1, 1]))
        });
        let yes = m.bool(true);
        let V::Inst(ci) = clamped else { unreachable!() };
        matches!(m.insts[ci as usize].op, Op::Select(c, ..) if c == yes)
    }

    #[test]
    fn ldsrange_drops_a_clamp_a_counted_loop_keeps_inside() {
        assert!(counted_clamp_folds(16, true));
        // switched off: the loop phi is full width
        assert!(!counted_clamp_folds(16, false));
    }

    #[test]
    fn ldsrange_keeps_a_clamp_when_the_count_can_pass_its_end_or_the_array() {
        // 17 is never reached from 0 in steps of 2 (the loop wraps): not counted
        assert!(!counted_clamp_folds(17, true));
        // 200: iv + 3 reaches 201, past the 128 dwords
        assert!(!counted_clamp_folds(200, true));
    }

    #[test]
    fn fixed_store_checks_each_dword_and_refuses_overflow_or_a_different_guard() {
        for (start, same, expected) in [
            (504, true, Some(true)),  // last dword at 508
            (508, true, Some(false)), // dword at 512 is outside
            (u32::MAX - 3, true, None),
            (504, false, None),
        ] {
            let (mut m, b) = base_module();
            let k = kit(&mut m, b);
            let (arm, join) = (m.new_block(), m.new_block());
            let (zero, one, two, four) = (m.i32(0), m.i32(1), m.i32(2), m.i32(4));
            let tid = k.tid(&mut m, b);
            let guard = m.cmp(b, pred::EQ, tid, zero);
            let when = if same {
                guard
            } else {
                m.cmp(b, pred::EQ, tid, one)
            };
            let address = m.i32(start);
            let base = m.select(b, when, address, tid);
            let bytes = m.bin(b, Bin::Add, base, four);
            let index = m.bin(b, Bin::LShr, bytes, two);
            let limit = m.i32(128);
            let inside = m.cmp(b, pred::IULT, index, limit);
            let safe = m.select(b, inside, index, zero);
            let ptr = k.lds_at(&mut m, b, safe);
            let test = m.bin(b, Bin::And, guard, inside);
            m.terminate(b, Term::CondBr(test, arm, join));
            m.store(arm, ptr, tid);
            m.terminate(arm, Term::Br(join));
            m.terminate(join, Term::Ret);
            assert_eq!(m.gather_guarded_stores(), expected.is_some());
            assert_eq!(m.verify(), Ok(()));
            let Some(Term::CondBr(cond, ..)) = m.term(b) else {
                panic!()
            };
            match expected {
                None => assert_eq!(cond, test),
                Some(false) => assert_eq!(cond, m.bool(false)),
                Some(true) => {
                    assert_eq!(cond, guard);
                    let Op::Store(V::Inst(p), _) = m.insts[m.blocks[arm].body[0] as usize].op
                    else {
                        panic!()
                    };
                    let Op::Gep(_, _, ref indices) = m.insts[p as usize].op else {
                        panic!()
                    };
                    assert_eq!(m.int_k(indices[1]), Some((32, 127)));
                }
            }
        }
    }

    fn two_guarded_stores(same_test: bool, read_between: bool) -> (Module, [usize; 4]) {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let gid = m.call(b, k.gid, vec![k.op94, zero]);
        let first = m.cmp(b, pred::IULT, gid, one);
        let other = m.cmp(b, pred::IULT, gid, two);
        let (arm, join, next_arm, end) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(first, arm, join));
        let p = k.lds_at(&mut m, arm, one);
        m.store(arm, p, zero);
        m.terminate(arm, Term::Br(join));
        let q = k.lds_at(&mut m, join, two);
        let x = if read_between {
            m.load(join, q)
        } else {
            m.bin(join, Bin::Add, gid, two)
        };
        m.terminate(
            join,
            Term::CondBr(if same_test { first } else { other }, next_arm, end),
        );
        m.store(next_arm, q, x);
        m.terminate(next_arm, Term::Br(end));
        m.terminate(end, Term::Ret);
        (m, [b, arm, join, next_arm])
    }

    fn stores_in(m: &Module, block: usize) -> usize {
        m.blocks[block]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Store(..)))
            .count()
    }

    #[test]
    fn stores_under_one_test_gather_in_the_last_arm_when_nothing_between_reads_memory() {
        let (mut m, [b, arm, join, next_arm]) = two_guarded_stores(true, false);
        assert!(m.gather_guarded_stores());
        assert!(matches!(m.blocks[b].term, Some(Term::Br(to)) if to == join));
        assert_eq!((stores_in(&m, arm), stores_in(&m, next_arm)), (0, 2));
        m.write();
        for (same_test, read_between) in [(false, false), (true, true)] {
            let (mut m, [b, arm, _, next_arm]) = two_guarded_stores(same_test, read_between);
            assert!(!m.gather_guarded_stores());
            assert!(matches!(m.blocks[b].term, Some(Term::CondBr(..))));
            assert_eq!((stores_in(&m, arm), stores_in(&m, next_arm)), (1, 1));
        }
    }

    /// The `rayQuery_*` calls (opcode) left after the dead-code sweep.
    fn query_calls_left(drop: bool) -> Vec<u64> {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let (i32t, i1t, void) = (m.int(32), m.int(1), m.void());
        let state_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(state_ty);
        let state = m.function(
            "dx.op.rayQuery_StateScalar.i32",
            state_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let proceed_ty = m.func_ty(i1t, vec![i32t, i32t]);
        m.ptr(proceed_ty);
        let proceed = m.function(
            "dx.op.rayQuery_Proceed.i1",
            proceed_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let abort_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(abort_ty);
        let abort = m.function(
            "dx.op.rayQuery_Abort",
            abort_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let (rq, zero) = (m.i32(7), m.i32(0));
        let (op_proceed, op_abort, op_read, op_unread) =
            (m.i32(180), m.i32(181), m.i32(209), m.i32(210));
        m.call(b, proceed, vec![op_proceed, rq]);
        let read = m.call(b, state, vec![op_read, rq]);
        m.call(b, state, vec![op_unread, rq]);
        m.call(b, abort, vec![op_abort, rq]);
        let p = k.lds_at(&mut m, b, zero);
        m.store(b, p, read);
        m.terminate(b, Term::Ret);
        super::super::pass::with_unread_query_state_drop(drop, || m.drop_dead());
        m.write();
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if dx_name(&m, *f).starts_with("rayQuery_") => {
                    call_opcode(&m, args)
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_ray_query_state_read_nothing_uses_is_dropped_and_the_rest_of_the_query_stays() {
        assert_eq!(query_calls_left(true), [180, 209, 181]);
        assert_eq!(query_calls_left(false), [180, 209, 210, 181]);
    }

    #[test]
    fn a_value_set_under_a_test_is_fixed_where_that_test_holds_and_nowhere_else() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let (zero, one, base, step) = (m.i32(0), m.i32(1), m.i32(2048), m.i32(64));
        let gid = m.call(b, k.gid, vec![k.op94, zero]);
        let (p, q) = (
            m.cmp(b, pred::IULT, gid, one),
            m.cmp(b, pred::IULT, gid, base),
        );
        let set_under = m.bin(b, Bin::And, p, q);
        let asked_under = m.bin(b, Bin::And, p, q);
        let elsewhere = m.bin(b, Bin::And, q, q);
        let at = m.select(b, set_under, base, gid);
        let by = m.select(b, set_under, step, gid);
        let sum = m.bin(b, Bin::Add, at, by);
        let moved = m.select(b, asked_under, sum, gid);
        assert_eq!(m.fixed_when(asked_under, at), Some(2048));
        assert_eq!(m.fixed_when(asked_under, moved), Some(2112));
        assert_eq!(m.fixed_when(elsewhere, at), None);
        assert_eq!(m.fixed_when(asked_under, gid), None);
        let loose = m.bin(b, Bin::Add, at, gid);
        assert_eq!(m.fixed_when(asked_under, loose), None);
    }

    #[test]
    fn ldsrange_lane_index_bound_is_the_widest_host_wave() {
        for (wave_size, host_max, folds) in [(None, 64, false), (None, 32, true), (Some(32), 64, true), (None, 0, false)] {
            let (mut m, b) = base_module();
            let i32t = m.int(32);
            let lty = m.func_ty(i32t, vec![i32t]);
            m.ptr(lty);
            let lane_fn = m.function("dx.op.waveGetLaneIndex", lty, Some(Attr::ReadNone), false);
            let (op111, k32) = (m.i32(111), m.i32(32));
            let lane = m.call(b, lane_fn, vec![op111]);
            let low = m.cmp(b, pred::IULT, lane, k32);
            let [t, f] = [m.new_block(), m.new_block()];
            m.terminate(b, Term::CondBr(low, t, f));
            m.terminate(t, Term::Ret);
            m.terminate(f, Term::Ret);
            let mut c = ctx([64, 1, 1]);
            c.wave_size = wave_size;
            c.host_wave_min = 32.min(host_max);
            c.host_wave_max = host_max;
            assert_eq!(pass_ldsrange(&mut m, &c), folds, "{wave_size:?} {host_max}");
        }
    }

    #[test]
    fn ldsrange_uses_dominating_guards_and_umin_clamps() {
        let (mut m, entry) = base_module();
        let k = kit(&mut m, entry);
        let [inside, outside] = [m.new_block(), m.new_block()];
        let (zero, k10, k20, k63) = (m.i32(0), m.i32(10), m.i32(20), m.i32(63));
        let x = k.load_uav(&mut m, entry, zero);
        let small = m.cmp(entry, pred::IULT, x, k10);
        m.terminate(entry, Term::CondBr(small, inside, outside));
        let in_check = m.cmp(inside, pred::IULT, x, k20);
        k.store_out(&mut m, inside, zero, x);
        m.terminate(inside, Term::Ret);
        let out_check = m.cmp(outside, pred::IULT, x, k20);
        let i32t = m.int(32);
        let bty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(bty);
        let umin = m.function("dx.op.binary.i32", bty, Some(Attr::ReadNone), false);
        let op40 = m.i32(40);
        let tid = k.tid(&mut m, outside);
        let clamp = m.call(outside, umin, vec![op40, tid, k63]);
        k.store_out(&mut m, outside, clamp, x);
        m.terminate(outside, Term::Ret);
        let used = [in_check, out_check];
        assert!(pass_ldsrange(&mut m, &ctx([64, 1, 1])));
        let in_body = |b: usize, v: V| matches!(v, V::Inst(i) if m.blocks[b].body.contains(&i));
        // x < 10 -> x < 20 under the guard; not on the other edge.
        assert!(!in_body(inside, used[0]));
        assert!(in_body(outside, used[1]));
        // tid < 64 makes `umin(tid, 63)` the thread id.
        assert!(!in_body(outside, clamp));
        let store = *m.blocks[outside].body.last().unwrap();
        assert!(matches!(&m.insts[store as usize].op, Op::Call(_, args) if args[2] == tid));
    }

    #[test]
    fn adjacent_texture_uses_share_only_bounded_matching_handles() {
        use crate::emit::shader::Shader;

        for (limit, props, changed) in [
            (999_999, (2, 0x409), true),
            (0, (2, 0x409), false),
            (500, (2, 0x409), false),
            (999_999, (2, 0x405), false),
            (999_999, (0x1002, 0x409), false),
        ] {
            let mut s = Shader::new(true);
            let b = s.entry;
            let (left, right) = (s.m.new_block(), s.m.new_block());
            let ptr = s.m.private_global("index", s.t.i32);
            let word = s.m.load(b, ptr);
            let zero = s.m.i32(0);
            let cond = s.m.cmp(b, pred::NE, word, zero);
            s.m.terminate(b, Term::CondBr(cond, left, right));
            let mask = s.m.i32(0x07ff_ffff);
            let out = s.m.private_global("out", s.t.f32);
            let undef = s.m.undef(s.t.i32);
            for (arm, annotation) in [(left, (2, 0x409)), (right, props)] {
                let index = s.m.bin(arm, Bin::And, word, mask);
                let slot = s.bounded_index(arm, index, 606_782);
                let h = s.heap_handle(arm, slot, false, true, annotation);
                let texel = s.op(arm, "textureLoad.f32", Attr::ReadOnly, s.t.res_ret, 66,
                    &[h, zero, zero, zero, undef, zero, zero, undef]);
                let x = s.m.extract(arm, texel, 0);
                s.m.store(arm, out, x);
                s.m.terminate(arm, Term::Ret);
            }
            let count = |m: &Module, block: usize, name: &str| {
                m.blocks[block].body.iter().filter(|&&i|
                    matches!(m.insts[i as usize].op, Op::Call(f, _) if dx_name(m, f) == name)
                ).count()
            };
            let before = pressure::widening_peaks(&s.m).unwrap();
            assert_eq!(s.m.share_texture_handles(limit), changed, "{limit} {props:?}");
            assert!(s.m.ssa_check().is_ok());
            assert!(pressure::widening_peaks(&s.m).unwrap().iter().zip(before).all(|(&a, b)| a <= b));
            for op in ["binary.i32", "createHandleFromHeap", "annotateHandle"] {
                assert_eq!(count(&s.m, b, op), usize::from(changed));
                for arm in [left, right] {
                    assert_eq!(count(&s.m, arm, op), usize::from(!changed));
                }
            }
            assert_eq!(count(&s.m, b, "textureLoad.f32"), 0);
            for arm in [left, right] {
                assert_eq!(count(&s.m, arm, "textureLoad.f32"), 1);
            }
        }
    }

    #[test]
    fn ldsrange_proves_mad_and_field_bounds_but_keeps_overflow_and_unknown_width() {
        for (opcode, a, bound, folds) in [
            (48, Some(4), 255, true),
            (49, Some(4), 255, true),
            (49, Some(4), 254, false),
            (49, Some(0x8000_0000), 255, false),
            (52, Some(8), 255, true),
            (52, Some(8), 254, false),
            (52, None, 255, false),
        ] {
            let (mut m, b) = base_module();
            let k = kit(&mut m, b);
            let i32t = m.int(32);
            let ty = m.func_ty(i32t, vec![i32t; 4]);
            let ternary = m.function("dx.op.tertiary.i32", ty, Some(Attr::ReadNone), false);
            let ty = m.func_ty(i32t, vec![i32t; 3]);
            let binary = m.function("dx.op.binary.i32", ty, Some(Attr::ReadNone), false);
            let tid = k.tid(&mut m, b);
            let first = a.map_or(tid, |a| m.i32(a));
            let (code, three) = (m.i32(opcode), m.i32(3));
            let val = m.call(b, ternary, vec![code, first, tid, three]);
            let (op, limit) = (m.i32(40), m.i32(bound));
            let result = m.call(b, binary, vec![op, val, limit]);
            k.store_out(&mut m, b, tid, result);
            m.terminate(b, Term::Ret);
            assert_eq!(pass_ldsrange(&mut m, &ctx([64, 1, 1])), folds, "{opcode} {a:?}");
            let store = *m.blocks[b].body.last().unwrap();
            assert!(matches!(&m.insts[store as usize].op, Op::Call(_, args)
                if args[4] == if folds { val } else { result }));
        }
    }

    #[test]
    fn wavesplit_recognizes_a_lane_reading_itself_only() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let i32t = m.int(32);
        let ty = m.func_ty(i32t, vec![i32t]);
        let get = m.function("dx.op.waveGetLaneIndex", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(i32t, vec![i32t; 3]);
        let read = m.function("dx.op.waveReadLaneAt.i32", ty, Some(Attr::NoUnwind), false);
        let (op111, op117, one) = (m.i32(111), m.i32(117), m.i32(1));
        let lane = m.call(b, get, vec![op111]);
        let neighbor = m.bin(b, Bin::Xor, lane, one);
        let tid = k.tid(&mut m, b);
        let own = m.call(b, read, vec![op117, tid, lane]);
        let other = m.call(b, read, vec![op117, tid, neighbor]);
        k.store_out(&mut m, b, own, other);
        m.terminate(b, Term::Ret);
        assert!(pass_wavesplit(&mut m, &ctx([64, 1, 1])));
        let store = *m.blocks[b].body.last().unwrap();
        assert!(matches!(&m.insts[store as usize].op, Op::Call(_, args)
            if args[2] == tid && args[4] == other));
    }

    #[test]
    fn ldsrange_bounds_swizzled_indices_and_exact_lane_count() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let i32t = m.int(32);
        let ty = m.func_ty(i32t, vec![i32t]);
        let count = m.function("dx.op.waveGetLaneCount", ty, Some(Attr::ReadNone), false);
        let op = m.i32(112);
        let lanes = m.call(b, count, vec![op]);
        let tid = k.tid(&mut m, b);
        let swizzled = m.bin(b, Bin::Xor, tid, lanes);
        let bound = m.i32(64);
        let valid = m.cmp(b, pred::IULT, swizzled, bound);
        let (ok, fail) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(valid, ok, fail));
        m.terminate(ok, Term::Ret);
        m.terminate(fail, Term::Ret);
        assert!(pass_ldsrange(&mut m, &ctx([64, 1, 1])));
        assert!(matches!(m.term(b), Some(Term::CondBr(v, ..)) if m.int_k(v) == Some((1, 1))));
    }

    #[test]
    fn wavesplit_matches_wave_votes_by_name_and_opcode() {
        for (name, code, fold) in [
            ("dx.op.waveAnyTrue", 113, true),
            ("dx.op.waveAnyTrue", 114, false),
            ("dx.op.waveAllTrue", 114, true),
            ("dx.op.waveAllTrue", 113, false),
        ] {
            let (mut m, b) = base_module();
            let (i32t, i1t) = (m.int(32), m.int(1));
            let ty = m.func_ty(i1t, vec![i32t, i1t]);
            m.ptr(ty);
            let vote = m.function(name, ty, Some(Attr::NoUnwind), false);
            let (op, yes) = (m.i32(code), m.bool(true));
            let v = m.call(b, vote, vec![op, yes]);
            let (a, z) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(v, a, z));
            m.terminate(a, Term::Ret);
            m.terminate(z, Term::Ret);
            pass_wavesplit(&mut m, &ctx([64, 1, 1]));
            let Some(Term::CondBr(result, ..)) = m.blocks[b].term else { unreachable!() };
            assert_eq!(result, if fold { yes } else { v }, "{name} {code}");
        }
    }

    fn rfl_fn(m: &mut Module) -> V {
        let i32t = m.int(32);
        let ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(ty);
        m.function("dx.op.waveReadLaneFirst.i32", ty, Some(Attr::NoUnwind), false)
    }

    fn rfl_count(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if dx_name(m, f).starts_with("waveReadLaneFirst")))
            .count()
    }

    #[test]
    fn wavesplit_folds_a_uniform_first_lane_read_and_keeps_a_varying_one() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let rfl = rfl_fn(&mut m);
        let (op118, one) = (m.i32(118), m.i32(1));
        let gid = k.gid(&mut m, b);
        let uniform_expr = m.bin(b, Bin::Add, gid, one);
        let rfl_uniform = m.call(b, rfl, vec![op118, uniform_expr]);
        let tid = k.tid(&mut m, b);
        let rfl_varying = m.call(b, rfl, vec![op118, tid]);
        // `undef` may differ by lane.
        let i32t = m.int(32);
        let u = m.undef(i32t);
        let rfl_undef = m.call(b, rfl, vec![op118, u]);
        k.store_out(&mut m, b, rfl_uniform, rfl_varying);
        k.store_out(&mut m, b, rfl_undef, rfl_undef);
        m.terminate(b, Term::Ret);
        assert!(pass_wavesplit(&mut m, &ctx([64, 1, 1])));
        assert_eq!(rfl_count(&m), 2);
        m.write();
    }

    #[test]
    fn wavesplit_folds_integer_but_not_float_wave_min() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let (i32t, i8t, f32t) = (m.int(32), m.int(8), m.float());
        let ity = m.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
        m.ptr(ity);
        let imin = m.function("dx.op.waveActiveOp.i32", ity, Some(Attr::NoUnwind), false);
        let fty = m.func_ty(f32t, vec![i32t, f32t, i8t, i8t]);
        m.ptr(fty);
        let fmin = m.function("dx.op.waveActiveOp.f32", fty, Some(Attr::NoUnwind), false);
        let (op119, kmin, ksigned) = (m.i32(119), m.i8(2), m.i8(0));
        let gid = k.gid(&mut m, b);
        let ri = m.call(b, imin, vec![op119, gid, kmin, ksigned]);
        let fz = m.f32(0x8000_0000); // -0.0
        let rf = m.call(b, fmin, vec![op119, fz, kmin, ksigned]);
        let bits = m.cast(b, Cast::Bitcast, rf, i32t);
        k.store_out(&mut m, b, ri, bits);
        m.terminate(b, Term::Ret);
        assert!(pass_wavesplit(&mut m, &ctx([64, 1, 1])));
        let in_body = |v: V| matches!(v, V::Inst(i) if m.blocks[b].body.contains(&i));
        assert!(!in_body(ri));
        assert!(in_body(rf));
    }

    #[test]
    fn wavesplit_folds_the_ballot_of_full_waves() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let (i32t, i1t) = (m.int(32), m.int(1));
        let four = m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ty = m.func_ty(four, vec![i32t, i1t]);
        m.ptr(ty);
        let ballot = m.function("dx.op.waveActiveBallot", ty, Some(Attr::NoUnwind), false);
        let (op116, yes) = (m.i32(116), m.bool(true));
        let all = m.call(b, ballot, vec![op116, yes]);
        let w0 = m.extract(b, all, 0);
        let w1 = m.extract(b, all, 1);
        k.store_out(&mut m, b, w0, w1);
        m.terminate(b, Term::Ret);
        let mut c = ctx([64, 1, 1]);
        c.wave_size = Some(32);
        assert!(pass_wavesplit(&mut m, &c));
        let store = *m.blocks[b].body.last().unwrap();
        let Op::Call(_, args) = &m.insts[store as usize].op else { unreachable!() };
        assert_eq!(m.int_k(args[2]), Some((32, u64::from(u32::MAX))));
        assert_eq!(m.int_k(args[4]), Some((32, 0)));

        // A partial wave (48 threads): the mask is not known.
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let four = m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ty = m.func_ty(four, vec![i32t, i1t]);
        m.ptr(ty);
        let ballot = m.function("dx.op.waveActiveBallot", ty, Some(Attr::NoUnwind), false);
        let (op116, yes) = (m.i32(116), m.bool(true));
        let all = m.call(b, ballot, vec![op116, yes]);
        let w0 = m.extract(b, all, 0);
        k.store_out(&mut m, b, w0, w0);
        m.terminate(b, Term::Ret);
        let mut c = ctx([48, 1, 1]);
        c.wave_size = Some(32);
        assert!(!pass_wavesplit(&mut m, &c));
    }

    /// An exchange as `lower.rs::exchange_halves` emits it, of `mine` in
    /// block `b`, its result stored to a UAV.
    fn exchange(m: &mut Module, k: &Kit, b: usize, mine: V) {
        let (one, five, k63, slot) = (m.i32(1), m.i32(5), m.i32(63), m.i32(64));
        let tid = k.tid(m, b);
        let zero = m.i32(0);
        let pair = m.bin(b, Bin::Add, slot, zero);
        let lane = m.bin(b, Bin::And, tid, k63);
        let half = m.bin(b, Bin::LShr, lane, five);
        let idx = m.bin(b, Bin::Add, pair, half);
        let p_st = k.lds_at(m, b, idx);
        m.store(b, p_st, mine);
        k.barrier(m, b, SYNC_TGSM);
        let k1 = m.bin(b, Bin::Add, pair, one);
        let p0 = k.lds_at(m, b, pair);
        let p1 = k.lds_at(m, b, k1);
        let lo = m.load(b, p0);
        let hi = m.load(b, p1);
        k.barrier(m, b, SYNC_TGSM);
        let sum = m.bin(b, Bin::Add, lo, hi);
        k.store_out(m, b, tid, sum);
    }

    #[test]
    fn wavesplit_drops_the_exchange_of_a_group_uniform_value() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let mine = k.gid(&mut m, b);
        exchange(&mut m, &k, b, mine);
        m.terminate(b, Term::Ret);
        assert!(pass_wavesplit(&mut m, &ctx([64, 1, 1])));
        assert!(modes(&m).is_empty());
        let sum = m.blocks[b]
            .body
            .iter()
            .find(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Add, a, c) if a == mine && c == mine));
        assert!(sum.is_some(), "lo and hi are `mine`");
        m.write();
    }

    #[test]
    fn wavesplit_keeps_an_exchange_other_lds_traffic_may_lean_on() {
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let tid = k.tid(&mut m, b);
        // The title's own LDS: written before the exchange, read after.
        let p = k.lds_at(&mut m, b, tid);
        m.store(b, p, tid);
        let mine = k.gid(&mut m, b);
        exchange(&mut m, &k, b, mine);
        let zero = m.i32(0);
        let q = k.lds_at(&mut m, b, zero);
        let v = m.load(b, q);
        k.store_out(&mut m, b, zero, v);
        m.terminate(b, Term::Ret);
        pass_wavesplit(&mut m, &ctx([64, 1, 1]));
        assert_eq!(modes(&m), [SYNC_TGSM, SYNC_TGSM]);
    }

    #[test]
    fn wavesplit_keeps_an_exchange_without_both_halves_or_of_a_varying_value() {
        // 96 threads: the last console wave has no upper half.
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let mine = k.gid(&mut m, b);
        exchange(&mut m, &k, b, mine);
        m.terminate(b, Term::Ret);
        pass_wavesplit(&mut m, &ctx([96, 1, 1]));
        assert_eq!(modes(&m), [SYNC_TGSM, SYNC_TGSM]);

        // A thread id differs by half.
        let (mut m, b) = base_module();
        let k = kit(&mut m, b);
        let mine = k.tid(&mut m, b);
        exchange(&mut m, &k, b, mine);
        m.terminate(b, Term::Ret);
        pass_wavesplit(&mut m, &ctx([64, 1, 1]));
        assert_eq!(modes(&m), [SYNC_TGSM, SYNC_TGSM]);
    }

    #[test]
    fn wavesplit_keeps_an_exchange_of_a_first_lane_read_that_left_a_divergent_loop() {
        let (mut m, entry) = base_module();
        let k = kit(&mut m, entry);
        let rfl = rfl_fn(&mut m);
        let i32t = m.int(32);
        let (op118, zero, one) = (m.i32(118), m.i32(0), m.i32(1));
        let tid = k.tid(&mut m, entry);
        let body = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(body));
        let i = m.phi(body, i32t);
        let first = m.call(body, rfl, vec![op118, tid]);
        // Folds: `first` is wave-uniform where it is read, in the loop.
        let mine = m.call(body, rfl, vec![op118, first]);
        let next = m.bin(body, Bin::Add, i, one);
        let more = m.cmp(body, pred::IULT, i, tid);
        m.terminate(body, Term::CondBr(more, body, exit));
        m.set_phi(i, vec![(zero, entry), (next, body)]);
        // Lanes leave the loop at different iterations: after it, `first`
        // is not one value for the wave, let alone the group.
        let after = m.call(exit, rfl, vec![op118, first]);
        exchange(&mut m, &k, exit, mine);
        k.store_out(&mut m, exit, zero, after);
        m.terminate(exit, Term::Ret);
        let mut c = ctx([64, 1, 1]);
        c.wave_size = Some(64);
        assert!(pass_wavesplit(&mut m, &c));
        assert_eq!(modes(&m), [SYNC_TGSM, SYNC_TGSM]);
        let in_block = |b: usize, v: V| matches!(v, V::Inst(i) if m.blocks[b].body.contains(&i));
        assert!(!in_block(body, mine));
        assert!(in_block(exit, after));
        m.write();
    }

    #[test]
    fn uniformity_bails_out_on_irreducible_control_flow() {
        let (mut m, entry) = base_module();
        let k = kit(&mut m, entry);
        let [a, b, exit] = [m.new_block(), m.new_block(), m.new_block()];
        let gid = k.gid(&mut m, entry);
        let zero = m.i32(0);
        let c = m.cmp(entry, pred::EQ, gid, zero);
        // Two entries into the a <-> b cycle.
        m.terminate(entry, Term::CondBr(c, a, b));
        m.terminate(a, Term::CondBr(c, b, exit));
        m.terminate(b, Term::CondBr(c, a, exit));
        m.terminate(exit, Term::Ret);
        let cfg = Cfg::new(&m);
        assert!(!cfg.reducible(&m));
        let u = uniformity(&m, &cfg, &ctx([64, 1, 1]));
        assert!(!u.group_at(&m, gid, exit));
        assert!(u.block_div_group.iter().all(|&d| d));
    }
}
